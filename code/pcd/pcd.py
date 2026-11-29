import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist

from .utils import accuracy


class PCD(nn.Module):
    """Pixel-Wise Contrastive Distillation, with optional PCD-DN (dense, spatially-aware negatives).

    pair_mode:
      "same"  (paper Eq. 3, default): student pixel i of view v is contrasted with
              teacher pixel i of the *same* view v -> (s_i, t_i) really correspond.
      "cross" (behaviour of the released code): student view 1 vs teacher view 2.

    PCD-DN options (all off by default = vanilla PCD):
      queue_mode   "pooled" (paper): enqueue the global-pooled teacher vector of each image.
                   "pixel": enqueue `queue_pixels` randomly sampled teacher *pixel* features per image,
                            so negatives come from the same distribution as the positives.
                   "both":  enqueue the pooled vector and the sampled pixels.
      intra_neg    add the other teacher pixels of the same image/view as negatives, excluding those
                   within Chebyshev distance `intra_radius` of the positive (likely the same object,
                   and always including the positive itself).
      fn_threshold drop any negative n (queue or intra) whose teacher-space cosine similarity to the
                   positive's teacher feature t_i exceeds the threshold (false-negative filtering).
                   None = off. A value > 1 filters nothing but still logs the similarity statistics,
                   which is how to calibrate the threshold.
    """

    def __init__(self, student, teacher, output_dim, queue_size, temperature, pair_mode="same",
                 queue_mode="pooled", queue_pixels=4, intra_neg=False, intra_radius=1, fn_threshold=None,
                 fn_scope="both", soft_pos=False, soft_temp=0.1,
                 region_weight=0.0, region_k=4, region_iters=10):
        super().__init__()
        assert pair_mode in ("same", "cross")
        assert queue_mode in ("pooled", "pixel", "both")
        self.student = student
        self.teacher = teacher
        self.queue_size = queue_size
        self.pair_mode = pair_mode
        self.queue_mode = queue_mode
        self.queue_pixels = queue_pixels
        self.intra_neg = intra_neg
        self.intra_radius = intra_radius
        self.fn_threshold = fn_threshold
        assert fn_scope in ("both", "queue", "intra")
        self.fn_scope = fn_scope
        assert soft_temp > 0
        self.soft_pos = soft_pos
        self.soft_temp = soft_temp
        assert region_weight >= 0 and region_k >= 1 and region_iters >= 0
        assert region_weight == 0 or pair_mode == "same", "region loss needs student/teacher on the same view"
        self.region_weight = region_weight
        self.region_k = region_k
        self.region_iters = region_iters
        self._near_cache = {}

        # freeze the teacher
        for p in self.teacher.parameters():
            p.requires_grad = False
        self.teacher.eval()

        # create the memory queue
        self.register_buffer("queue", F.normalize(torch.randn(output_dim, queue_size), dim=0))  # (C, K)
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))
        self.register_buffer("temperature", torch.tensor(temperature, dtype=torch.float))

    def train(self, mode=True):
        # The teacher must stay in eval mode: its (Spatial)BN layers have to use the
        # pre-trained running statistics, otherwise the SpatialAdaptor no longer
        # preserves the teacher's output distribution (paper Eq. 5-7).
        super().train(mode)
        self.teacher.eval()
        return self

    def _near_mask(self, h, w, device):
        """(HW, HW) bool, True where Chebyshev distance between the two grid positions <= intra_radius."""
        key = (h, w, device)
        if key not in self._near_cache:
            ys, xs = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij")
            ys, xs = ys.flatten(), xs.flatten()
            d = torch.maximum((ys[:, None] - ys[None]).abs(), (xs[:, None] - xs[None]).abs())
            self._near_cache[key] = d <= self.intra_radius
        return self._near_cache[key]

    def _pixelwise_contrastive_loss(self, student_output, teacher_output):
        N, C, H, W = student_output.shape
        HW = H * W
        s = F.normalize(student_output.float().flatten(2), dim=1).transpose(1, 2)            # N, HW, C
        t = F.normalize(teacher_output.detach().float().flatten(2), dim=1).transpose(1, 2)   # N, HW, C
        queue = self.queue.clone().detach()                                                   # C, K
        K = queue.shape[1]
        stats = {}

        use_intra = self.intra_neg or self.soft_pos
        parts = [(s * t).sum(-1, keepdim=True), s @ queue]                                    # pos, queue negs
        if use_intra:
            parts.append(s @ t.transpose(1, 2))                                               # N, HW, HW
        logit = torch.cat(parts, dim=-1)                                                      # N, HW, 1+K(+HW)
        logit.div_(self.temperature)  # in place: cat's backward does not need its output

        neg_inf = float("-inf")
        with torch.no_grad():
            if self.fn_threshold is not None:
                tq = t @ queue                                                                # N, HW, K
                fn_q = tq > self.fn_threshold
                stats["fn_q_frac"] = fn_q.float().mean()
                sample = tq.flatten()[torch.randint(tq.numel(), (65536,), device=tq.device)]
                stats["tq_sim_p99"] = torch.quantile(sample, 0.99)
                del tq
            if self.soft_pos:
                tt = t @ t.transpose(1, 2)                                                    # N, HW, HW
                drop_i = torch.eye(HW, dtype=torch.bool, device=s.device).expand(N, HW, HW)  # self = the positive
                w = torch.exp((tt - 1.) / self.soft_temp).masked_fill(drop_i, 0.)             # soft-positive weights
                z = 1. + w.sum(-1, keepdim=True)                                              # positive has weight 1
                pos_target, soft_target = 1. / z, w / z
                stats["soft_pos_mass"] = pos_target.mean()                                    # mass left on t_i itself
                del tt, w
            elif self.intra_neg:
                drop_i = self._near_mask(H, W, s.device).expand(N, HW, HW)
                if self.fn_threshold is not None:
                    tt = t @ t.transpose(1, 2)
                    fn_i = tt > self.fn_threshold
                    far = ~drop_i
                    stats["fn_i_frac"] = (fn_i & far).float().sum() / far.float().sum().clamp(min=1)
                    stats["tt_sim_mean"] = tt[far].mean()
                    if self.fn_scope in ("both", "intra"):
                        drop_i = drop_i | fn_i
                stats["intra_kept"] = (~drop_i).float().sum(-1).mean()                        # negatives / pixel
        if self.fn_threshold is not None and self.fn_scope in ("both", "queue"):
            logit[..., 1:1 + K].masked_fill_(fn_q, neg_inf)
        if use_intra:
            logit[..., 1 + K:].masked_fill_(drop_i, neg_inf)

        if self.soft_pos:
            logp = F.log_softmax(logit, dim=-1)                                               # N, HW, 1+K+HW
            logp_i = logp[..., 1 + K:].masked_fill(drop_i, 0.)                                # self entry has target 0
            loss = -(pos_target.squeeze(-1) * logp[..., 0] + (soft_target * logp_i).sum(-1)).mean()
            return loss, stats

        logit = logit.view(N * HW, -1)
        label = torch.zeros(logit.size(0), dtype=torch.long, device=logit.device)
        return F.cross_entropy(logit, label), stats

    @torch.no_grad()
    def _teacher_regions(self, t):
        """Cosine k-means on each teacher map. t: (N, HW, C) L2-normalised -> one-hot assignment (N, HW, k).
        Initialised from k distinct random pixels per image; an empty cluster keeps its previous centre."""
        N, HW, C = t.shape
        k = min(self.region_k, HW)
        idx = torch.rand(N, HW, device=t.device).argsort(1)[:, :k]
        c = torch.gather(t, 1, idx[..., None].expand(N, k, C))                                # N, k, C
        for _ in range(self.region_iters):
            onehot = F.one_hot((t @ c.transpose(1, 2)).argmax(-1), k).to(t.dtype)            # N, HW, k
            empty = onehot.sum(1) == 0                                                        # N, k
            c = torch.where(empty[..., None], c, F.normalize(onehot.transpose(1, 2) @ t, dim=-1))
        return F.one_hot((t @ c.transpose(1, 2)).argmax(-1), k).to(t.dtype)

    def _region_contrastive_loss(self, student_output, teacher_output, regions=None):
        """PCD-R: InfoNCE between region-pooled student and teacher features (positives = same region).
        regions: optional precomputed (N, HW, k) assignment (used by the tests)."""
        s = F.normalize(student_output.float().flatten(2), dim=1).transpose(1, 2)            # N, HW, C
        t = F.normalize(teacher_output.detach().float().flatten(2), dim=1).transpose(1, 2)   # N, HW, C
        m = self._teacher_regions(t) if regions is None else regions.to(t.dtype)             # N, HW, k
        valid = m.sum(1) > 0                                                                  # N, k
        rs = F.normalize(m.transpose(1, 2) @ s, dim=-1)[valid]                               # R, C
        with torch.no_grad():
            rt = F.normalize(m.transpose(1, 2) @ t, dim=-1)[valid]                           # R, C
        logit = torch.cat([rs @ rt.T, rs @ self.queue.clone().detach()], dim=1) / self.temperature
        label = torch.arange(rs.shape[0], device=rs.device)
        return F.cross_entropy(logit, label), {"regions_per_img": valid.float().sum(1).mean()}

    @torch.no_grad()
    def _queue_keys(self, teacher_output):
        """Keys to enqueue for one teacher view, according to queue_mode."""
        keys = []
        if self.queue_mode in ("pooled", "both"):
            keys.append(F.normalize(F.adaptive_avg_pool2d(teacher_output.float(), 1).flatten(1), dim=1))
        if self.queue_mode in ("pixel", "both"):
            N, C = teacher_output.shape[:2]
            t = F.normalize(teacher_output.float().flatten(2), dim=1)                         # N, C, HW
            idx = torch.rand(N, t.shape[-1], device=t.device).argsort(1)[:, :self.queue_pixels]  # w/o replacement
            keys.append(torch.gather(t, 2, idx[:, None].expand(N, C, -1)).transpose(1, 2).reshape(-1, C))
        return torch.cat(keys, 0)

    @torch.no_grad()
    def teacher_features(self, image):
        """(raw teacher backbone map, projected teacher map t). self.teacher = Sequential(backbone, SpatialAdaptor
        head); running the two stages separately is numerically identical to self.teacher(image)."""
        raw = self.teacher[0](image)
        return raw, self.teacher[1](raw)

    def student_features(self, image, raw_t=None, t=None):
        return run_student(self.student, image, raw_t, t)

    def forward(self, image1, image2):
        raw1, teacher_output1 = self.teacher_features(image1)
        raw2, teacher_output2 = self.teacher_features(image2)
        # cross-attention (if any) reads the teacher's view of the SAME image the student sees
        student_output1 = self.student_features(image1, raw1, teacher_output1)[-1]
        xattn_ratio = self._xattn_ratio()
        student_output2 = self.student_features(image2, raw2, teacher_output2)[-1]
        if xattn_ratio is not None:
            xattn_ratio = (xattn_ratio + self._xattn_ratio()) / 2

        with torch.no_grad():
            if teacher_output1.shape[-2:] != student_output1.shape[-2:]:
                # paper Sec. 3.1: bilinearly resize t to the spatial size of s
                size = student_output1.shape[-2:]
                teacher_output1 = F.interpolate(teacher_output1, size=size, mode="bilinear", align_corners=False)
                teacher_output2 = F.interpolate(teacher_output2, size=size, mode="bilinear", align_corners=False)
            pooled_key = F.normalize(F.adaptive_avg_pool2d(teacher_output1.float(), 1).flatten(1), dim=1)
            keys_for_update = self._queue_keys(teacher_output1)

        if self.pair_mode == "same":
            pairs = ((student_output1, teacher_output1), (student_output2, teacher_output2))
        else:
            pairs = ((student_output1, teacher_output2), (student_output2, teacher_output1))
        loss, stats = 0., {}
        for s_out, t_out in pairs:
            l, st = self._pixelwise_contrastive_loss(s_out, t_out)
            if self.region_weight > 0:
                lr, st_r = self._region_contrastive_loss(s_out, t_out)
                l = l + self.region_weight * lr
                st_r["region_loss"] = lr.detach()
                st = {**st, **st_r}
            loss = loss + l / 2.
            for k, v in st.items():
                stats[k] = stats.get(k, 0.) + v / 2.

        # image-level retrieval accuracy for monitoring (pooled student vs pooled teacher key).
        # NB: with a pixel queue the negatives differ, so top1/top5 are not comparable across queue modes.
        with torch.no_grad():
            vec_student_output = F.normalize(student_output1.detach().float().mean(dim=[2, 3]), dim=1)
            pos_logit = (vec_student_output * pooled_key).sum(dim=1, keepdim=True)  # N, 1
            neg_logit = vec_student_output @ self.queue.clone().detach()             # N, K
            logit = torch.cat([pos_logit, neg_logit], dim=1)
            label = torch.zeros(logit.shape[0], dtype=torch.long, device=logit.device)
            top1, top5 = accuracy(logit, label, (1, 5))

        # dequeue and enqueue
        self._dequeue_and_enqueue(keys_for_update)

        if xattn_ratio is not None:
            stats["xattn_ratio"] = xattn_ratio  # ||cross-attention branch|| / ||input||: how much the block adds
        return {"loss": loss, "top1": top1, "top5": top5, **stats}

    def _xattn_ratio(self):
        r = [m.last_ratio for m in self.student if getattr(m, "needs_teacher_kv", False)]
        return r[0] if r else None

    @torch.no_grad()
    def _dequeue_and_enqueue(self, keys):
        keys = concat_all_gather(keys)
        batch_size = keys.shape[0]
        ptr = int(self.queue_ptr)
        # circular write: does not require queue_size % (global_batch * keys_per_image) == 0
        idx = (torch.arange(batch_size, device=keys.device) + ptr) % self.queue_size
        self.queue[:, idx] = keys.T.to(self.queue.dtype)
        self.queue_ptr[0] = (ptr + batch_size) % self.queue_size


STAGE_NAMES = {"MHSA2d": "mhsa", "CrossAttn2d": "xattn"}


def stage_names(student):
    """Names of the outputs of run_student: backbone, head, [mhsa], [xattn]."""
    return ["backbone", "head"] + [STAGE_NAMES[type(m).__name__] for m in list(student)[2:]]


def run_student(student, image, raw_t=None, t=None):
    """Run the student pipeline Sequential(backbone, head, [MHSA2d], [CrossAttn2d]) and return the outputs of all
    stages; the last one is what the loss sees. Cross-attention reads the teacher map chosen by its kv_source."""
    outs, x = [], image
    for m in student:
        if getattr(m, "needs_teacher_kv", False):
            kv = raw_t if m.kv_source == "backbone" else t
            assert kv is not None, "cross-attention needs the teacher feature map"
            x = m(x, kv)
        else:
            x = m(x)
        outs.append(x)
    return outs


@torch.no_grad()
def concat_all_gather(tensor):
    """all_gather without gradient (copied from MoCo). No-op when not distributed."""
    if not (dist.is_available() and dist.is_initialized()) or dist.get_world_size() == 1:
        return tensor
    tensors_gather = [torch.ones_like(tensor) for _ in range(dist.get_world_size())]
    dist.all_gather(tensors_gather, tensor.contiguous(), async_op=False)
    return torch.cat(tensors_gather, dim=0)
