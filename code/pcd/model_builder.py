"""One place that builds the PCD student pipeline, used by training (main_pcd.py) and by the analysis tools,
so that a checkpoint is always re-built with exactly the modules it was trained with.

student = Sequential(backbone, projection head, [MHSA2d], [CrossAttn2d])   -- index 0 is always the backbone
"""
import torch
import torch.nn as nn

from .cross_attn import CrossAttn2d
from .mhsa import MHSA2d
from .student_model import build_student_backbone
from .teacher_model import build_teacher_model

DEFAULT_CFG = dict(student_arch="resnet18", teacher_arch="mocov3_r50",
                   mhsa=True, mhsa_heads=8, mhsa_head_dim=64,
                   xattn=False, xattn_kv="backbone", xattn_heads=8, xattn_head_dim=64, xattn_drop=0.0,
                   xattn_zero_init=True)


def cfg_from_args(args):
    return dict(student_arch=args.student_arch, teacher_arch=args.teacher_arch,
                mhsa=not args.no_mhsa, mhsa_heads=args.mhsa_heads, mhsa_head_dim=args.mhsa_head_dim,
                xattn=args.xattn, xattn_kv=args.xattn_kv, xattn_heads=args.xattn_heads,
                xattn_head_dim=args.xattn_head_dim, xattn_drop=args.xattn_drop,
                xattn_zero_init=args.xattn_init == "zero")


def teacher_backbone_dim(teacher):
    """Channels of the teacher's raw backbone map = in_channels of the first conv of its SpatialAdaptor head."""
    return next(m for m in teacher[1].modules() if isinstance(m, nn.Conv2d)).in_channels


def build_student_and_teacher(cfg, teacher_ckpt):
    cfg = {**DEFAULT_CFG, **cfg}
    backbone, feat_dim = build_student_backbone(cfg["student_arch"], flatten=False)
    teacher, student_mlp, output_dim = build_teacher_model(cfg["teacher_arch"], teacher_ckpt, feat_dim, flatten=False)
    modules = [backbone, student_mlp]
    if cfg["mhsa"]:
        # paper Sec. 3.2: MHSA w/o position encoding appended to the end of the projection head
        modules.append(MHSA2d(output_dim, cfg["mhsa_heads"], cfg["mhsa_head_dim"]))
    if cfg["xattn"]:
        kv_dim = teacher_backbone_dim(teacher) if cfg["xattn_kv"] == "backbone" else output_dim
        modules.append(CrossAttn2d(output_dim, kv_dim, cfg["xattn_heads"], cfg["xattn_head_dim"],
                                   drop=cfg["xattn_drop"], zero_init=cfg["xattn_zero_init"],
                                   kv_source=cfg["xattn_kv"]))
    return nn.Sequential(*modules), teacher, output_dim


def cfg_from_state_dict(sd):
    """Fallback for checkpoints saved without a 'cfg' entry (infers MHSA / cross-attention presence)."""
    keys = [k.split("student.", 1)[1] for k in sd if "student." in k]
    idx = {k.split(".")[0] for k in keys}
    mods = {i: {k.split(".", 1)[1] for k in keys if k.split(".")[0] == i} for i in idx}
    has = lambda name: any(any(p.startswith(name + ".") for p in ps) for ps in mods.values())  # noqa: E731
    return {**DEFAULT_CFG, "mhsa": has("qkv"), "xattn": has("kv")}


def load_checkpoint(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    sd = ckpt["state_dict"]
    sd = {k[len("module."):] if k.startswith("module.") else k: v for k, v in sd.items()}
    cfg = {**DEFAULT_CFG, **ckpt.get("cfg", cfg_from_state_dict(sd))}
    return ckpt, sd, cfg
