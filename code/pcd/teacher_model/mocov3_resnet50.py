from collections import OrderedDict

import torch
import torch.nn as nn

from ..backbone.resnet import ResNet, Bottleneck
from .spatial_relu import SpatialReLU


def build_student_mlp(feat_dim):
    return nn.Sequential(
        nn.Conv2d(feat_dim, 4096, 1, 1, 0, bias=False),
        nn.BatchNorm2d(4096),
        nn.ReLU(inplace=True),
        nn.Conv2d(4096, 256, 1, 1, 0, bias=False),

        nn.Conv2d(256, 4096, 1, 1, 0, bias=False),
        nn.BatchNorm2d(4096),
        nn.ReLU(inplace=True),
        nn.Conv2d(4096, 256, 1, 1, 0, bias=False),
    )


def load_mocov3_resnet50(ckpt_path, flatten=False):
    teacher_backbone = ResNet(Bottleneck, [3, 4, 6, 3], flatten=flatten)
    mlp = [
        nn.Linear(2048, 4096, bias=False),
        nn.BatchNorm1d(4096),
        nn.ReLU(),
        nn.Linear(4096, 256, bias=False),
    ]

    mlp = nn.Sequential(*mlp)

    pretrain_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    backbone_state_dict = OrderedDict()
    mlp_state_dict = OrderedDict()
    for k, v in pretrain_ckpt["state_dict"].items():
        if k.replace("module.momentum_encoder.", "") in teacher_backbone.state_dict().keys():
            backbone_state_dict[k.replace("module.momentum_encoder.", "")] = v
        elif k.replace("module.momentum_encoder.fc.", "") in mlp.state_dict().keys():
            mlp_state_dict[k.replace("module.momentum_encoder.fc.", "")] = v
        else:
            continue

    # strict=False because the checkpoint also holds base_encoder / predictor weights; but every teacher weight
    # must be found, otherwise the "teacher" is partly random and the distillation is silently wrong.
    for name, module, sd in (("backbone", teacher_backbone, backbone_state_dict), ("projector", mlp, mlp_state_dict)):
        msg = module.load_state_dict(sd, False)
        print(f"teacher {name}:", msg)
        missing = [k for k in msg.missing_keys if not k.endswith("num_batches_tracked")]
        if missing:
            raise RuntimeError(f"MoCo v3 teacher {name}: {len(missing)} weights missing from {ckpt_path}: {missing[:5]}")

    if flatten:
        teacher_model = nn.Sequential(
            teacher_backbone,
            mlp
        )
    else:
        spatial_mlp = [
            nn.Conv2d(2048, 4096, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(4096),
            SpatialReLU(),
            nn.Conv2d(4096, 256, kernel_size=1, stride=1, padding=0, bias=False),
        ]
        spatial_mlp[0].weight.data = mlp[0].weight.data.unsqueeze(-1).unsqueeze(-1)
        spatial_mlp[1].weight.data = mlp[1].weight.data
        spatial_mlp[1].bias.data = mlp[1].bias.data
        spatial_mlp[1].running_mean = mlp[1].running_mean
        spatial_mlp[1].running_var = mlp[1].running_var
        spatial_mlp[1].num_batches_tracked = mlp[1].num_batches_tracked
        spatial_mlp[3].weight.data = mlp[3].weight.data.unsqueeze(-1).unsqueeze(-1)

        spatial_mlp = nn.Sequential(*spatial_mlp)
        teacher_model = nn.Sequential(
            teacher_backbone,
            spatial_mlp
        )
    return teacher_model, 256
