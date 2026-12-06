"""The vision student's image encoder: a frozen DINOv3 ViT-S/16 (21.6 M parameters, the smallest DINOv3) and a
small trainable head per camera.

`DinoModel` is an `rsl_rl` CNNModel whose per-camera encoders are `DinoEncoder`s; the distillation config selects
it with `class_name="grind.tasks.plug_usb.student:DinoModel"`.  The backbone is shared by the cameras, runs in
bfloat16 without gradients, and is kept out of the trained parameters (it is saved with them, unchanged).  Each
head keeps the patch grid: a 1x1 convolution to `HEAD_CHANNELS` per patch, flattened with the class token's
projection, then a linear layer to `LATENT` features, so where things are in the image survives.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from rsl_rl.models.cnn_model import CNNModel

DINO = "facebook/dinov3-vits16-pretrain-lvd1689m"
PATCH = 16
HEAD_CHANNELS = 16
LATENT = 256
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def load_backbone(name: str = DINO) -> nn.Module:
    from transformers import DINOv3ViTModel
    model = DINOv3ViTModel.from_pretrained(name).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


class DinoEncoder(nn.Module):
    """(B, 3, H, W) images in [0, 1] -> (B, LATENT).  H and W must be multiples of the patch size."""

    def __init__(self, backbone: nn.Module, image_hw: tuple[int, int], registers: int):
        super().__init__()
        self.backbone = [backbone]               # a list: shared and frozen, so not a submodule of each head
        self.grid = (image_hw[0] // PATCH, image_hw[1] // PATCH)
        assert self.grid[0] * PATCH == image_hw[0] and self.grid[1] * PATCH == image_hw[1], image_hw
        self.skip = 1 + registers                # class token, then register tokens, then patches
        width = backbone.config.hidden_size
        self.patch = nn.Conv2d(width, HEAD_CHANNELS, 1)
        self.cls = nn.Linear(width, 64)
        self.out = nn.Sequential(nn.ELU(), nn.Linear(HEAD_CHANNELS * self.grid[0] * self.grid[1] + 64, LATENT), nn.ELU())
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))
        self.output_channels = None              # what rsl_rl's CNNModel checks: a flat latent
        self.output_dim = LATENT

    def features(self, images: torch.Tensor) -> torch.Tensor:
        """Frozen backbone tokens (B, 1 + registers + patches, width), float32."""
        x = (images - self.mean) / self.std
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            tokens = self.backbone[0](pixel_values=x).last_hidden_state
        return tokens.float()

    def head(self, tokens: torch.Tensor) -> torch.Tensor:
        b = tokens.shape[0]
        grid = tokens[:, self.skip:].transpose(1, 2).reshape(b, -1, *self.grid)
        return self.out(torch.cat([self.patch(grid).flatten(1), self.cls(tokens[:, 0])], 1))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(images))


class DinoModel(CNNModel):
    """rsl_rl CNNModel with frozen-DINOv3 encoders (one head per camera, one shared backbone)."""

    def __init__(self, obs, obs_groups, obs_set, output_dim, hidden_dims=(256, 128), activation="elu",
                 obs_normalization=False, distribution_cfg=None, cnn_cfg=None, cnns=None, backbone: str = DINO):
        self._get_obs_dim(obs, obs_groups, obs_set)
        net = load_backbone(backbone).to(obs[self.obs_groups_2d[0]].device)
        registers = int(getattr(net.config, "num_register_tokens", 0))
        encoders = {g: DinoEncoder(net, tuple(hw), registers) for g, hw in zip(self.obs_groups_2d, self.obs_dims_2d)}
        super().__init__(obs, obs_groups, obs_set, output_dim, hidden_dims, activation, obs_normalization,
                         distribution_cfg, cnns=encoders)
        self.backbone = net                      # registered once: saved and moved with the model, never trained

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()
        return self

    def as_jit(self) -> nn.Module:
        return _ExportDino(self)


class _ExportDino(nn.Module):
    """The student for deployment: (proprio (B, P), [images (B, 3, H, W) per camera]) -> deterministic action."""

    def __init__(self, model: DinoModel):
        super().__init__()
        import copy
        self.obs_normalizer = copy.deepcopy(model.obs_normalizer)
        self.backbone = copy.deepcopy(model.backbone).float()
        self.heads = nn.ModuleList([copy.deepcopy(model.cnns[g]) for g in model.obs_groups_2d])
        self.mlp = copy.deepcopy(model.mlp)
        self.deterministic_output = model.distribution.as_deterministic_output_module() \
            if model.distribution is not None else nn.Identity()

    def forward(self, obs_1d: torch.Tensor, obs_2d: list[torch.Tensor]) -> torch.Tensor:
        latents = [self.obs_normalizer(obs_1d)]
        for head, images in zip(self.heads, obs_2d):
            x = (images - head.mean) / head.std
            latents.append(head.head(self.backbone(pixel_values=x).last_hidden_state))
        return self.deterministic_output(self.mlp(torch.cat(latents, 1)))
