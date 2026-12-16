import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from shadowless_ai.models.amodal_range import AMODAL_MAX, AMODAL_MIN

NUM_KEYPOINTS = 21


class AmodalSimCCPose(nn.Module):
    """Lightweight 2D Amodal hand pose estimator with 1D SimCC heads over [-0.5, 1.5]."""

    def __init__(
        self,
        backbone_name: str = "mobilenetv3_large_100",
        *,
        pretrained: bool = True,
        img_size: int = 192,
        num_keypoints: int = NUM_KEYPOINTS,
        num_bins: int = 384,
        head_channels: int = 192,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.img_size = img_size
        self.num_keypoints = num_keypoints
        self.num_bins = num_bins

        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=(-1,),
        )
        feat_ch = self.backbone.feature_info.channels()[-1]
        stride = self.backbone.feature_info.reduction()[-1]
        feat_hw = img_size // stride
        up_hw = feat_hw * 2
        flat_dim = up_hw * up_hw

        self.neck = nn.Sequential(
            nn.Conv2d(feat_ch, head_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(head_channels),
            nn.SiLU(inplace=True),
            nn.Upsample(size=(up_hw, up_hw), mode="bilinear", align_corners=False),
            nn.Conv2d(head_channels, head_channels, kernel_size=3, padding=1, groups=head_channels, bias=False),
            nn.BatchNorm2d(head_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(head_channels, num_keypoints, kernel_size=1, bias=True),
        )
        self.norm = nn.LayerNorm(flat_dim)
        self.mlp_x = nn.Linear(flat_dim, num_bins)
        self.mlp_y = nn.Linear(flat_dim, num_bins)
        self.mlp_vis = nn.Linear(flat_dim, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feat = self.backbone(x)[-1]
        kpt_maps = self.neck(feat)  # (B, K, up_hw, up_hw)
        tokens = self.norm(kpt_maps.flatten(2))  # (B, K, flat_dim)
        simcc_x = self.mlp_x(tokens)  # (B, K, num_bins)
        simcc_y = self.mlp_y(tokens)  # (B, K, num_bins)
        vis_logits = self.mlp_vis(tokens).squeeze(-1)  # (B, K)
        return simcc_x, simcc_y, vis_logits


def decode_simcc(
    simcc_x: torch.Tensor,
    simcc_y: torch.Tensor,
    vis_logits: torch.Tensor,
    *,
    temperature: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sub-pixel expectation decoding from 1D SimCC logits to normalized [-0.5, 1.5] coords."""
    num_bins = simcc_x.shape[-1]
    bins = torch.linspace(AMODAL_MIN, AMODAL_MAX, num_bins, device=simcc_x.device, dtype=simcc_x.dtype)
    px = F.softmax(simcc_x / temperature, dim=-1)
    py = F.softmax(simcc_y / temperature, dim=-1)
    cx = (px * bins).sum(dim=-1)
    cy = (py * bins).sum(dim=-1)
    coords = torch.stack([cx, cy], dim=-1)
    vis = torch.sigmoid(vis_logits)
    return coords, vis
