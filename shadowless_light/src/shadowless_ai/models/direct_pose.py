"""Global hand regression with optional wrist-relative depth supervision."""
import timm
import torch
from torch import nn
from torch.nn import functional as F


class DirectPose(nn.Module):
    def __init__(self, backbone_name, dims, pretrained=True):
        super().__init__()
        self.backbone = timm.create_model(backbone_name, pretrained=pretrained,
                                          features_only=True, out_indices=(-1,))
        channels = self.backbone.feature_info.channels()[-1]
        self.coords = nn.Linear(channels, 21*dims)
        self.visibility = nn.Linear(channels, 21)
        self.dims = dims

    def forward(self, image):
        token = self.backbone(image)[-1].mean((2, 3))
        return self.coords(token).reshape(-1, 21, self.dims), self.visibility(token)


class DirectLoss(nn.Module):
    def forward(self, pred, vis, coords, flags):
        # Keep the same amodal support, spatial decay and visibility objective as A/B.
        xy = coords[..., :2]
        known = flags > .5
        outside = torch.linalg.vector_norm(xy - xy.clamp(0, 1), dim=-1)
        valid = known & ((xy >= -.5) & (xy <= 1.5)).all(-1)
        weights = valid.float() * torch.exp(-outside / .35)
        mask = torch.isfinite(coords)
        weight = weights.unsqueeze(-1) * mask
        error = (pred.float() - torch.nan_to_num(coords)).abs()
        coord_loss = (error * weight).sum() / weight.sum().clamp_min(1e-6)
        bce = F.binary_cross_entropy_with_logits(vis, (flags >= 1.5).float(), reduction='none')
        vis_loss = (bce * known).sum() / known.sum().clamp_min(1)
        return coord_loss + .5 * vis_loss, coord_loss, vis_loss
