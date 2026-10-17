"""Whole-image context aggregation with no cross-image fallback."""

import torch
import torch.nn.functional as F

from .context_graph import ContextGraphFusionClassifier


class StrictContextGraphFusionClassifier(ContextGraphFusionClassifier):
    def _context_aggregate(self, fused_features, spatial_ctx=None, image_ids=None):
        if image_ids is None or spatial_ctx is None:
            raise ValueError("Strict spatial aggregation requires image IDs and box geometry")
        if not torch.isfinite(image_ids).all() or not torch.isfinite(spatial_ctx).all():
            raise ValueError("Nonfinite image IDs or box geometry")
        n = len(fused_features)
        k = min(self.graph_k, n - 1)
        if k <= 0:
            return fused_features
        same_image = image_ids[:, :1] == image_ids[:, :1].T
        same_image.fill_diagonal_(False)
        scores = -torch.cdist(spatial_ctx[:, :2], spatial_ctx[:, :2],
                              compute_mode="donot_use_mm_for_euclid_dist")
        scores = scores.masked_fill(~same_image, -torch.inf)
        canonical = torch.arange(n, device=fused_features.device)
        for column in reversed(range(spatial_ctx.shape[1])):
            canonical = canonical[torch.argsort(spatial_ctx[canonical, column], stable=True)]
        neighbor = canonical[torch.argsort(scores[:, canonical], descending=True, stable=True)[:, :k]]
        valid = same_image.gather(1, neighbor)
        has_neighbor = valid.any(1, keepdim=True)
        values = scores.gather(1, neighbor)
        # Singleton rows need finite softmax input; their update is discarded below.
        values = torch.where(has_neighbor, values, torch.zeros_like(values))
        weights = F.softmax(values, dim=1) * valid
        aggregate = (fused_features[neighbor] * weights.unsqueeze(-1)).sum(1)
        update = self.graph_alpha * self.graph_update(aggregate)
        return fused_features + torch.where(has_neighbor, update, torch.zeros_like(update))
