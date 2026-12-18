# Pure metric definitions from research-paper, pinned review checkpoint 64c368a0.
import torch
import torch.nn.functional as F
def balanced_voxel_bce_with_logits(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """BCE for sparse voxel grids that gives occupied and empty classes equal voice."""
    target = target.to(device=logits.device, dtype=torch.float32)
    losses = F.binary_cross_entropy_with_logits(
        logits.float(),
        target,
        reduction="none",
    ).nan_to_num(0.0)
    positive_mask = target > 0.5
    negative_mask = ~positive_mask

    # Device-side class selection (no host syncs): an all-False mask's .mean()
    # is NaN, so each class term is guarded on device with torch.where and the
    # present-class count renormalizes the two-term average exactly like the
    # original host-side bool(...any().item()) guards did.
    positive_any = positive_mask.any()
    negative_any = negative_mask.any()
    # Gather each class via index_select on precomputed nonzero indices instead
    # of boolean-mask indexing: the backward of x[mask] (IndexBackward0) calls
    # torch.nonzero (a device->host sync) per class term, stalling the GPU in
    # the backward. index_select's backward (IndexSelectBackward0) scatters on
    # device with no host sync. The masks derive from target (no grad), so the
    # nonzero runs only in the forward and creates no backward ops. The
    # gathered elements are identical and in the same order, so values and
    # gradients are bit-identical.
    flat_losses = losses.reshape(-1)
    positive_indices = torch.nonzero(positive_mask.reshape(-1), as_tuple=False).flatten()
    negative_indices = torch.nonzero(negative_mask.reshape(-1), as_tuple=False).flatten()
    positive_term = torch.where(
        positive_any, flat_losses.index_select(0, positive_indices).mean(), losses.new_zeros(())
    )
    negative_term = torch.where(
        negative_any, flat_losses.index_select(0, negative_indices).mean(), losses.new_zeros(())
    )
    class_count = positive_any.to(losses.dtype) + negative_any.to(losses.dtype)
    return torch.where(
        class_count > 0,
        (positive_term + negative_term) / class_count.clamp_min(1.0),
        losses.mean(),
    )

def soft_dice_loss_with_logits(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Differentiable overlap loss that rewards correct sparse-airframe ranking."""
    target = target.to(device=logits.device, dtype=torch.float32)
    probabilities = torch.sigmoid(logits.float()).nan_to_num(0.0)
    flat_probabilities = probabilities.reshape(probabilities.shape[0], -1)
    flat_target = target.reshape(target.shape[0], -1)
    intersection = (flat_probabilities * flat_target).sum(dim=1)
    denominator = flat_probabilities.sum(dim=1) + flat_target.sum(dim=1)
    dice = (2.0 * intersection + 1.0) / (denominator + 1.0)
    return (1.0 - dice).mean()
