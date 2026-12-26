import torch

from .motion_loss import motion_loss


def global_loss(prediction, target):
    # Per example
    error = prediction.float() - target.float()
    return error.square().mean(dim=(1, 2))


def spatial_loss(prediction, target):
    # Per example
    error = prediction.float() - target.float()
    return error.square().mean(dim=(1, 2, 3, 4))


def prediction_loss(prediction, target, global_weight=1.0, spatial_weight=1.0,
                    *, previous=None, motion_weight=0.0):
    pred_global, pred_spatial = prediction
    target_global, target_spatial = target

    # Separate means
    global_error = global_loss(pred_global, target_global)
    if motion_weight:
        spatial_error = motion_loss(pred_spatial, target_spatial, previous, motion_weight)
    else:
        spatial_error = spatial_loss(pred_spatial, target_spatial)
    return global_weight * global_error + spatial_weight * spatial_error


def rollout_loss(errors, mask):
    # Stack timesteps
    errors = torch.stack(errors, dim=1)
    valid = mask.float()

    # Valid steps
    masked = errors * valid
    return masked.sum() / valid.sum().clamp_min(1.0)
