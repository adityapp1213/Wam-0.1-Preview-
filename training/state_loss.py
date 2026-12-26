import torch.nn.functional as F


def state_loss(predicted, target, mask):
    # Radians and meters
    scale = target.new_tensor([0.1] * 7 + [0.01] * 2)
    errors = F.smooth_l1_loss(predicted.float() / scale, target.float() / scale, reduction="none")
    return ((errors * mask).sum(-1) / mask.sum(-1).clamp_min(1)).mean()
