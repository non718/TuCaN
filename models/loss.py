import torch
import torch.nn.functional as F


def _gt_recon(gt_core, factor1, factor2, factor3):
    return torch.einsum('btjkl,bhj,bwk,bcl->bthwc',
                        gt_core, factor1, factor2, factor3)


def recon_loss_fn(pred_recon, gt_core, factor1, factor2, factor3,
                  white_weight=1.0, use_l1=False, motion_weight=0.0):
    gt_recon = _gt_recon(gt_core, factor1, factor2, factor3)

    if use_l1:
        err_per = (pred_recon - gt_recon).abs()
    else:
        err_per = (pred_recon - gt_recon).pow(2)

    if motion_weight > 0.0:
        temporal_var = gt_recon.var(dim=1, keepdim=True)
        w = 1.0 + motion_weight * (temporal_var / (temporal_var.mean() + 1e-8))
        return (w * err_per).sum() / w.sum()

    if white_weight is not None and white_weight != 1.0:
        brightness = (gt_recon.mean(dim=-1, keepdim=True) + 1.0) * 0.5
        w = 1.0 + (float(white_weight) - 1.0) * brightness
        w = w.clamp(min=1e-6)
        return (w * err_per).sum() / w.sum()
    return err_per.mean()


def core_smooth_loss_fn(pred_core):
    if pred_core.shape[1] <= 1:
        return torch.tensor(0.0, device=pred_core.device)
    return (pred_core[:, 1:] - pred_core[:, :-1]).abs().mean()


def recon_temporal_stability_loss_fn(pred_recon):
    mean_per_t = pred_recon.mean(dim=(2, 3, 4))
    if mean_per_t.shape[1] <= 1:
        return torch.tensor(0.0, device=pred_recon.device)
    var_t = mean_per_t.var(dim=1).mean()
    return var_t


def orthogonality_loss_fn(basisnet_output):
    total = 0.0
    for factor in basisnet_output:
        gram = torch.bmm(factor.transpose(1, 2), factor)
        eye = torch.eye(gram.shape[-1], device=gram.device, dtype=gram.dtype).unsqueeze(0)
        total = total + F.mse_loss(gram, eye.expand_as(gram))
    return total
