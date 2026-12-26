"""Direction loss that agrees with the return loss instead of fighting it."""
import torch
import torch.nn.functional as F


def direction_loss(pred: torch.Tensor, target: torch.Tensor, sigma) -> torch.Tensor:
    """
    BCE on the sign of the return, with logit = 1.6 * pred / sigma.

    For returns ~ N(mu, sigma), P(up) = Phi(mu/sigma) ~ sigmoid(1.6 mu/sigma), so
    this loss and MSE share one optimum: pred = mu. Feeding the raw return in as
    a logit (the V3 graph head) pulls `pred` towards log-odds instead, i.e. it
    inflates predictions and makes "predicted 8-day return" thresholds meaningless.
    sigma: std of the target, from TRAIN only; scalar or one value per horizon.
    """
    return F.binary_cross_entropy_with_logits(1.6 * pred / sigma, (target > 0).float())
