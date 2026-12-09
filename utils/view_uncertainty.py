"""Snapshot predictive uncertainty for the fixed model's SH DC parameters.

This estimates diagonal Fisher information from observed-view Jacobians under
unit RGB noise. It does not accumulate OUGS's training-time EMA.
"""
import math

import torch


def uncertainty_options(config):
    options = config.get("uncertainty")
    if options is None:
        return None
    defaults = {"probes": 8, "max_image_size": 320, "damping": 0.01, "seed": 0}
    if not isinstance(options, dict) or set(options) - defaults.keys():
        raise ValueError("uncertainty must be an object with probes/max_image_size/damping/seed")
    options = dict(defaults, **options)
    for key in ("probes", "max_image_size"):
        if type(options[key]) is not int or options[key] < 1:
            raise ValueError("uncertainty.{} must be a positive integer".format(key))
    damping = options["damping"]
    if type(damping) not in (float, int) or not math.isfinite(damping) or damping <= 0:
        raise ValueError("uncertainty.damping must be finite and positive")
    if type(options["seed"]) is not int or not 0 <= options["seed"] < 2**63:
        raise ValueError("uncertainty.seed must be a nonnegative 63-bit integer")
    if not config["observed_ids"]:
        raise ValueError("Uncertainty estimation requires at least one observed camera")
    return options


def squared_vjps(image, parameters, probes, generator):
    """Yield (J.T @ z)^2 for independent random +/-1 RGB probes."""
    for i in range(probes):
        signs = torch.empty_like(image).bernoulli_(0.5, generator=generator).mul_(2).sub_(1)
        gradient, = torch.autograd.grad(image, parameters, grad_outputs=signs,
                                        retain_graph=i + 1 < probes)
        yield gradient.detach().square()


@torch.enable_grad()
def estimate_dc_variance(render_rgb, cameras, dc, probes, damping, seed):
    """Return 1 / (estimated diag(sum(J.T @ J)) + damping) for the observed views."""
    generator = torch.Generator(device=dc.device).manual_seed(seed)
    fisher = torch.zeros_like(dc)
    for camera in cameras:
        image = render_rgb(camera)
        for squared in squared_vjps(image, dc, probes, generator):
            fisher.add_(squared, alpha=1.0 / probes)
        del image

    if not torch.isfinite(fisher).all() or not (fisher > 0).any():
        raise RuntimeError("No usable DC Fisher information from observed views")
    variance = (fisher + damping).reciprocal_()
    if not torch.isfinite(variance).all():
        raise RuntimeError("Nonfinite DC parameter variance; check damping and gradients")
    return variance


@torch.enable_grad()
def predictive_score(render_rgb, camera, dc, variance, probes, seed):
    """Estimate mean predictive RGB variance = trace(J Cov J.T) / RGB entries."""
    # Matching pixel grids use the same probe sequence for each ranked camera.
    generator = torch.Generator(device=dc.device).manual_seed(seed)
    image = render_rgb(camera)
    score = torch.zeros((), device=image.device, dtype=torch.float64)
    for squared in squared_vjps(image, dc, probes, generator):
        score.add_((squared * variance).sum(dtype=torch.float64))
    return (score / (probes * image.numel())).item()
