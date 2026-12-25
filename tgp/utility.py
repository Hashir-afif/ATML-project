"""Transfer utility of candidate positive pairs.

For adapter parameters theta, candidate pair p with contrastive loss l_p(theta) and a
probe batch from a disjoint source domain with classification loss L_probe(theta):

    u_p = < grad_theta l_p , grad_theta L_probe >

A small SGD step on l_p changes the probe loss by about -lr * u_p, so u_p > 0 means
aligning that pair is expected to also help recognition on the probe domain.

Rather than materialising one gradient per pair, we compute every u_p at once as a
Jacobian-vector product: u = J_theta[l](theta) @ g_probe, i.e. the directional derivative
of the vector of pair losses along g_probe. This costs about one extra forward pass and is
mathematically identical to the explicit per-pair dot products (see tests/test_utility.py).
"""
import torch
import torch.nn.functional as F
from torch.func import functional_call, jvp

from .losses import pair_losses


def adapter_params(model):
    return {k: v for k, v in model.adapter.named_parameters()}


def probe_gradient(model, x_probe, y_probe):
    """Gradient of the probe classification loss w.r.t. adapter parameters (detached)."""
    params = adapter_params(model)
    h = model.adapter(x_probe)
    loss = F.cross_entropy(model.classifier(h), y_probe)
    grads = torch.autograd.grad(loss, list(params.values()))
    return {k: g.detach() for k, g in zip(params, grads)}


def pair_utilities(model, x_pool, pairs, g_probe, tau, y=None):
    """u_p = <grad l_p, g_probe> for every pair p, via one forward-mode JVP. Returns [P] (detached)."""
    primals = {k: v.detach() for k, v in adapter_params(model).items()}

    def losses_fn(p):
        h = functional_call(model.adapter, p, (x_pool,))
        z = F.normalize(model.proj(h), dim=1)
        return pair_losses(z, pairs, tau, y)

    was_training = model.training
    model.eval()  # deterministic forward (matters only if the adapter uses dropout)
    with torch.no_grad():
        _, u = jvp(losses_fn, (primals,), (g_probe,))
    model.train(was_training)
    return u.detach()


def pair_grad_norms(model, x_pool, pairs, tau, y=None):
    """Exact ||grad l_p|| on the adapter for every pair, with one batched backward pass. Returns [P] (detached)."""
    params = adapter_params(model)
    z = F.normalize(model.proj(model.adapter(x_pool)), dim=1)
    losses = pair_losses(z, pairs, tau, y)
    eye = torch.eye(len(losses), device=losses.device, dtype=losses.dtype)
    grads = torch.autograd.grad(losses, list(params.values()), grad_outputs=eye, is_grads_batched=True)
    return sum(g.flatten(1).square().sum(1) for g in grads).sqrt().detach()


def pair_utilities_explicit(model, x_pool, pairs, g_probe, tau, y=None):
    """Reference implementation: one backward per pair. Slow; used for testing only."""
    params = adapter_params(model)
    h = model.adapter(x_pool)
    z = F.normalize(model.proj(h), dim=1)
    losses = pair_losses(z, pairs, tau, y)
    out = []
    for p in range(len(pairs)):
        grads = torch.autograd.grad(losses[p], list(params.values()), retain_graph=True)
        out.append(sum((g * g_probe[k]).sum() for k, g in zip(params, grads)))
    return torch.stack(out).detach()
