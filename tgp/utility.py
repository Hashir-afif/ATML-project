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


def example_utilities(model, x_pool, y_pool, g_probe):
    """u_i = <grad CE_i, g_probe> on the adapter for every single example, with one JVP. The classifier is held fixed. Returns [N]."""
    primals = {k: v.detach() for k, v in adapter_params(model).items()}

    def losses_fn(p):
        return F.cross_entropy(model.classifier(functional_call(model.adapter, p, (x_pool,))), y_pool, reduction="none")

    was_training = model.training
    model.eval()
    with torch.no_grad():
        _, u = jvp(losses_fn, (primals,), (g_probe,))
    model.train(was_training)
    return u.detach()


def alignment(model, losses, weights, g_probe):
    """(cosine, reach) of one weighted step against the judge gradient c, on the adapter.

    losses: [P] item losses that still have their graph. cosine: between c and G = gradient of mean(weights * losses).
    reach: |projection of c onto the span of ALL item gradients| / |c|, so no choice of weights can give a cosine above it.
    """
    params = list(adapter_params(model).values())
    eye = torch.eye(len(losses), device=losses.device, dtype=losses.dtype)
    grads = torch.autograd.grad(losses, params, grad_outputs=eye, is_grads_batched=True, retain_graph=True)
    A = torch.cat([g.flatten(1) for g in grads], 1).detach().double()
    c = torch.cat([g_probe[k].flatten() for k in adapter_params(model)]).double()
    G = weights.detach().double() @ A
    b, (lam, V) = A @ c, torch.linalg.eigh(A @ A.T)
    keep = lam > 1e-9 * lam.max()
    proj = ((V.T @ b)[keep].square() / lam[keep]).sum().sqrt()
    return (G @ c / (G.norm() * c.norm()).clamp_min(1e-30)).item(), (proj / c.norm().clamp_min(1e-30)).item()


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
