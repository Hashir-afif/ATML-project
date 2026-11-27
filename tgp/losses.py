"""Contrastive losses: per-pair SupCon terms, pair selection/weighting, and PCL."""
import torch
import torch.nn.functional as F


def log_prob_matrix(z, tau):
    """SupCon log-probabilities log p(j | i) over all other samples in the batch."""
    logits = z @ z.T / tau
    eye = torch.eye(len(z), dtype=torch.bool, device=z.device)
    logits = logits.masked_fill(eye, float("-inf"))
    return logits - torch.logsumexp(logits, dim=1, keepdim=True)


def pair_losses(z, pairs, tau):
    """Symmetric SupCon loss of each positive pair (i, j): -(log p(j|i) + log p(i|j)) / 2.

    z: [N, d] L2-normalised embeddings; pairs: [P, 2] long. Returns [P].
    """
    lp = log_prob_matrix(z, tau)
    i, j = pairs[:, 0], pairs[:, 1]
    return -(lp[i, j] + lp[j, i]) / 2


def select_hard_pairs(z, y, dom, dom_a, dom_b, max_pairs, mode="hard", gen=None):
    """Cross-domain same-class candidate pairs (i in dom_a, j in dom_b).

    mode="hard" keeps the `max_pairs` least similar (hardest) ones; "random" keeps a random subset.
    Returns (pairs [P, 2], cosine similarity [P]).
    """
    with torch.no_grad():
        ia = torch.where(dom == dom_a)[0]
        ib = torch.where(dom == dom_b)[0]
        same = y[ia][:, None] == y[ib][None, :]
        sim = z[ia] @ z[ib].T
        ra, rb = torch.where(same)
        s = sim[ra, rb]
        if len(s) > max_pairs:
            if mode == "hard":
                keep = torch.topk(-s, max_pairs).indices
            else:
                keep = torch.randperm(len(s), generator=gen, device=s.device)[:max_pairs]
            ra, rb, s = ra[keep], rb[keep], s[keep]
        return torch.stack([ia[ra], ib[rb]], dim=1), s


def bounded_weights(score, floor, clip):
    """Map raw scores to bounded, mean-one pair weights.

    Only the positive part of the score earns extra weight; it is scaled to unit mean,
    clipped at `clip`, then mixed with a uniform floor:  w = floor + (1 - floor) * r.
    Weights are renormalised to mean 1 so the contrastive loss scale matches uniform SupCon.
    If no score is positive the weights fall back to uniform.
    """
    score = score.detach()
    pos = score.clamp(min=0)
    if pos.sum() <= 0:
        return torch.ones_like(score)
    r = (pos / pos.mean()).clamp(max=clip)
    w = floor + (1 - floor) * r
    return w / w.mean()


def pcl_loss(z, proxies, y, tau):
    """Proxy-based contrastive loss (Yao et al., CVPR 2022).

    Positive: the class proxy. Negatives: other proxies and other-class samples.
    z: [N, d] normalised embeddings; proxies: [C, d] normalised.
    """
    lp = z @ proxies.T / tau                      # [N, C]
    ls = z @ z.T / tau                            # [N, N]
    neg = y[:, None] != y[None, :]
    ls = ls.masked_fill(~neg, float("-inf"))
    denom = torch.logsumexp(torch.cat([lp, ls], dim=1), dim=1)
    return (denom - lp.gather(1, y[:, None]).squeeze(1)).mean()
