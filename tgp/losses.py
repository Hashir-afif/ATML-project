"""Contrastive losses: per-pair SupCon terms, pair selection/weighting, and PCL."""
import torch
import torch.nn.functional as F


def log_prob_matrix(z, tau, y=None):
    """SupCon log-probabilities log p(j | i) over all other samples in the batch.

    If labels `y` are given, the denominator for (i, j) holds only j and the other-class samples,
    so same-class samples that are not the selected partner are no longer pushed away.
    """
    logits = z @ z.T / tau
    eye = torch.eye(len(z), dtype=torch.bool, device=z.device)
    logits = logits.masked_fill(eye, float("-inf"))
    if y is None:
        return logits - torch.logsumexp(logits, dim=1, keepdim=True)
    same = y[:, None] == y[None, :]
    neg = torch.logsumexp(logits.masked_fill(same, float("-inf")), dim=1, keepdim=True)
    # diagonal is never read; set to 0 so that its gradients stay finite
    logits = logits.masked_fill(eye, 0.0)
    return logits - torch.logaddexp(logits, neg.clamp(min=-1e4))


def pair_losses(z, pairs, tau, y=None):
    """Symmetric SupCon loss of each positive pair (i, j): -(log p(j|i) + log p(i|j)) / 2.

    z: [N, d] L2-normalised embeddings; pairs: [P, 2] long. Returns [P].
    y: optional labels; see log_prob_matrix.
    """
    lp = log_prob_matrix(z, tau, y)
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


def reweight_by_class(w, cls, how, num_classes, prior=None):
    """Split a judge's weights [N] into their class part and the rest. All three have mean 1 over the batch (if w has).

    class_only    every item gets the mean weight of its class in this batch
    within_class  weight / mean weight of its class in this batch; a class whose mean is 0 gets weight 1
    class_prior   no judge: prior[class], rescaled to mean 1 in the batch
    """
    if how == "class_prior":
        p = prior[cls]
        return p / p.mean().clamp_min(1e-12)
    n = torch.zeros(num_classes, device=w.device, dtype=w.dtype).index_add_(0, cls, torch.ones_like(w))
    mean = (torch.zeros_like(n).index_add_(0, cls, w) / n.clamp_min(1))[cls]
    if how == "class_only":
        return mean
    return torch.where(mean > 0, w / mean.clamp_min(1e-12), torch.ones_like(w))


def corrupt_pairs(pairs, y, partner_pool, frac, gen):
    """Swap the partner of a random `frac` of pairs for a wrong-class sample. Returns (pairs, bad mask)."""
    pairs = pairs.clone()
    wrong = (y[pairs[:, 0]][:, None] != y[partner_pool][None, :]).float()
    bad = (torch.rand(len(pairs), generator=gen, device=y.device) < frac) & (wrong.sum(1) > 0)
    if bad.any():
        pairs[bad, 1] = partner_pool[torch.multinomial(wrong[bad], 1, generator=gen).squeeze(1)]
    return pairs, bad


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


def gated_weights(score, floor, clip):
    """Like bounded_weights, but total contrastive pressure follows the scores.

    gate = sum(positive scores) / sum(|scores|), in [0, 1]. There is no renormalisation after clipping,
    so no weight exceeds max(clip, 1), and the loss switches off when every pair looks harmful.
    """
    score = score.detach()
    pos = score.clamp(min=0)
    if pos.sum() <= 0:
        return torch.zeros_like(score)
    gate = pos.sum() / score.abs().sum()
    r = (pos / pos.mean()).clamp(max=clip)
    return gate * (floor + (1 - floor) * r)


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
