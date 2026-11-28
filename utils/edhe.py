import math

import torch
import torch.nn.functional as F

from utils.losses import kl_divergence


def edl_forward(logits):
    evidence = F.softplus(logits)
    alpha = evidence + 1.0
    strength = evidence.sum(dim=1, keepdim=True) + 1.0
    belief = evidence / strength
    num_classes = logits.shape[1]
    uncertainty = num_classes / strength
    prob = alpha / strength
    return evidence, alpha, strength, belief, uncertainty, prob


def kl_to_uniform(alpha, num_classes):
    return kl_divergence(alpha=alpha, num_classes=num_classes)


def kl_dirichlet(a, b):
    if b.dim() == 1:
        b = b.unsqueeze(0).expand_as(a)
    sa = a.sum(dim=-1, keepdim=True)
    sb = b.sum(dim=-1, keepdim=True)
    return (torch.lgamma(sa) - torch.lgamma(a).sum(dim=-1, keepdim=True)
            - torch.lgamma(sb) + torch.lgamma(b).sum(dim=-1, keepdim=True)
            + ((a - b) * (torch.digamma(a) - torch.digamma(sa))).sum(dim=-1, keepdim=True))


def normalize01(x, eps=1e-6):
    b = x.shape[0]
    flat = x.reshape(b, -1)
    mn = flat.min(dim=1, keepdim=True)[0].view(b, *([1] * (x.dim() - 1)))
    mx = flat.max(dim=1, keepdim=True)[0].view(b, *([1] * (x.dim() - 1)))
    return (x - mn) / (mx - mn + eps)


def _subsample_index(idx, max_num):
    if idx.numel() <= max_num:
        return idx
    perm = torch.randperm(idx.numel(), device=idx.device)[:max_num]
    return idx[perm]


def _pick_columns(n_total, max_num, device):
    if n_total <= max_num:
        return torch.arange(n_total, device=device)
    return torch.randperm(n_total, device=device)[:max_num]


def dempster_conflict(belief_w, belief_s):
    return (1.0 - (belief_w * belief_s).sum(dim=1, keepdim=True)).clamp(min=0.0, max=1.0)


def discrepancy_loss(logits_w, logits_s, scrib, num_classes, eta=0.05, tau=0.3,
                     max_voxels=32768):
    b = logits_w.shape[0]
    lw = logits_w.flatten(2)
    ls = logits_s.flatten(2)
    unlabeled = (scrib.squeeze(1).long() == num_classes).flatten(1)

    total = logits_w.new_zeros(())
    count = 0
    for bi in range(b):
        idx = torch.nonzero(unlabeled[bi], as_tuple=False).squeeze(1)
        if idx.numel() == 0:
            continue
        idx = _subsample_index(idx, max_voxels)
        xw = lw[bi][:, idx].t()
        xs = ls[bi][:, idx].t()

        _, alpha_w, _, belief_w, _, _ = edl_forward(xw)
        _, alpha_s, _, belief_s, _, _ = edl_forward(xs)

        conflict = dempster_conflict(belief_w, belief_s).squeeze(1)
        m_conf = (conflict.detach() > tau).float()
        kl_w = kl_to_uniform(alpha_w, num_classes).squeeze(1)
        kl_s = kl_to_uniform(alpha_s, num_classes).squeeze(1)

        total = total + (conflict + eta * m_conf * (kl_w + kl_s)).mean()
        count += 1

    if count == 0:
        return logits_w.sum() * 0.0
    return total / count


def dirichlet_alignment_loss(logits, scrib, pred, num_classes,
                             max_voxels=2048, min_scribble=16):
    b, k = logits.shape[0], logits.shape[1]
    lf = logits.flatten(2)
    sc = scrib.squeeze(1).long().flatten(1)
    pr = pred.flatten(1).long()

    total = logits.new_zeros(())
    count = 0
    for bi in range(b):
        anchor_sets, target_sets = {}, {}
        for ci in range(num_classes):
            sc_idx = torch.nonzero(sc[bi] == ci, as_tuple=False).squeeze(1)
            if sc_idx.numel() >= min_scribble:
                anchor_sets[ci] = _subsample_index(sc_idx, max_voxels)
            un_idx = torch.nonzero((sc[bi] == num_classes) & (pr[bi] == ci),
                                   as_tuple=False).squeeze(1)
            if un_idx.numel() > 0:
                target_sets[ci] = _subsample_index(un_idx, max_voxels)

        if len(anchor_sets) == 0 or len(target_sets) == 0:
            continue

        used = torch.unique(torch.cat(list(anchor_sets.values()) + list(target_sets.values())))
        alpha = edl_forward(lf[bi][:, used].t())[1]

        for ci, tgt in target_sets.items():
            if ci not in anchor_sets:
                continue
            a_pos = torch.searchsorted(used, anchor_sets[ci])
            anchor = alpha[a_pos].mean(dim=0).detach()
            t_pos = torch.searchsorted(used, tgt)
            total = total + kl_dirichlet(alpha[t_pos], anchor).mean()
            count += 1

    if count == 0:
        return logits.sum() * 0.0
    return total / count


@torch.no_grad()
def fuse_prediction(logits_w, logits_s):
    _, _, _, _, u_w, p_w = edl_forward(logits_w)
    _, _, _, _, u_s, p_s = edl_forward(logits_s)

    u_sum = u_w + u_s + 1e-6
    omega_w = u_s / u_sum
    omega_s = u_w / u_sum
    p_hat = omega_w * p_w + omega_s * p_s

    w_u = normalize01(u_w + u_s)
    return p_hat, p_hat.argmax(dim=1), w_u


def uncertainty_weighted_pseudo_loss(logits_w, logits_s, y_hat, w_u, beta=1.5,
                                     max_voxels=65536):
    b, k = logits_w.shape[0], logits_w.shape[1]
    lw = logits_w.flatten(2)
    ls = logits_s.flatten(2)
    y = y_hat.flatten(1).long()
    weight_map = w_u.squeeze(1).detach().flatten(1)

    idx = _pick_columns(lw.shape[-1], max_voxels, lw.device)
    xw = lw[:, :, idx].permute(0, 2, 1).reshape(-1, k)
    xs = ls[:, :, idx].permute(0, 2, 1).reshape(-1, k)
    yt = y[:, idx].reshape(-1)
    wt = weight_map[:, idx].reshape(-1).pow(beta)

    ce = (F.cross_entropy(xw, yt, reduction='none')
          + F.cross_entropy(xs, yt, reduction='none'))
    return (wt * ce).mean()


def adaptive_evidence_reg(logits_w, logits_s, scrib, num_classes, lam=0.01, gamma=3.0,
                          max_voxels=32768):
    b, k = logits_w.shape[0], logits_w.shape[1]
    scrib_flat = scrib.squeeze(1).long().flatten(1)

    total = logits_w.new_zeros(())
    for logits in (logits_w, logits_s):
        lf = logits.flatten(2)
        idx = _pick_columns(lf.shape[-1], max_voxels, lf.device)
        x = lf[:, :, idx].permute(0, 2, 1).reshape(-1, k)
        y = F.one_hot(scrib_flat[:, idx].reshape(-1), num_classes + 1)[..., :num_classes].float()

        _, alpha, strength, _, _, _ = edl_forward(x)
        s_bar = strength.mean().detach()
        lam_t = lam * torch.exp(-gamma * s_bar)

        alpha_tilde = (alpha - 1.0) * (1.0 - y) + 1.0
        kl = kl_to_uniform(alpha_tilde, num_classes)
        total = total + lam_t * kl.mean()
    return total / 2.0


def phase_weight(iter_num, max_iterations, t0_ratio=0.4, kappa=5.0):
    t = float(iter_num) / float(max(max_iterations, 1))
    return float(1.0 / (1.0 + math.exp(-kappa * (t - t0_ratio))))
