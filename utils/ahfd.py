import torch
import torch.nn.functional as F


def _subsample_index(idx, max_num):
    if idx.numel() <= max_num:
        return idx
    perm = torch.randperm(idx.numel(), device=idx.device)[:max_num]
    return idx[perm]


@torch.no_grad()
def _class_gaussian(feats, mask, ridge=1e-2, min_count=64, max_count=20000):
    idx = torch.nonzero(mask, as_tuple=False).squeeze(1)
    if idx.numel() < min_count:
        return None
    idx = _subsample_index(idx, max_count)
    x = feats[idx].float()
    mu = x.mean(dim=0)
    xc = x - mu
    n = x.shape[0]
    cov = (xc.t() @ xc) / max(n - 1, 1)

    t = cov.shape[0]
    eye = torch.eye(t, device=cov.device, dtype=cov.dtype)
    trace = torch.diagonal(cov).mean().clamp_min(1e-6)
    cov = cov + (ridge * trace) * eye

    try:
        prec = torch.linalg.inv(cov)
    except Exception:
        prec = torch.linalg.pinv(cov)
    return mu.detach(), prec.detach()


def mahalanobis2(x, mu, prec):
    d = x.to(mu.dtype) - mu
    return ((d @ prec) * d).sum(dim=-1).clamp_min(0.0)


def boundary_refinement_loss(feats, pred, unc, thr=0.9, delta=3.0,
                             max_voxels=1024, min_count=64, max_count=20000):
    b, t = feats.shape[0], feats.shape[1]
    feats = feats.permute(0, 2, 3, 4, 1).reshape(b, -1, t)
    pred = pred.reshape(b, -1)
    unc = unc.reshape(b, -1)

    pull_total = feats.new_zeros(())
    push_total = feats.new_zeros(())
    pull_cnt, push_cnt = 0, 0

    for bi in range(b):
        u = unc[bi]
        u_norm = (u - u.min()) / (u.max() - u.min() + 1e-6)

        stats = {}
        for ci in torch.unique(pred[bi]).tolist():
            gauss = _class_gaussian(feats[bi], pred[bi] == ci,
                                    min_count=min_count, max_count=max_count)
            if gauss is not None:
                stats[ci] = gauss
        if len(stats) == 0:
            continue

        for ci, (mu, prec) in stats.items():
            hard_mask = (pred[bi] == ci) & (u_norm > thr)
            hard_idx = torch.nonzero(hard_mask, as_tuple=False).squeeze(1)
            if hard_idx.numel() > 0:
                hard_idx = _subsample_index(hard_idx, max_voxels)
                pull_total = pull_total + mahalanobis2(feats[bi][hard_idx], mu, prec).mean()
                pull_cnt += 1

            cls_idx = torch.nonzero(pred[bi] == ci, as_tuple=False).squeeze(1)
            if cls_idx.numel() > 0:
                cls_idx = _subsample_index(cls_idx, max_voxels)
                for cj, (mu_j, prec_j) in stats.items():
                    if cj == ci:
                        continue
                    md = mahalanobis2(feats[bi][cls_idx], mu_j, prec_j)
                    push_total = push_total + F.relu(delta - md).mean()
                    push_cnt += 1

    pull = pull_total / max(pull_cnt, 1)
    push = push_total / max(push_cnt, 1)

    if pull_cnt == 0:
        pull = feats.sum() * 0.0
    if push_cnt == 0:
        push = feats.sum() * 0.0
    return pull, push


def edge_alignment_loss(fea_w, fea_s, pred_w, pred_s, unc_w, unc_s,
                        thr=0.9, delta=3.0, zeta=0.1,
                        max_voxels=1024, min_count=64):
    if fea_w is None or fea_s is None:
        raise ValueError('edge_alignment_loss needs the penultimate feature map (out_all=True)')

    pull_w, push_w = boundary_refinement_loss(fea_w, pred_w, unc_w, thr=thr, delta=delta,
                                              max_voxels=max_voxels, min_count=min_count)
    pull_s, push_s = boundary_refinement_loss(fea_s, pred_s, unc_s, thr=thr, delta=delta,
                                              max_voxels=max_voxels, min_count=min_count)
    return pull_w + pull_s + zeta * (push_w + push_s)
