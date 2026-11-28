from dataclasses import dataclass

import torch

from utils.ahfd import edge_alignment_loss
from utils.edhe import (adaptive_evidence_reg, dirichlet_alignment_loss, discrepancy_loss,
                        edl_forward, fuse_prediction, phase_weight,
                        uncertainty_weighted_pseudo_loss)


@dataclass
class EDHAFConfig:
    beta: float = 1.5
    eta: float = 0.05
    tau: float = 0.3
    gamma: float = 3.0
    lam_reg: float = 0.01
    unc_thr: float = 0.9
    delta: float = 3.0
    zeta: float = 0.1
    kappa: float = 5.0
    t0_ratio: float = 0.4
    use_phase: bool = True
    w_dis: float = 0.05
    w_align: float = 0.05
    w_ps: float = 0.05
    w_edge: float = 0.02
    w_reg: float = 1.0
    max_voxels: int = 2048
    max_voxels_wide: int = 32768
    max_voxels_edge: int = 1024
    min_count: int = 64


def compute_edhaf_terms(logits_w, logits_s, scrib, fea_w, fea_s, num_classes,
                        iter_num, max_iterations, cfg: EDHAFConfig):
    device = logits_w.device

    phi = phase_weight(iter_num, max_iterations, cfg.t0_ratio, cfg.kappa) \
        if cfg.use_phase else 1.0

    with torch.no_grad():
        p_hat, y_hat, w_u = fuse_prediction(logits_w, logits_s)
        _, _, _, _, u_w, p_w = edl_forward(logits_w)
        _, _, _, _, u_s, p_s = edl_forward(logits_s)
        pred_w = p_w.argmax(dim=1)
        pred_s = p_s.argmax(dim=1)

    dis = discrepancy_loss(logits_w, logits_s, scrib, num_classes,
                           eta=cfg.eta, tau=cfg.tau, max_voxels=cfg.max_voxels_wide)

    align = (dirichlet_alignment_loss(logits_w, scrib, y_hat, num_classes,
                                      max_voxels=cfg.max_voxels)
             + dirichlet_alignment_loss(logits_s, scrib, y_hat, num_classes,
                                        max_voxels=cfg.max_voxels))

    ps = uncertainty_weighted_pseudo_loss(logits_w, logits_s, y_hat, w_u, beta=cfg.beta,
                                          max_voxels=cfg.max_voxels_wide)

    reg = adaptive_evidence_reg(logits_w, logits_s, scrib, num_classes,
                                lam=cfg.lam_reg, gamma=cfg.gamma,
                                max_voxels=cfg.max_voxels_wide)

    if fea_w is not None and fea_s is not None:
        edge = edge_alignment_loss(fea_w, fea_s, pred_w, pred_s, u_w, u_s,
                                   thr=cfg.unc_thr, delta=cfg.delta, zeta=cfg.zeta,
                                   max_voxels=cfg.max_voxels_edge, min_count=cfg.min_count)
    else:
        edge = torch.zeros((), device=device)

    total = ((1.0 - phi) * (cfg.w_dis * dis + cfg.w_align * align)
             + phi * (cfg.w_ps * ps + cfg.w_reg * reg + cfg.w_edge * edge))

    return {
        'total': total,
        'dis': dis.detach(),
        'align': align.detach(),
        'ps': ps.detach(),
        'reg': reg.detach(),
        'edge': edge.detach(),
        'phi': phi,
        'pseudo': y_hat,
        'w_u': w_u,
    }
