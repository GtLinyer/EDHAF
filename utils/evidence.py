import torch
import torch.nn.functional as F

from utils.losses import loglikelihood_loss, kl_divergence


def belief_alpha(seg_w, seg_s, num_classes=2):
    evidence_w = F.softplus(seg_w)
    alpha_w = evidence_w + 1
    strength_w = torch.sum(evidence_w, dim=1, keepdim=True)
    belief_w = evidence_w / strength_w
    uncertainty_w = num_classes / strength_w
    p_w = alpha_w / strength_w

    evidence_s = F.softplus(seg_s)
    alpha_s = evidence_s + 1
    strength_s = torch.sum(evidence_s, dim=1, keepdim=True)
    belief_s = evidence_s / strength_s
    uncertainty_s = num_classes / strength_s
    p_s = alpha_s / strength_s

    return (evidence_w,
            evidence_s,
            strength_w,
            strength_s,
            belief_w,
            belief_s,
            uncertainty_w,
            uncertainty_s,
            p_w,
            p_s)


def belief_alpha_sig(seg, num_classes=2):
    evidence = F.softplus(seg)
    alpha = evidence + 1
    strength = torch.sum(evidence, dim=1, keepdim=True)
    belief = evidence / strength
    uncertainty = num_classes / strength
    p = alpha / strength

    return (evidence,
            strength,
            belief,
            uncertainty,
            p)


def transform_evidence(t):
    t = t.view(t.size(0), t.size(1), -1)
    t = t.transpose(1, 2)
    t = t.contiguous().view(-1, t.size(2))
    return t


def evidence_process(outputs_w, outputs_s, epoch_num, scrib_batch, num_classes):
    (evidence_w,
     evidence_s,
     _, _, _, _,
     uncertainty_w,
     uncertainty_s,
     _, _) = belief_alpha(outputs_w, outputs_s)

    alpha_w = transform_evidence(evidence_w + 1)
    alpha_s = transform_evidence(evidence_s + 1)

    annealing_coef = torch.min(
        torch.tensor(1.0, dtype=torch.float32),
        torch.tensor(epoch_num / 10, dtype=torch.float32),
    )

    scrib = torch.nn.functional.one_hot(scrib_batch.long(), num_classes + 1)
    scrib = scrib.view(-1, num_classes + 1)

    scrib_without_bg = scrib[:, :num_classes]
    scrib_with_bg = scrib[:, num_classes: num_classes + 1]
    scrib_fg = 1 - scrib_with_bg

    loss_edl_w = (loglikelihood_loss(scrib_without_bg, alpha_w) + annealing_coef *
                  kl_divergence(alpha=(alpha_w - 1) * (1 - scrib_without_bg) + 1, num_classes=num_classes))
    loss_edl_s = (loglikelihood_loss(scrib_without_bg, alpha_s) + annealing_coef *
                  kl_divergence(alpha=(alpha_s - 1) * (1 - scrib_without_bg) + 1, num_classes=num_classes))

    loss_edl = (loss_edl_w + loss_edl_s) * scrib_fg / 2
    loss_edl = loss_edl.sum() / (scrib_fg.sum() + 1e-6)
    return uncertainty_w, uncertainty_s, loss_edl


def compute_edl_loss(outputs_w, outputs_s, epoch_num, scrib_w_batch, scrib_s_batch, num_classes):
    (evidence_w,
     evidence_s,
     _, _, _, _, _, _, _, _) = belief_alpha(outputs_w, outputs_s)

    alpha_w = transform_evidence(evidence_w + 1)
    alpha_s = transform_evidence(evidence_s + 1)

    annealing_coef = torch.min(
        torch.tensor(1.0, dtype=torch.float32),
        torch.tensor(epoch_num / 10, dtype=torch.float32),
    )

    scrib_w = torch.nn.functional.one_hot(scrib_w_batch.long(), num_classes + 1)
    scrib_w = scrib_w.view(-1, num_classes + 1)

    scrib_w_without_bg = scrib_w[:, :num_classes]
    scrib_w_with_bg = scrib_w[:, num_classes: num_classes + 1]
    scrib_w_fg = 1 - scrib_w_with_bg

    scrib_s = torch.nn.functional.one_hot(scrib_s_batch.long(), num_classes + 1)
    scrib_s = scrib_s.view(-1, num_classes + 1)

    scrib_s_without_bg = scrib_s[:, :num_classes]
    scrib_s_with_bg = scrib_s[:, num_classes: num_classes + 1]
    scrib_s_fg = 1 - scrib_s_with_bg

    loss_edl_w = (loglikelihood_loss(scrib_w_without_bg, alpha_w) + annealing_coef *
                  kl_divergence(alpha=(alpha_w - 1) * (1 - scrib_w_without_bg) + 1, num_classes=num_classes))
    loss_edl_s = (loglikelihood_loss(scrib_s_without_bg, alpha_s) + annealing_coef *
                  kl_divergence(alpha=(alpha_s - 1) * (1 - scrib_s_without_bg) + 1, num_classes=num_classes))

    loss_edl_w = (loss_edl_w * scrib_w_fg).sum() / (scrib_w_fg.sum() + 1e-6)
    loss_edl_s = (loss_edl_s * scrib_s_fg).sum() / (scrib_s_fg.sum() + 1e-6)
    loss_edl = (loss_edl_w + loss_edl_s) / 2
    return loss_edl
