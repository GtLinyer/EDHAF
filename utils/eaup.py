import torch
import torch.nn.functional as F

from utils.edhe import edl_forward


def _switch_bn_to_eval(model):
    mods = [m for m in model.modules()
            if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d, torch.nn.BatchNorm3d))]
    states = [m.training for m in mods]
    for m in mods:
        m.eval()
    return mods, states


def _restore_bn(mods, states):
    for m, s in zip(mods, states):
        m.train(s)


def normalize01_per_sample(x, eps=1e-6):
    b = x.shape[0]
    flat = x.reshape(b, -1)
    mn = flat.min(dim=1, keepdim=True)[0].view(b, *([1] * (x.dim() - 1)))
    mx = flat.max(dim=1, keepdim=True)[0].view(b, *([1] * (x.dim() - 1)))
    return (x - mn) / (mx - mn + eps)


@torch.enable_grad()
def eaup_perturb(model, x, pseudo_label, w_u=None, eps=0.1, steps=1, freeze_bn=True):
    x_adv = x.detach().clone()
    mods, states = _switch_bn_to_eval(model) if freeze_bn else ([], [])
    try:
        for _ in range(max(1, int(steps))):
            x_adv.requires_grad_(True)
            logits = model(x_adv)
            loss = F.cross_entropy(logits, pseudo_label)
            grad = torch.autograd.grad(loss, x_adv, create_graph=False, retain_graph=False)[0]
            scale = 1.0 if w_u is None else (1.0 - w_u.clamp(0.0, 1.0))
            x_adv = (x_adv - scale * eps * torch.sign(grad)).detach()
    finally:
        _restore_bn(mods, states)
    return x_adv


@torch.no_grad()
def _single_branch_pseudo(model, x):
    mods, states = _switch_bn_to_eval(model)
    try:
        logits = model(x)
    finally:
        _restore_bn(mods, states)
    _, _, _, _, uncertainty, prob = edl_forward(logits)
    y_hat = prob.argmax(dim=1, keepdim=False)
    return y_hat, normalize01_per_sample(uncertainty)


def eaup_strong_view(model, x, eps=0.1, steps=1):
    y_hat, w_u = _single_branch_pseudo(model, x)
    return eaup_perturb(model, x, y_hat, w_u=w_u, eps=eps, steps=steps)
