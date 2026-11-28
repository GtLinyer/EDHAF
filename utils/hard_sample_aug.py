import torch
from functorch.einops import rearrange

from utils.ssim_utils import cube_ssim


def _uncertainty_stats(uncertainty, p, n_parts):
    u = rearrange(uncertainty, 'b c (h p1) (w p2) (l p3) -> b c (h w l) (p1 p2 p3)',
                  p1=p, p2=p, p3=p)
    return torch.mean(u.detach(), dim=3)


@torch.no_grad()
def act_data_aug_ssim(volume_w_batch, volume_s_batch, scrib_batch,
                      uncertainty_w, uncertainty_s,
                      p=32, n_parts=3, top_k=3, n_low=6,
                      window_size=11, sigma=1.5):
    batch_num = volume_s_batch.shape[0]
    num_cubes = n_parts ** 3

    def _to_cubes(x):
        return rearrange(x, 'b c (h p1) (w p2) (l p3) -> b c (h w l) (p1 p2 p3)',
                         p1=p, p2=p, p3=p)

    def _to_volume(x):
        return rearrange(x, 'b c (h w l) (p1 p2 p3) -> b c (h p1) (w p2) (l p3)',
                         h=n_parts, w=n_parts, l=n_parts, p1=p, p2=p, p3=p)

    cube_w = _to_cubes(volume_w_batch.clone())
    cube_s = _to_cubes(volume_s_batch.clone())
    cube_scrib = _to_cubes(scrib_batch.clone())

    new_w = cube_w.clone()
    new_s = cube_s.clone()
    scrib_w = cube_scrib.clone()
    scrib_s = cube_scrib.clone()

    u_w_mean = _uncertainty_stats(uncertainty_w, p, n_parts)
    u_s_mean = _uncertainty_stats(uncertainty_s, p, n_parts)

    top_k = min(top_k, num_cubes)
    n_low = min(n_low, num_cubes)

    _, w_top_idx = u_w_mean.topk(top_k, dim=2, largest=True)
    _, s_top_idx = u_s_mean.topk(top_k, dim=2, largest=True)
    _, w_low_idx = u_w_mean.topk(n_low, dim=2, largest=False)
    _, s_low_idx = u_s_mean.topk(n_low, dim=2, largest=False)

    w_cut_out_idx = torch.zeros((batch_num, top_k, 1), dtype=torch.long, device=cube_w.device)
    s_cut_out_idx = torch.zeros((batch_num, top_k, 1), dtype=torch.long, device=cube_w.device)

    w_cut_patch = torch.zeros((batch_num, top_k, 1, p, p, p), dtype=cube_w.dtype, device=cube_w.device)
    s_cut_patch = torch.zeros((batch_num, top_k, 1, p, p, p), dtype=cube_w.dtype, device=cube_w.device)
    w_cut_scrib = torch.zeros((batch_num, top_k, 1, p, p, p), dtype=cube_w.dtype, device=cube_w.device)
    s_cut_scrib = torch.zeros((batch_num, top_k, 1, p, p, p), dtype=cube_w.dtype, device=cube_w.device)

    for b in range(batch_num):
        w_used, s_used = [], []

        for j in range(top_k):
            w_idx = w_top_idx[b][0][j]
            w_cut_patch[b, j, ...] = rearrange(cube_w[b, :, w_idx], 'c (p1 p2 p3) -> c p1 p2 p3',
                                               p1=p, p2=p, p3=p)
            w_cut_scrib[b, j, ...] = rearrange(cube_scrib[b, :, w_idx], 'c (p1 p2 p3) -> c p1 p2 p3',
                                               p1=p, p2=p, p3=p)
            w_cut_out_idx[b][j][0] = w_idx
            w_used.append(int(w_idx))

            cands = [int(i) for i in s_low_idx[b][0] if int(i) not in s_used]
            if len(cands) == 0:
                s_used.append(int(s_low_idx[b][0][0]))
                continue

            ref = cube_w[b, 0, w_idx].reshape(p, p, p)
            cand_tensor = torch.stack([cube_s[b, 0, i].reshape(p, p, p) for i in cands], dim=0)
            ssim_vals = cube_ssim(ref, cand_tensor, cube=p, window_size=window_size, sigma=sigma)
            best = cands[int(torch.argmin(ssim_vals))]

            s_used.append(best)
            new_s[b, :, best] = cube_w[b, :, w_idx].clone()
            scrib_s[b, :, best] = cube_scrib[b, :, w_idx].clone()

        for j in range(top_k):
            s_idx = s_top_idx[b][0][j]
            s_cut_patch[b, j, ...] = rearrange(cube_s[b, :, s_idx], 'c (p1 p2 p3) -> c p1 p2 p3',
                                               p1=p, p2=p, p3=p)
            s_cut_scrib[b, j, ...] = rearrange(cube_scrib[b, :, s_idx], 'c (p1 p2 p3) -> c p1 p2 p3',
                                               p1=p, p2=p, p3=p)
            s_cut_out_idx[b][j][0] = s_idx
            s_used.append(int(s_idx))

            cands = [int(i) for i in w_low_idx[b][0] if int(i) not in w_used]
            if len(cands) == 0:
                w_used.append(int(w_low_idx[b][0][0]))
                continue

            ref = cube_s[b, 0, s_idx].reshape(p, p, p)
            cand_tensor = torch.stack([cube_w[b, 0, i].reshape(p, p, p) for i in cands], dim=0)
            ssim_vals = cube_ssim(ref, cand_tensor, cube=p, window_size=window_size, sigma=sigma)
            best = cands[int(torch.argmin(ssim_vals))]

            w_used.append(best)
            new_w[b, :, best] = cube_s[b, :, s_idx].clone()
            scrib_w[b, :, best] = cube_scrib[b, :, s_idx].clone()

        for i in range(n_low):
            w_idx = int(w_low_idx[b][0][i])
            if w_idx not in w_used:
                new_w[b, :, w_idx] = 0
                scrib_w[b, :, w_idx] = 0
            s_idx = int(s_low_idx[b][0][i])
            if s_idx not in s_used:
                new_s[b, :, s_idx] = 0
                scrib_s[b, :, s_idx] = 0

    return (_to_volume(new_w), _to_volume(new_s),
            _to_volume(scrib_w), _to_volume(scrib_s),
            w_cut_out_idx, s_cut_out_idx,
            w_cut_patch, s_cut_patch,
            w_cut_scrib, s_cut_scrib)
