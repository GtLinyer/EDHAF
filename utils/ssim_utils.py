import torch
import torch.nn.functional as F

_KCACHE = {}


def gaussian_kernel_3d(window_size=11, sigma=1.5, channels=1, dtype=torch.float32, device=None):
    key = (window_size, sigma, channels, dtype, str(device))
    if key in _KCACHE:
        return _KCACHE[key]

    coords = torch.arange(window_size, dtype=torch.float32) - (window_size - 1) / 2.0
    g = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g = g / g.sum()
    k = g[:, None, None] * g[None, :, None] * g[None, None, :]
    k = k.view(1, 1, window_size, window_size, window_size)
    k = k.expand(channels, 1, window_size, window_size, window_size).contiguous()
    k = k.to(dtype=dtype, device=device)
    _KCACHE[key] = k
    return k


def _filter(x, kernel, pad):
    return F.conv3d(x, kernel, padding=pad, groups=x.shape[1])


def ssim_3d(x, y, window_size=11, sigma=1.5, data_range=1.0,
            K1=0.01, K2=0.03, size_average=True):
    assert x.shape == y.shape, 'ssim_3d: shape mismatch {} vs {}'.format(x.shape, y.shape)

    dtype = x.dtype if x.dtype in (torch.float32, torch.float64) else torch.float32
    x = x.to(dtype)
    y = y.to(dtype)

    channels = x.shape[1]
    kernel = gaussian_kernel_3d(window_size, sigma, channels, dtype=x.dtype, device=x.device)
    pad = window_size // 2

    mu_x = _filter(x, kernel, pad)
    mu_y = _filter(y, kernel, pad)

    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x2 = _filter(x * x, kernel, pad) - mu_x2
    sigma_y2 = _filter(y * y, kernel, pad) - mu_y2
    sigma_xy = _filter(x * y, kernel, pad) - mu_xy

    C1 = (K1 * data_range) ** 2
    C2 = (K2 * data_range) ** 2

    ssim_map = ((2 * mu_xy + C1) * (2 * sigma_xy + C2)) / \
               ((mu_x2 + mu_y2 + C1) * (sigma_x2 + sigma_y2 + C2))

    per_sample = ssim_map.mean(dim=(1, 2, 3, 4))
    if size_average:
        return per_sample.mean()
    return per_sample


@torch.no_grad()
def cube_ssim(ref_cube, cand_cubes, cube=32, window_size=11, sigma=1.5):
    ref = ref_cube.reshape(1, 1, cube, cube, cube)
    cand = cand_cubes.reshape(-1, 1, cube, cube, cube)
    ref = ref.expand(cand.shape[0], 1, cube, cube, cube)
    return ssim_3d(ref, cand, window_size=window_size, sigma=sigma, size_average=False)
