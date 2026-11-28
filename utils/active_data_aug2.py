import torch
from functorch.einops import rearrange

from utils.distribution_utils import histogram_kl_divergence


def act_data_aug(volume_w_batch, volume_s_batch, scrib_batch, uncertainty_w, uncertainty_s):
    batch_num = volume_s_batch.shape[0]

    volume_w_batch = rearrange(volume_w_batch, 'b c (h p1) (w p2) (l p3) -> b c (h w l) (p1 p2 p3)',
                               p1=32, p2=32, p3=32)
    volume_s_batch = rearrange(volume_s_batch, 'b c (h p1) (w p2) (l p3) -> b c (h w l) (p1 p2 p3)',
                               p1=32, p2=32, p3=32)
    volume_w_new = volume_w_batch[:].clone()
    volume_s_new = volume_s_batch[:].clone()

    scrib_batch = rearrange(scrib_batch, 'b c (h p1) (w p2) (l p3) -> b c (h w l) (p1 p2 p3)',
                            p1=32, p2=32, p3=32)
    scrib_w_batch = scrib_batch[:].clone()
    scrib_s_batch = scrib_batch[:].clone()

    uncertainty_w = rearrange(uncertainty_w[:], 'b c (h p1) (w p2) (l p3) -> b c (h w l) (p1 p2 p3)',
                              p1=32, p2=32, p3=32)
    uncertainty_s = rearrange(uncertainty_s[:], 'b c (h p1) (w p2) (l p3) -> b c (h w l) (p1 p2 p3)',
                              p1=32, p2=32, p3=32)

    uncertainty_w_mean = torch.mean(uncertainty_w.detach(), dim=3)
    uncertainty_s_mean = torch.mean(uncertainty_s.detach(), dim=3)

    uncertainty_w_inv_mean = uncertainty_w_mean.max() - uncertainty_w_mean
    uncertainty_s_inv_mean = uncertainty_s_mean.max() - uncertainty_s_mean

    _, uncertainty_w_top3_idx = uncertainty_w_mean.topk(3, dim=2)
    _, uncertainty_s_top3_idx = uncertainty_s_mean.topk(3, dim=2)

    _, uncertainty_w_low6_indices = uncertainty_w_inv_mean.topk(6, dim=2)
    _, uncertainty_s_low6_indices = uncertainty_s_inv_mean.topk(6, dim=2)

    w_cut_out_idx = torch.zeros((batch_num, 3, 1), dtype=torch.long, device="cuda")
    s_cut_out_idx = torch.zeros((batch_num, 3, 1), dtype=torch.long, device="cuda")

    w_cut_patch = torch.zeros((batch_num, 3, 1, 32, 32, 32), dtype=torch.float32, device="cuda")
    s_cut_patch = torch.zeros((batch_num, 3, 1, 32, 32, 32), dtype=torch.float32, device="cuda")

    w_cut_scrib = torch.zeros((batch_num, 3, 1, 32, 32, 32), dtype=torch.float32, device="cuda")
    s_cut_scrib = torch.zeros((batch_num, 3, 1, 32, 32, 32), dtype=torch.float32, device="cuda")

    for b in range(batch_num):
        w_cut_idx = []
        s_cut_idx = []

        for j in range(3):
            w_idx = uncertainty_w_top3_idx[b][0][j]
            w_cut_patch[b, 0, ...] = rearrange(volume_w_batch[b, :, w_idx], 'c (p1 p2 p3) -> c p1 p2 p3',
                                               p1=32, p2=32, p3=32)
            w_cut_scrib[b, 0, ...] = rearrange(scrib_batch[b, :, w_idx], 'c (p1 p2 p3) -> c p1 p2 p3',
                                               p1=32, p2=32, p3=32)
            w_cut_idx.append(w_idx)
            w_cut_out_idx[b][j][0] = w_idx
            v_max = 0
            v_max_s_idx = -1
            for i in range(6):
                s_idx = uncertainty_s_low6_indices[b][0][i]
                if s_idx not in s_cut_idx:
                    v = histogram_kl_divergence(volume_w_batch[b][0][w_idx], volume_s_batch[b][0][s_idx])
                    if v > v_max:
                        v_max = v
                        v_max_s_idx = s_idx
            s_cut_idx.append(v_max_s_idx)
            volume_s_new[b][0][v_max_s_idx] = volume_w_batch[b][0][w_idx].clone()
            scrib_s_batch[b][0][v_max_s_idx] = scrib_batch[b][0][w_idx].clone()

        for j in range(3):
            s_idx = uncertainty_s_top3_idx[b][0][j]
            s_cut_patch[b, 0, ...] = rearrange(volume_s_batch[b, :, s_idx], 'c (p1 p2 p3) -> c p1 p2 p3',
                                               p1=32, p2=32, p3=32)
            s_cut_scrib[b, 0, ...] = rearrange(scrib_batch[b, :, s_idx], 'c (p1 p2 p3) -> c p1 p2 p3',
                                               p1=32, p2=32, p3=32)
            s_cut_idx.append(s_idx)
            s_cut_out_idx[b][j][0] = s_idx
            v_max = 0
            v_max_w_idx = -1
            for i in range(6):
                w_idx = uncertainty_w_low6_indices[b][0][i]
                if w_idx not in w_cut_idx:
                    v = histogram_kl_divergence(volume_w_batch[b][0][w_idx], volume_s_batch[b][0][s_idx])
                    if v > v_max:
                        v_max = v
                        v_max_w_idx = w_idx
            w_cut_idx.append(v_max_w_idx)
            volume_w_new[b][0][v_max_w_idx] = volume_s_batch[b][0][s_idx].clone()
            scrib_w_batch[b][0][v_max_w_idx] = scrib_batch[b][0][s_idx].clone()

        for i in range(6):
            w_idx = uncertainty_w_low6_indices[b][0][i]
            if w_idx not in w_cut_idx:
                volume_w_new[b][0][w_idx] = 0
                scrib_w_batch[b][0][w_idx] = 0
            s_idx = uncertainty_s_low6_indices[b][0][i]
            if s_idx not in s_cut_idx:
                volume_s_new[b][0][s_idx] = 0
                scrib_s_batch[b][0][s_idx] = 0

    volume_w_new = rearrange(volume_w_new, 'b c (h w l) (p1 p2 p3) -> b c (h p1) (w p2) (l p3)',
                             h=3, w=3, l=3, p1=32, p2=32, p3=32)
    volume_s_new = rearrange(volume_s_new, 'b c (h w l) (p1 p2 p3) -> b c (h p1) (w p2) (l p3)',
                             h=3, w=3, l=3, p1=32, p2=32, p3=32)

    scrib_w_batch = rearrange(scrib_w_batch, 'b c (h w l) (p1 p2 p3) -> b c (h p1) (w p2) (l p3)',
                              h=3, w=3, l=3, p1=32, p2=32, p3=32)
    scrib_s_batch = rearrange(scrib_s_batch, 'b c (h w l) (p1 p2 p3) -> b c (h p1) (w p2) (l p3)',
                              h=3, w=3, l=3, p1=32, p2=32, p3=32)

    return volume_w_new, volume_s_new, scrib_w_batch, scrib_s_batch, w_cut_out_idx, s_cut_out_idx, \
           w_cut_patch, s_cut_patch, w_cut_scrib, s_cut_scrib


def get_cut_label(label, cut_idx):
    batch_num = label.shape[0]
    label = rearrange(label, 'b (h p1) (w p2) (l p3)->b (h w l) (p1 p2 p3)', p1=32, p2=32, p3=32)
    cut_label = torch.zeros((batch_num, 3, 32768), dtype=torch.float32, device="cuda")

    for b in range(batch_num):
        cut_label[b][0] = label[b, cut_idx[b][0]]
        cut_label[b][1] = label[b, cut_idx[b][1]]
        cut_label[b][2] = label[b, cut_idx[b][2]]

    cut_label = rearrange(cut_label, 'b i (p1 p2 p3) -> b i p1 p2 p3', p1=32, p2=32, p3=32)
    return cut_label

if __name__ == '__main__':
    image_w = torch.randn((2, 1, 96, 96, 96), dtype=torch.float32, device="cuda")
    image_s = torch.randn((2, 1, 96, 96, 96), dtype=torch.float32, device="cuda")
    scrib = torch.randint(0, 14, (2, 1, 96, 96, 96), device="cuda")
    uncertainty_w = torch.rand((2, 1, 96, 96, 96), dtype=torch.float32, device="cuda")
    uncertainty_s = torch.rand((2, 1, 96, 96, 96), dtype=torch.float32, device="cuda")

    volume_w_new, volume_s_new, scrib_w_batch, scrib_s_batch, w_cut_idx, s_cut_idx, w_cut_patch, s_cut_patch =\
        act_data_aug(image_w, image_s, scrib, uncertainty_w, uncertainty_s)

    scrib_cut = get_cut_label(scrib.squeeze(1).cuda(), w_cut_idx)

    w_cut_idx = rearrange(w_cut_idx, 'b i c -> (b i) c')
    w_cut_patch = rearrange(w_cut_patch, 'b i c w h l -> (b i) c w h l')
    scrib_cut = rearrange(scrib_cut, 'b i w h l -> (b i) w h l')
    print(w_cut_idx.shape)
    print(w_cut_patch.shape)
    print(scrib_cut.shape)
