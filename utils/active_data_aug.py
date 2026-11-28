import torch
import torch.nn.functional as F
from functorch.einops import rearrange

from utils.evidence import belief_alpha, belief_alpha_sig


def act_data_aug(volume_w_batch, volume_s_batch, scrib_batch, uncertainty_w, uncertainty_s):
    b, c, w, h, l = volume_s_batch.shape

    volume_w_new = torch.zeros((b, c, w, h, l), dtype=torch.float32, device="cuda")
    volume_s_new = torch.zeros((b, c, w, h, l), dtype=torch.float32, device="cuda")
    volume_w_new[:] = volume_w_batch[:]
    volume_s_new[:] = volume_s_batch[:]

    scrib_w_batch = torch.zeros((b, 1, w, h, l), dtype=torch.long, device="cuda")
    scrib_s_batch = torch.zeros((b, 1, w, h, l), dtype=torch.long, device="cuda")
    scrib_w_batch[:] = scrib_batch[:]
    scrib_s_batch[:] = scrib_batch[:]

    w_idx_batch = torch.zeros((b), dtype=torch.long, device="cuda")
    s_idx_batch = torch.zeros((b), dtype=torch.long, device="cuda")
    w_cut_idx_all = []
    s_cut_idx_all = []
    for b_i in range(b):
        max_u_w = 0
        w_cut_idx = []
        for k in range(3):
            for j in range(3):
                for i in range(3):
                    u_w = uncertainty_w[b_i, 0, i * 32: (i + 1) * 32, j * 32: (j + 1) * 32, k * 32: (k + 1) * 32]
                    u_w_sum = u_w.sum()
                    if u_w_sum > max_u_w:
                        max_u_w = u_w_sum
                        w_cut_idx = [i, j, k]
        i_w, j_w, k_w = w_cut_idx
        w_cut_idx_all.append(w_cut_idx)
        w_idx_batch[b_i] = i_w + j_w * 3 + k_w * 9
        volume_w_cut = volume_w_batch[b_i, 0, i_w * 32: (i_w + 1) * 32, j_w * 32: (j_w + 1) * 32, k_w * 32: (k_w + 1) * 32].clone()
        scrib_w_cut = scrib_batch[b_i, 0, i_w * 32: (i_w + 1) * 32, j_w * 32: (j_w + 1) * 32, k_w * 32: (k_w + 1) * 32].clone()

        min_u_s = 0
        s_cut_idx = []
        for k in range(3):
            for j in range(3):
                for i in range(3):
                    u_s = uncertainty_s[b_i, 0, i * 32: (i + 1) * 32, j * 32: (j + 1) * 32, k * 32: (k + 1) * 32]
                    u_s_sum = u_s.sum()
                    if (i == 0 and j == 0 and k == 0) or (u_s_sum < min_u_s):
                        min_u_s = u_s_sum
                        s_cut_idx = [i, j, k]
        i_s, j_s, k_s = s_cut_idx
        s_cut_idx_all.append(s_cut_idx)
        s_idx_batch[b_i] = i_s + j_s * 3 + k_s * 9
        volume_s_cut = volume_s_batch[b_i, 0, i_s * 32: (i_s + 1) * 32, j_s * 32: (j_s + 1) * 32, k_s * 32: (k_s + 1) * 32].clone()
        scrib_s_cut = scrib_batch[b_i, 0, i_s * 32: (i_s + 1) * 32, j_s * 32: (j_s + 1) * 32, k_s * 32: (k_s + 1) * 32].clone()

        volume_w_new[b_i, 0, i_w * 32: (i_w + 1) * 32, j_w * 32: (j_w + 1) * 32, k_w * 32: (k_w + 1) * 32] = volume_s_cut
        scrib_w_batch[b_i, 0, i_w * 32: (i_w + 1) * 32, j_w * 32: (j_w + 1) * 32, k_w * 32: (k_w + 1) * 32] = scrib_s_cut
        volume_s_new[b_i, 0, i_s * 32: (i_s + 1) * 32, j_s * 32: (j_s + 1) * 32, k_s * 32: (k_s + 1) * 32] = volume_w_cut
        scrib_s_batch[b_i, 0, i_s * 32: (i_s + 1) * 32, j_s * 32: (j_s + 1) * 32, k_s * 32: (k_s + 1) * 32] = scrib_w_cut

    return volume_w_new, volume_s_new, scrib_w_batch, scrib_s_batch, \
           w_cut_idx_all, s_cut_idx_all, w_idx_batch, s_idx_batch


def act_output_rec(outputs_w, outputs_s, w_cut_idx_all, s_cut_idx_all):
    b, c, w, h, l = outputs_w.shape
    for b_i in range(b):
        i_w, j_w, k_w = w_cut_idx_all[b_i]
        output_w_cut = outputs_w[b_i, :, i_w * 32: (i_w + 1) * 32, j_w * 32: (j_w + 1) * 32, k_w * 32: (k_w + 1) * 32]
        i_s, j_s, k_s = s_cut_idx_all[b_i]
        output_s_cut = outputs_s[b_i, :, i_s * 32: (i_s + 1) * 32, j_s * 32: (j_s + 1) * 32, k_s * 32: (k_s + 1) * 32]

        outputs_w[b_i, :, i_w * 32: (i_w + 1) * 32, j_w * 32: (j_w + 1) * 32, k_w * 32: (k_w + 1) * 32] = output_s_cut
        outputs_s[b_i, :, i_s * 32: (i_s + 1) * 32, j_s * 32: (j_s + 1) * 32, k_s * 32: (k_s + 1) * 32] = output_w_cut

    return outputs_w, outputs_s


def compare_low_cube(outputs_w, outputs_s, outputs_w_new, outputs_s_new, pseudo_outputs_s_new, s_cut_idx_all):
    (_, _, _, _, _, _,
     uncertainty_w,
     uncertainty_s,
     _, _) = belief_alpha(outputs_w, outputs_s)
    (_, _, _, _, _, _,
     uncertainty_w_new,
     uncertainty_s_new,
     _, _) = belief_alpha(outputs_w, outputs_s)
    (_, _, _, uncertainty_pseudo_s_new, _,) = belief_alpha_sig(pseudo_outputs_s_new)
    b, c, w, h, l = outputs_w.shape

    outputs_low_batch = torch.zeros((b, c, 32, 32, 32), dtype=torch.float32)
    outputs_guide_batch = torch.zeros((b, c, 32, 32, 32), dtype=torch.float32)

    for b_i in range(b):
        i_s, j_s, k_s = s_cut_idx_all[b_i]
        outputs_s_new_cut = outputs_s_new[b_i, :, i_s * 32: (i_s + 1) * 32, j_s * 32: (j_s + 1) * 32, k_s * 32: (k_s + 1) * 32]
        outputs_low_batch[b_i] = outputs_s_new_cut

        pseudo_outputs_s_new_cut = pseudo_outputs_s_new[b_i, :, i_s * 32: (i_s + 1) * 32, j_s * 32: (j_s + 1) * 32, k_s * 32: (k_s + 1) * 32]
        uncertainty_pseudo_s_new_cut = uncertainty_pseudo_s_new[b_i, :, i_s * 32: (i_s + 1) * 32, j_s * 32: (j_s + 1) * 32, k_s * 32: (k_s + 1) * 32]
        u_pseudo_s_new_sum = uncertainty_pseudo_s_new_cut.sum()

        best_cut = pseudo_outputs_s_new_cut
        best_u_sum = u_pseudo_s_new_sum

        outputs_w_new_cut = outputs_w_new[b_i, :, i_s * 32: (i_s + 1) * 32, j_s * 32: (j_s + 1) * 32, k_s * 32: (k_s + 1) * 32]
        uncertainty_w_new_cut = uncertainty_w_new[b_i, :, i_s * 32: (i_s + 1) * 32, j_s * 32: (j_s + 1) * 32, k_s * 32: (k_s + 1) * 32]
        u_w_new_sum = uncertainty_w_new_cut.sum()

        if u_w_new_sum < best_u_sum:
            best_u_sum = u_w_new_sum
            best_cut = outputs_w_new_cut

        outputs_w_cut = outputs_w[b_i, :, i_s * 32: (i_s + 1) * 32, j_s * 32: (j_s + 1) * 32, k_s * 32: (k_s + 1) * 32]
        uncertainty_w_cut = uncertainty_w[b_i, :, i_s * 32: (i_s + 1) * 32, j_s * 32: (j_s + 1) * 32, k_s * 32: (k_s + 1) * 32]
        u_w_sum = uncertainty_w_cut.sum()

        if u_w_sum < best_u_sum:
            best_u_sum = u_w_sum
            best_cut = outputs_w_cut

        outputs_s_cut = outputs_s[b_i, :, i_s * 32: (i_s + 1) * 32, j_s * 32: (j_s + 1) * 32, k_s * 32: (k_s + 1) * 32]
        uncertainty_s_cut = uncertainty_s[b_i, :, i_s * 32: (i_s + 1) * 32, j_s * 32: (j_s + 1) * 32, k_s * 32: (k_s + 1) * 32]
        u_s_sum = uncertainty_s_cut.sum()

        if u_s_sum < best_u_sum:
            best_cut = outputs_s_cut
        outputs_guide_batch[b_i] = best_cut
    loss = F.mse_loss(outputs_low_batch, outputs_guide_batch)
    return loss


def act_data_aug_2(volume_w_batch, volume_s_batch, scrib_batch, uncertainty_w, uncertainty_s):
    batch_num = volume_s_batch.shape[0]

    volume_w_batch = rearrange(volume_w_batch, 'b c (h p1) (w p2) (l p3)->b c (h w l) (p1 p2 p3)', p1=32, p2=32, p3=32)
    volume_s_batch = rearrange(volume_s_batch, 'b c (h p1) (w p2) (l p3)->b c (h w l) (p1 p2 p3)', p1=32, p2=32, p3=32)
    volume_w_new = volume_w_batch[:]
    volume_s_new = volume_s_batch[:]

    scrib_batch = rearrange(scrib_batch, 'b c (h p1) (w p2) (l p3)->b c (h w l) (p1 p2 p3)', p1=32, p2=32, p3=32)
    scrib_w_batch = scrib_batch[:]
    scrib_s_batch = scrib_batch[:]

    uncertainty_w = rearrange(uncertainty_w[:], 'b c (h p1) (w p2) (l p3)->b c (h w l) (p1 p2 p3)', p1=32, p2=32, p3=32)
    uncertainty_s = rearrange(uncertainty_s[:], 'b c (h p1) (w p2) (l p3)->b c (h w l) (p1 p2 p3)', p1=32, p2=32, p3=32)

    uncertainty_w_mean = torch.mean(uncertainty_w.detach(), dim=3)
    uncertainty_s_mean = torch.mean(uncertainty_s.detach(), dim=3)

    uncertainty_w_inv_mean = uncertainty_w_mean.max() - uncertainty_w_mean
    uncertainty_s_inv_mean = uncertainty_s_mean.max() - uncertainty_s_mean

    uncertainty_w_top_idx = uncertainty_w_mean.argmax(dim=2)
    uncertainty_s_top_idx = uncertainty_s_mean.argmax(dim=2)

    _, uncertainty_w_low3_indices = uncertainty_w_inv_mean.topk(3, dim=2)
    _, uncertainty_s_low3_indices = uncertainty_s_inv_mean.topk(3, dim=2)

    w_cut_out_idx = torch.zeros((batch_num, 1), dtype=torch.long, device="cuda")
    s_cut_out_idx = torch.zeros((batch_num, 1), dtype=torch.long, device="cuda")

    w_cut_patch = torch.zeros((batch_num, 1, 32, 32, 32), dtype=torch.float32, device="cuda")
    s_cut_patch = torch.zeros((batch_num, 1, 32, 32, 32), dtype=torch.float32, device="cuda")

    for b in range(batch_num):
        w_cut_idx = []
        s_cut_idx = []
        w_idx = uncertainty_w_top_idx[b][0]
        w_cut_patch[b, ...] = rearrange(volume_w_batch[b, :, w_idx], 'c (p1 p2 p3) -> c p1 p2 p3',
                                            p1=32, p2=32, p3=32)
        w_cut_idx.append(w_idx)
        w_cut_out_idx[b][0] = w_idx
        v_max = 0
        v_max_s_idx = -1
        for j in range(3):
            s_idx = uncertainty_s_low3_indices[b][0][j]
            v = (volume_w_new[b][0][w_idx] - volume_s_new[b][0][s_idx].mean()).pow(2).mean()
            if v > v_max:
                v_max = v
                v_max_s_idx = s_idx
        s_cut_idx.append(v_max_s_idx)

        s_idx = uncertainty_s_top_idx[b][0]
        s_cut_patch[b, ...] = rearrange(volume_s_batch[b, :, w_idx], 'c (p1 p2 p3) -> c p1 p2 p3',
                                                p1=32, p2=32, p3=32)
        s_cut_idx.append(s_idx)
        s_cut_out_idx[b][0] = s_idx
        v_max = 0
        v_max_w_idx = -1
        for j in range(3):
            w_idx = uncertainty_w_low3_indices[b][0][j]
            v = (volume_w_new[b][0][w_idx] - volume_s_new[b][0][s_idx].mean()).pow(2).mean()
            if v > v_max:
                v_max = v
                v_max_w_idx = w_idx
        w_cut_idx.append(v_max_w_idx)

        for i in range(2):
            w_idx = w_cut_idx[i]
            s_idx = s_cut_idx[i]
            volume_w_new[b][0][w_idx] = volume_s_batch[b][0][s_idx]
            volume_s_new[b][0][s_idx] = volume_w_batch[b][0][w_idx]

            scrib_w_batch[b][0][w_idx] = scrib_batch[b][0][s_idx]
            scrib_s_batch[b][0][s_idx] = scrib_batch[b][0][w_idx]

    volume_w_new = rearrange(volume_w_new, 'b c (h w l) (p1 p2 p3) -> b c (h p1) (w p2) (l p3)',
                             h=3, w=3, l=3, p1=32, p2=32, p3=32)
    volume_s_new = rearrange(volume_s_new, 'b c (h w l) (p1 p2 p3) -> b c (h p1) (w p2) (l p3)',
                             h=3, w=3, l=3, p1=32, p2=32, p3=32)

    scrib_w_batch = rearrange(scrib_w_batch, 'b c (h w l) (p1 p2 p3) -> b c (h p1) (w p2) (l p3)',
                              h=3, w=3, l=3, p1=32, p2=32, p3=32)
    scrib_s_batch = rearrange(scrib_s_batch, 'b c (h w l) (p1 p2 p3) -> b c (h p1) (w p2) (l p3)',
                              h=3, w=3, l=3, p1=32, p2=32, p3=32)
    return volume_w_new, volume_s_new, scrib_w_batch, scrib_s_batch, w_cut_out_idx, s_cut_out_idx, \
           w_cut_patch, s_cut_patch


def get_cut_label(label, cut_idx):
    batch_num = label.shape[0]
    label = rearrange(label, 'b (h p1) (w p2) (l p3)->b (h w l) (p1 p2 p3)', p1=32, p2=32, p3=32)
    cut_label = torch.zeros((batch_num, 32768), dtype=torch.float32, device="cuda")

    for b in range(batch_num):
        cut_label[b] = label[b, cut_idx[b]]

    cut_label = rearrange(cut_label, 'b (p1 p2 p3) -> b p1 p2 p3', p1=32, p2=32, p3=32)
    return cut_label

if __name__ == '__main__':
    image_w = torch.randn((2, 1, 96, 96, 96), dtype=torch.float32)
    image_s = torch.randn((2, 1, 96, 96, 96), dtype=torch.float32)
    scrib = torch.randint(0, 14, (2, 1, 96, 96, 96))
    uncertainty_w = torch.rand((2, 1, 96, 96, 96), dtype=torch.float32)
    uncertainty_s = torch.rand((2, 1, 96, 96, 96), dtype=torch.float32)
