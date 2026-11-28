import torch


def histogram_kl_divergence(a, b, bins=425):
    hist_a = torch.histc(a.view(-1), bins=bins, min=0, max=1) + 1e-10
    hist_b = torch.histc(b.view(-1), bins=bins, min=0, max=1) + 1e-10

    hist_a = hist_a / hist_a.sum()
    hist_b = hist_b / hist_b.sum()

    kl_div = torch.sum(hist_a * torch.log(hist_a / hist_b))
    return kl_div


def unc_class_distribution_loss(out_fea, pseudo_lab, uncertain, num_classes):
    batch = out_fea.shape[0]
    kl_div_inv = 0
    for b in range(batch):
        out_fea_b = out_fea[b]
        out_fea_b = (out_fea_b - out_fea_b.min()) / (out_fea_b.max() - out_fea_b.min())
        max_unc_i = 0
        max_unc = 0
        for i in range(num_classes):
            mask = (pseudo_lab[b] == i).int()
            if mask.sum() > 0:
                this_cls_unc = uncertain[b] * mask
                this_cls_unc_mean = this_cls_unc.mean()
                if this_cls_unc_mean > max_unc:
                    max_unc = this_cls_unc_mean
                    max_unc_i = i

        mask = (pseudo_lab[b] == max_unc_i).int()
        out_fea_pos = out_fea_b * mask
        out_fea_neg = out_fea_b * (1 - mask)
        hist_pos = torch.histc(out_fea_pos.view(-1), bins=3000, min=1e-6, max=1) + 1e-10
        hist_neg = torch.histc(out_fea_neg.view(-1), bins=3000, min=1e-6, max=1) + 1e-10
        hist_pos = hist_pos / hist_pos.sum()
        hist_neg = hist_neg / hist_neg.sum()
        kl_div = torch.sum(hist_pos * torch.log(hist_pos / hist_neg))
        kl_div_inv += (-kl_div)
    return kl_div_inv

if __name__ == '__main__':
    outputs = torch.randn((2, 16, 96, 96, 96), dtype=torch.float32, device="cuda")
    uncertain = torch.randn((2, 1, 96, 96, 96), dtype=torch.float32, device="cuda")
    pseudo_lab = torch.randint(0, 14, (2, 1, 96, 96, 96), device="cuda")
    loss = unc_class_distribution_loss(outputs, pseudo_lab, uncertain, 14)
    print(loss)
