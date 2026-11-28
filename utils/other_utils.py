import torch
import numpy as np
from torch import nn


def kaiming_normal_init_weight(model):
    for m in model.modules():
        if isinstance(m, nn.Conv3d):
            torch.nn.init.kaiming_normal_(m.weight)
        elif isinstance(m, nn.BatchNorm3d):
            m.weight.data.fill_(1)
            m.bias.data.zero_()
    return model


def xavier_normal_init_weight(model):
    for m in model.modules():
        if isinstance(m, nn.Conv3d):
            torch.nn.init.xavier_normal_(m.weight)
        elif isinstance(m, nn.BatchNorm3d):
            m.weight.data.fill_(1)
            m.bias.data.zero_()
    return model


def write_image_log(writer, iter_num, volume_w_batch, volume_s_batch, outputs_w, outputs_s, scrib_batch, uncertainty_w,
                    uncertainty_s, volume_w_new, volume_s_new, outputs_w_new, outputs_s_new, scrib_w_new, scrib_s_new):
    b, c, h, w, l = volume_w_batch.shape
    ll = l // 2
    image_w = volume_w_batch[0, :, :, :, ll]
    image_w = (image_w - image_w.min()) / (image_w.max() - image_w.min())
    image_w = image_w.cpu().detach().numpy()
    writer.add_image('train_1/Image_w', image_w, iter_num)

    image_s = volume_s_batch[0, :, :, :, ll]
    image_s = (image_s - image_s.min()) / (image_s.max() - image_s.min())
    image_s = image_s.cpu().detach().numpy()
    writer.add_image('train_1/Image_s', image_s, iter_num)

    outputs_w = torch.argmax(torch.softmax(outputs_w, dim=1), dim=1, keepdim=True)
    output_w = outputs_w[0, :, :, :, ll].cpu().detach().numpy().astype(np.uint8) * 18
    writer.add_image('train_1/Prediction_w', output_w, iter_num)

    outputs_s = torch.argmax(torch.softmax(outputs_s, dim=1), dim=1, keepdim=True)
    output_s = outputs_s[0, :, :, :, ll].cpu().detach().numpy().astype(np.uint8) * 18
    writer.add_image('train_1/Prediction_s', output_s, iter_num)

    scrib = scrib_batch[0, :, :, :, ll].cpu().detach().numpy().astype(np.uint8) * 18
    writer.add_image('train_1/Scrib', scrib, iter_num)

    unc_w = uncertainty_w[0, :, :, :, ll]
    unc_w = (unc_w - unc_w.min()) / (unc_w.max() - unc_w.min())
    unc_w = unc_w.cpu().detach().numpy()
    writer.add_image('train_1/Uncertainty_w', unc_w, iter_num)

    unc_s = uncertainty_s[0, :, :, :, ll]
    unc_s = (unc_s - unc_s.min()) / (unc_s.max() - unc_s.min())
    unc_s = unc_s.cpu().detach().numpy()
    writer.add_image('train_1/Uncertainty_s', unc_s, iter_num)

    image_w_new = volume_w_new[0, :, :, :, ll]
    image_w_new = (image_w_new - image_w_new.min()) / (image_w_new.max() - image_w_new.min())
    image_w_new = image_w_new.cpu().detach().numpy()
    writer.add_image('train_2/Image_w', image_w_new, iter_num)

    outputs_w_new = torch.argmax(torch.softmax(outputs_w_new, dim=1), dim=1, keepdim=True)
    output_w_new = outputs_w_new[0, :, :, :, ll].cpu().detach().numpy().astype(np.uint8) * 18
    writer.add_image('train_2/Prediction_w', output_w_new, iter_num)

    scrib_w = scrib_w_new[0, :, :, :, ll].cpu().detach().numpy().astype(np.uint8) * 18
    writer.add_image('train_2/Scrib_w', scrib_w, iter_num)

    image_s_new = volume_s_new[0, :, :, :, ll]
    image_s_new = (image_s_new - image_s_new.min()) / (image_s_new.max() - image_s_new.min())
    image_s_new = image_s_new.cpu().detach().numpy()
    writer.add_image('train_2/Image_s', image_s_new, iter_num)

    outputs_s_new = torch.argmax(torch.softmax(outputs_s_new, dim=1), dim=1, keepdim=True)
    output_s_new = outputs_s_new[0, :, :, :, ll].cpu().detach().numpy().astype(np.uint8) * 18
    writer.add_image('train_2/Prediction_s', output_s_new, iter_num)

    scrib_s = scrib_s_new[0, :, :, :, ll].cpu().detach().numpy().astype(np.uint8) * 18
    writer.add_image('train_2/Scrib_s', scrib_s, iter_num)

    return writer


def write_image_log2(writer, iter_num, volume_w_batch, volume_s_batch, outputs_w, outputs_s,
                     scrib_batch, uncertainty_w, uncertainty_s,
                     volume_w_new, volume_s_new, outputs_w_new, outputs_s_new, scrib_w_new, scrib_s_new,
                     w_cut_batch, s_cut_batch, outputs_w_cut, outputs_s_cut, cut_scrib_w, cut_scrib_s, plus_num=18):
    b, c, h, w, l = volume_w_batch.shape
    ll = l // 2
    image_w = volume_w_batch[0, :, :, :, ll]
    image_w = (image_w - image_w.min()) / (image_w.max() - image_w.min())
    image_w = image_w.cpu().detach().numpy()
    writer.add_image('train_1/Image_w', image_w, iter_num)

    image_s = volume_s_batch[0, :, :, :, ll]
    image_s = (image_s - image_s.min()) / (image_s.max() - image_s.min())
    image_s = image_s.cpu().detach().numpy()
    writer.add_image('train_1/Image_s', image_s, iter_num)

    outputs_w = torch.argmax(torch.softmax(outputs_w, dim=1), dim=1, keepdim=True)
    output_w = outputs_w[0, :, :, :, ll].cpu().detach().numpy().astype(np.uint8) * plus_num
    writer.add_image('train_1/Prediction_w', output_w, iter_num)

    outputs_s = torch.argmax(torch.softmax(outputs_s, dim=1), dim=1, keepdim=True)
    output_s = outputs_s[0, :, :, :, ll].cpu().detach().numpy().astype(np.uint8) * plus_num
    writer.add_image('train_1/Prediction_s', output_s, iter_num)

    scrib = scrib_batch[0, :, :, :, ll].cpu().detach().numpy().astype(np.uint8) * plus_num
    writer.add_image('train_1/Scrib', scrib, iter_num)

    unc_w = uncertainty_w[0, :, :, :, ll]
    unc_w = (unc_w - unc_w.min()) / (unc_w.max() - unc_w.min())
    unc_w = unc_w.cpu().detach().numpy()
    writer.add_image('train_1/Uncertainty_w', unc_w, iter_num)

    unc_s = uncertainty_s[0, :, :, :, ll]
    unc_s = (unc_s - unc_s.min()) / (unc_s.max() - unc_s.min())
    unc_s = unc_s.cpu().detach().numpy()
    writer.add_image('train_1/Uncertainty_s', unc_s, iter_num)

    image_w_new = volume_w_new[0, :, :, :, ll]
    image_w_new = (image_w_new - image_w_new.min()) / (image_w_new.max() - image_w_new.min())
    image_w_new = image_w_new.cpu().detach().numpy()
    writer.add_image('train_2/Image_w', image_w_new, iter_num)

    outputs_w_new = torch.argmax(torch.softmax(outputs_w_new, dim=1), dim=1, keepdim=True)
    output_w_new = outputs_w_new[0, :, :, :, ll].cpu().detach().numpy().astype(np.uint8) * plus_num
    writer.add_image('train_2/Prediction_w', output_w_new, iter_num)

    scrib_w = scrib_w_new[0, :, :, :, ll].cpu().detach().numpy().astype(np.uint8) * plus_num
    writer.add_image('train_2/Scrib_w', scrib_w, iter_num)

    image_s_new = volume_s_new[0, :, :, :, ll]
    image_s_new = (image_s_new - image_s_new.min()) / (image_s_new.max() - image_s_new.min())
    image_s_new = image_s_new.cpu().detach().numpy()
    writer.add_image('train_2/Image_s', image_s_new, iter_num)

    outputs_s_new = torch.argmax(torch.softmax(outputs_s_new, dim=1), dim=1, keepdim=True)
    output_s_new = outputs_s_new[0, :, :, :, ll].cpu().detach().numpy().astype(np.uint8) * plus_num
    writer.add_image('train_2/Prediction_s', output_s_new, iter_num)

    scrib_s = scrib_s_new[0, :, :, :, ll].cpu().detach().numpy().astype(np.uint8) * plus_num
    writer.add_image('train_2/Scrib_s', scrib_s, iter_num)

    b, c, h, w, l = w_cut_batch.shape
    ll = l // 2
    image_cut_w_new = w_cut_batch[0, :, :, :, ll]
    image_cut_w_new = (image_cut_w_new - image_cut_w_new.min()) / (image_cut_w_new.max() - image_cut_w_new.min())
    image_cut_w_new = image_cut_w_new.cpu().detach().numpy()
    writer.add_image('train_3/Image_w', image_cut_w_new, iter_num)

    outputs_cut_w_new = torch.argmax(torch.softmax(outputs_w_cut, dim=1), dim=1, keepdim=True)
    output_cut_w_new = outputs_cut_w_new[0, :, :, :, ll].cpu().detach().numpy().astype(np.uint8) * plus_num
    writer.add_image('train_3/Prediction_w', output_cut_w_new, iter_num)

    scrib_cut_w = cut_scrib_w[0, :, :, ll].unsqueeze(0).cpu().detach().numpy().astype(np.uint8) * plus_num
    writer.add_image('train_3/Scrib_w', scrib_cut_w, iter_num)

    image_cut_w_new = s_cut_batch[0, :, :, :, ll]
    image_cut_w_new = (image_cut_w_new - image_cut_w_new.min()) / (image_cut_w_new.max() - image_cut_w_new.min())
    image_cut_w_new = image_cut_w_new.cpu().detach().numpy()
    writer.add_image('train_3/Image_s', image_cut_w_new, iter_num)

    outputs_cut_w_new = torch.argmax(torch.softmax(outputs_s_cut, dim=1), dim=1, keepdim=True)
    output_cut_w_new = outputs_cut_w_new[0, :, :, :, ll].cpu().detach().numpy().astype(np.uint8) * plus_num
    writer.add_image('train_3/Prediction_s', output_cut_w_new, iter_num)

    scrib_cut_s = cut_scrib_s[0, :, :, ll].unsqueeze(0).cpu().detach().numpy().astype(np.uint8) * plus_num
    writer.add_image('train_3/Scrib_s', scrib_cut_s, iter_num)

    return writer


def write_image_log3(writer, iter_num, volume_w_batch, volume_s_batch, outputs_w, outputs_s,
                     scrib_batch, uncertainty_w, uncertainty_s, pseudo_label,
                     volume_w_new, volume_s_new, outputs_w_new, outputs_s_new, scrib_w_new,
                     scrib_s_new, pseudo_label_w_new, pseudo_label_s_new,
                     w_cut_batch, s_cut_batch, outputs_w_cut, outputs_s_cut, cut_scrib_w, cut_scrib_s):
    b, c, h, w, l = volume_w_batch.shape
    ll = l // 2
    image_w = volume_w_batch[0, :, :, :, ll]
    image_w = (image_w - image_w.min()) / (image_w.max() - image_w.min())
    image_w = image_w.cpu().detach().numpy()
    writer.add_image('train_1/Image_w', image_w, iter_num)

    image_s = volume_s_batch[0, :, :, :, ll]
    image_s = (image_s - image_s.min()) / (image_s.max() - image_s.min())
    image_s = image_s.cpu().detach().numpy()
    writer.add_image('train_1/Image_s', image_s, iter_num)

    outputs_w = torch.argmax(torch.softmax(outputs_w, dim=1), dim=1, keepdim=True)
    output_w = outputs_w[0, :, :, :, ll].cpu().detach().numpy().astype(np.uint8) * 18
    writer.add_image('train_1/Prediction_w', output_w, iter_num)

    outputs_s = torch.argmax(torch.softmax(outputs_s, dim=1), dim=1, keepdim=True)
    output_s = outputs_s[0, :, :, :, ll].cpu().detach().numpy().astype(np.uint8) * 18
    writer.add_image('train_1/Prediction_s', output_s, iter_num)

    scrib = scrib_batch[0, :, :, :, ll].cpu().detach().numpy().astype(np.uint8) * 18
    writer.add_image('train_1/Scrib', scrib, iter_num)

    pl = pseudo_label[0, :, :, ll].cpu().detach().unsqueeze(0).numpy().astype(np.uint8) * 18
    writer.add_image('train_1/Pseudo_label', pl, iter_num)

    unc_w = uncertainty_w[0, :, :, :, ll]
    unc_w = (unc_w - unc_w.min()) / (unc_w.max() - unc_w.min())
    unc_w = unc_w.cpu().detach().numpy()
    writer.add_image('train_1/Uncertainty_w', unc_w, iter_num)

    unc_s = uncertainty_s[0, :, :, :, ll]
    unc_s = (unc_s - unc_s.min()) / (unc_s.max() - unc_s.min())
    unc_s = unc_s.cpu().detach().numpy()
    writer.add_image('train_1/Uncertainty_s', unc_s, iter_num)

    image_w_new = volume_w_new[0, :, :, :, ll]
    image_w_new = (image_w_new - image_w_new.min()) / (image_w_new.max() - image_w_new.min())
    image_w_new = image_w_new.cpu().detach().numpy()
    writer.add_image('train_2/Image_w', image_w_new, iter_num)

    outputs_w_new = torch.argmax(torch.softmax(outputs_w_new, dim=1), dim=1, keepdim=True)
    output_w_new = outputs_w_new[0, :, :, :, ll].cpu().detach().numpy().astype(np.uint8) * 18
    writer.add_image('train_2/Prediction_w', output_w_new, iter_num)

    scrib_w = scrib_w_new[0, :, :, :, ll].cpu().detach().numpy().astype(np.uint8) * 18
    writer.add_image('train_2/Scrib_w', scrib_w, iter_num)

    image_s_new = volume_s_new[0, :, :, :, ll]
    image_s_new = (image_s_new - image_s_new.min()) / (image_s_new.max() - image_s_new.min())
    image_s_new = image_s_new.cpu().detach().numpy()
    writer.add_image('train_2/Image_s', image_s_new, iter_num)

    outputs_s_new = torch.argmax(torch.softmax(outputs_s_new, dim=1), dim=1, keepdim=True)
    output_s_new = outputs_s_new[0, :, :, :, ll].cpu().detach().numpy().astype(np.uint8) * 18
    writer.add_image('train_2/Prediction_s', output_s_new, iter_num)

    scrib_s = scrib_s_new[0, :, :, :, ll].cpu().detach().numpy().astype(np.uint8) * 18
    writer.add_image('train_2/Scrib_s', scrib_s, iter_num)

    pl = pseudo_label_w_new[0, :, :, ll].cpu().detach().unsqueeze(0).numpy().astype(np.uint8) * 18
    writer.add_image('train_2/Pseudo_label_w', pl, iter_num)

    pl = pseudo_label_s_new[0, :, :, ll].cpu().detach().unsqueeze(0).numpy().astype(np.uint8) * 18
    writer.add_image('train_2/Pseudo_label_s', pl, iter_num)

    b, c, h, w, l = w_cut_batch.shape
    ll = l // 2
    image_cut_w_new = w_cut_batch[0, :, :, :, ll]
    image_cut_w_new = (image_cut_w_new - image_cut_w_new.min()) / (image_cut_w_new.max() - image_cut_w_new.min())
    image_cut_w_new = image_cut_w_new.cpu().detach().numpy()
    writer.add_image('train_3/Image_w', image_cut_w_new, iter_num)

    outputs_cut_w_new = torch.argmax(torch.softmax(outputs_w_cut, dim=1), dim=1, keepdim=True)
    output_cut_w_new = outputs_cut_w_new[0, :, :, :, ll].cpu().detach().numpy().astype(np.uint8) * 18
    writer.add_image('train_3/Prediction_w', output_cut_w_new, iter_num)

    scrib_cut_w = cut_scrib_w[0, :, :, ll].unsqueeze(0).cpu().detach().numpy().astype(np.uint8) * 18
    writer.add_image('train_3/Scrib_w', scrib_cut_w, iter_num)

    image_cut_w_new = s_cut_batch[0, :, :, :, ll]
    image_cut_w_new = (image_cut_w_new - image_cut_w_new.min()) / (image_cut_w_new.max() - image_cut_w_new.min())
    image_cut_w_new = image_cut_w_new.cpu().detach().numpy()
    writer.add_image('train_3/Image_s', image_cut_w_new, iter_num)

    outputs_cut_w_new = torch.argmax(torch.softmax(outputs_s_cut, dim=1), dim=1, keepdim=True)
    output_cut_w_new = outputs_cut_w_new[0, :, :, :, ll].cpu().detach().numpy().astype(np.uint8) * 18
    writer.add_image('train_3/Prediction_s', output_cut_w_new, iter_num)

    scrib_cut_s = cut_scrib_s[0, :, :, ll].unsqueeze(0).cpu().detach().numpy().astype(np.uint8) * 18
    writer.add_image('train_3/Scrib_s', scrib_cut_s, iter_num)

    return writer


def get_pseudo_label(pseudo_outputs_w, pseudo_outputs_s, uncertainty_w, uncertainty_s, scribbles, num_classes, thr=5):
    pse_labels_i = {}
    for i in range(num_classes):
        pseudo_outputs = (pseudo_outputs_w == i) & (pseudo_outputs_s == i)
        unc = (uncertainty_w.squeeze(1) < thr) & (uncertainty_s.squeeze(1) < thr)
        pseudo_outputs = (pseudo_outputs & unc & (scribbles.squeeze(1) == num_classes)).int()
        ignore_area = (1 - pseudo_outputs) * num_classes
        pse_labels_i[str(i)] = pseudo_outputs * i + ignore_area

    pse_labels = torch.ones_like(pse_labels_i["0"]).long() * num_classes

    for i in range(num_classes):
        pse_labels[pse_labels_i[str(i)] == i] = i
    return pse_labels
