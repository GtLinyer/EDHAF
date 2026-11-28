import argparse
import logging
import os
import random
import shutil
import sys

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.nn.functional as F
import torch.optim as optim
from functorch.einops import rearrange
from monai.data import ThreadDataLoader, set_track_meta
from tensorboardX import SummaryWriter
from torch.nn import CrossEntropyLoss
from tqdm import tqdm

from dataset_loader_WORD import get_dataset_WORD
from utils import test_util, ramps
from utils.active_data_aug2 import act_data_aug
from utils.distribution_utils import unc_class_distribution_loss
from utils.eaup import eaup_strong_view
from utils.edhaf_objective import EDHAFConfig, compute_edhaf_terms
from utils.evidence import evidence_process, compute_edl_loss
from utils.hard_sample_aug import act_data_aug_ssim
from utils.other_utils import kaiming_normal_init_weight, xavier_normal_init_weight, write_image_log2
from vnet import VNet, LocCls

parser = argparse.ArgumentParser()
parser.add_argument('--dataset_name', type=str, default='WORD', help='dataset name')
parser.add_argument('--exp', type=str, default='ours', help='experiment name')
parser.add_argument('--num_classes', type=int, default=17, help='number of output classes')
parser.add_argument('--max_iterations', type=int, default=400000, help='total number of training iterations')
parser.add_argument('--batch_size', type=int, default=2, help='batch size per gpu')
parser.add_argument('--deterministic', type=int, default=1, help='use deterministic training')
parser.add_argument('--base_lr', type=float, default=0.008, help='initial learning rate')
parser.add_argument('--patch_size', type=tuple, default=(96, 96, 96), help='input patch size')
parser.add_argument('--consistency', type=float, default=0.1, help='weight of the consistency term')
parser.add_argument('--consistency_rampup', type=float, default=200.0, help='ramp-up length of the consistency weight')
parser.add_argument('--seed', type=int, default=1337, help='random seed')
parser.add_argument('--cuda', type=str, default="1", help='gpu id')
parser.add_argument('--use_edhaf', type=int, default=1, help='enable the additional loss terms')
parser.add_argument('--w_dis', type=float, default=0.05, help='weight of the branch discrepancy loss')
parser.add_argument('--w_align', type=float, default=0.05, help='weight of the dirichlet alignment loss')
parser.add_argument('--w_ps', type=float, default=0.05, help='weight of the uncertainty weighted pseudo loss')
parser.add_argument('--w_edge', type=float, default=0.02, help='weight of the hard feature alignment loss')
parser.add_argument('--w_reg', type=float, default=1.0, help='extra scale on the adaptive evidence regularizer')
parser.add_argument('--beta', type=float, default=1.5, help='exponent on the uncertainty weight')
parser.add_argument('--eta', type=float, default=0.05, help='balance factor inside the discrepancy loss')
parser.add_argument('--tau', type=float, default=0.3, help='threshold that gates the conflict term')
parser.add_argument('--gamma', type=float, default=3.0, help='decay rate of the adaptive regularizer weight')
parser.add_argument('--lam_reg', type=float, default=0.01, help='base weight of the adaptive regularizer')
parser.add_argument('--unc_thr', type=float, default=0.9, help='uncertainty threshold for hard voxels')
parser.add_argument('--delta', type=float, default=3.0, help='margin of the push term')
parser.add_argument('--zeta', type=float, default=0.1, help='weight of the push term')
parser.add_argument('--use_ssim_pair', type=int, default=0, help='pair cubes by ssim instead of histogram kl')
parser.add_argument('--use_eaup', type=int, default=0, help='use eaup instead of random noise for the strong view')
parser.add_argument('--eaup_eps', type=float, default=0.1, help='maximum eaup perturbation size')
parser.add_argument('--eaup_steps', type=int, default=1, help='number of eaup sign steps')
args = parser.parse_args()
os.environ['CUDA_VISIBLE_DEVICES'] = args.cuda


def train(args, snapshot_path):
    base_lr = args.base_lr
    num_classes = args.num_classes
    max_iterations = args.max_iterations

    model_w = VNet(n_classes=num_classes).cuda()
    model_s = VNet(n_classes=num_classes).cuda()
    loc_model = LocCls(256).cuda()

    model_w.load_state_dict(torch.load("/home/sh/hxx/3D_scrib/ours/"
                                       "ours_model_final/WORD_0/ours_best_model_w.pth"))
    model_s.load_state_dict(torch.load("/home/sh/hxx/3D_scrib/ours/"
                                       "ours_model_final/WORD_0/ours_best_model_s.pth"))

    train_ds, val_ds = get_dataset_WORD()

    def worker_init_fn(worker_id):
        random.seed(args.seed + worker_id)

    train_loader = ThreadDataLoader(train_ds, num_workers=0, batch_size=args.batch_size,
                                    shuffle=True, worker_init_fn=worker_init_fn)
    val_loader = ThreadDataLoader(val_ds, num_workers=0, batch_size=1)
    set_track_meta(False)

    model_w.train()
    model_s.train()
    loc_model.train()

    optimizer_w = optim.SGD(model_w.parameters(), lr=base_lr, momentum=0.9, weight_decay=0.0001)
    optimizer_s = optim.SGD(model_s.parameters(), lr=base_lr, momentum=0.9, weight_decay=0.0001)
    optimizer_loc = optim.SGD(loc_model.parameters(), lr=base_lr, momentum=0.9, weight_decay=0.0001)

    p_ce_loss_fn = CrossEntropyLoss(ignore_index=num_classes)
    ce_loss_fn = CrossEntropyLoss()

    edhaf_cfg = EDHAFConfig(
        beta=args.beta, eta=args.eta, tau=args.tau, gamma=args.gamma, lam_reg=args.lam_reg,
        unc_thr=args.unc_thr, delta=args.delta, zeta=args.zeta,
        w_dis=args.w_dis, w_align=args.w_align, w_ps=args.w_ps,
        w_edge=args.w_edge, w_reg=args.w_reg,
    )
    aug_fn = act_data_aug_ssim if args.use_ssim_pair > 0 else act_data_aug

    writer = SummaryWriter(snapshot_path + '/log')
    logging.info("{} iterations per epoch".format(len(train_loader)))

    iter_num = 9500
    best_dice_avg_w = 0
    best_dice_avg_s = 0
    max_epoch = max_iterations // len(train_loader) + 1
    iterator = tqdm(range(max_epoch), ncols=70)
    for epoch_num in iterator:
        for i_batch, sampled_batch in enumerate(train_loader):
            volume_w_batch, volume_s_batch, scrib_batch = sampled_batch['image'], sampled_batch['image_strong'],\
                                                          sampled_batch['scrib']
            scrib_batch_ce = scrib_batch.squeeze(1).long()

            if args.use_eaup > 0:
                volume_s_batch = eaup_strong_view(model_w, volume_w_batch,
                                                  eps=args.eaup_eps, steps=args.eaup_steps)
            else:
                mix_noise = random.uniform(-0.2, 0)
                max_noise = random.uniform(0, 0.2)
                volume_s_batch = volume_s_batch + torch.clamp(torch.randn_like(volume_s_batch) * 0.1,
                                                             mix_noise, max_noise)

            outputs_w, _, out_fea_w = model_w(volume_w_batch, out_all=True)
            outputs_s, _, out_fea_s = model_s(volume_s_batch, out_all=True)

            loss_sup = p_ce_loss_fn(outputs_w, scrib_batch_ce) + p_ce_loss_fn(outputs_s, scrib_batch_ce)

            uncertainty_w, uncertainty_s, loss_edl = \
                evidence_process(outputs_w, outputs_s, epoch_num, scrib_batch, num_classes)

            outputs_soft_w = torch.softmax(outputs_w, dim=1)
            outputs_soft_s = torch.softmax(outputs_s, dim=1)

            pseudo_outputs_w = torch.argmax(outputs_soft_w.detach(), dim=1, keepdim=False)
            pseudo_outputs_s = torch.argmax(outputs_soft_s.detach(), dim=1, keepdim=False)

            pseudo_supervision = ce_loss_fn(outputs_w, pseudo_outputs_s) + ce_loss_fn(outputs_s, pseudo_outputs_w)

            loss_distribution_w = 0
            loss_distribution_s = 0
            if pseudo_outputs_w.sum() > 0:
                loss_distribution_w = \
                    unc_class_distribution_loss(out_fea_w, pseudo_outputs_w, uncertainty_w, num_classes)
            if pseudo_outputs_s.sum() > 0:
                loss_distribution_s = \
                    unc_class_distribution_loss(out_fea_s, pseudo_outputs_s, uncertainty_s, num_classes)
            loss_distribution = (loss_distribution_w + loss_distribution_s) / 2

            if args.use_edhaf > 0:
                edhaf_terms = compute_edhaf_terms(outputs_w, outputs_s, scrib_batch,
                                                  out_fea_w, out_fea_s, num_classes,
                                                  iter_num, max_iterations, edhaf_cfg)
                loss_edhaf = edhaf_terms['total']
            else:
                edhaf_terms = None
                loss_edhaf = torch.zeros((), device=outputs_w.device)

            loss_1 = loss_sup / 2 + loss_edl + (pseudo_supervision + loss_distribution) + loss_edhaf

            with torch.no_grad():
                volume_w_new, volume_s_new, scrib_w_new, scrib_s_new, w_cut_idx, s_cut_idx, w_cut_batch, s_cut_batch,  \
                w_cut_scrib, s_cut_scrib = aug_fn(volume_w_batch, volume_s_batch, scrib_batch,
                                                  uncertainty_w.detach(), uncertainty_s.detach())
            scrib_w_new_ce = scrib_w_new.squeeze(1).long()
            scrib_s_new_ce = scrib_s_new.squeeze(1).long()

            outputs_w_new = model_w(volume_w_new)
            outputs_s_new = model_s(volume_s_new)

            with torch.no_grad():
                pseudo_outputs_s_new = model_w(volume_s_new)
                pseudo_outputs_w_new = model_s(volume_w_new)

                pseudo_outputs_soft_s = torch.softmax(pseudo_outputs_s_new, dim=1)
                pseudo_outputs_soft_w = torch.softmax(pseudo_outputs_w_new, dim=1)

                pseudo_label_s = torch.argmax(pseudo_outputs_soft_s.detach(), dim=1, keepdim=False)
                pseudo_label_w = torch.argmax(pseudo_outputs_soft_w.detach(), dim=1, keepdim=False)

            loss_sup_new = 0.5 * (
                        p_ce_loss_fn(outputs_w_new, scrib_w_new_ce) + p_ce_loss_fn(outputs_s_new, scrib_s_new_ce))

            loss_edl_new = compute_edl_loss(outputs_w_new, outputs_s_new, epoch_num, scrib_w_new, scrib_s_new,
                                            num_classes)

            pseudo_supervision_new = \
                ce_loss_fn(outputs_w_new, pseudo_label_w) + ce_loss_fn(outputs_s_new, pseudo_label_s)

            loss_2 = loss_sup_new + loss_edl_new + pseudo_supervision_new

            w_cut_batch = rearrange(w_cut_batch, 'b i c w h l -> (b i) c w h l')
            s_cut_batch = rearrange(s_cut_batch, 'b i c w h l -> (b i) c w h l')

            w_cut_scrib = rearrange(w_cut_scrib, 'b i c w h l -> (b i) c w h l').squeeze(1)
            s_cut_scrib = rearrange(s_cut_scrib, 'b i c w h l -> (b i) c w h l').squeeze(1)

            outputs_w_cut, w_fea, _ = model_w(w_cut_batch, out_all=True)
            outputs_s_cut, s_fea, _ = model_s(s_cut_batch, out_all=True)

            with torch.no_grad():
                pseudo_outputs_s_cut = model_w(s_cut_batch)
                pseudo_outputs_w_cut = model_s(w_cut_batch)

                pseudo_outputs_soft_s_cut = torch.softmax(pseudo_outputs_s_cut, dim=1)
                pseudo_outputs_soft_w_cut = torch.softmax(pseudo_outputs_w_cut, dim=1)

                pseudo_label_s_cut = torch.argmax(pseudo_outputs_soft_s_cut.detach(), dim=1, keepdim=False)
                pseudo_label_w_cut = torch.argmax(pseudo_outputs_soft_w_cut.detach(), dim=1, keepdim=False)

            loss_sup_cut = 0.5 * (p_ce_loss_fn(outputs_w_cut, w_cut_scrib.long()) +
                                  p_ce_loss_fn(outputs_s_cut, s_cut_scrib.long()))

            pseudo_supervision_cut = \
                ce_loss_fn(outputs_w_cut, pseudo_label_w_cut) + ce_loss_fn(outputs_s_cut, pseudo_label_s_cut)

            loc_w_out = loc_model(w_fea)
            loc_s_out = loc_model(s_fea)

            loc_w_out = F.log_softmax(loc_w_out, dim=1)
            loc_s_out = F.log_softmax(loc_s_out, dim=1)

            w_cut_idx = rearrange(w_cut_idx, 'b i c -> (b i) c')
            s_cut_idx = rearrange(s_cut_idx, 'b i c -> (b i) c')

            loss_loc = 0.5 * (F.nll_loss(loc_w_out, w_cut_idx.squeeze(1)) + F.nll_loss(loc_s_out, s_cut_idx.squeeze(1)))

            loss_3 = (loss_sup_cut + 0.1 * loss_loc + pseudo_supervision_cut) / 6

            loss = loss_1 + loss_2 + loss_3

            optimizer_w.zero_grad()
            optimizer_s.zero_grad()
            optimizer_loc.zero_grad()

            loss.backward()

            optimizer_w.step()
            optimizer_s.step()
            optimizer_loc.step()

            lr_ = base_lr * (1.0 - iter_num / max_iterations) ** 0.9
            for param_group_w in optimizer_w.param_groups:
                param_group_w['lr'] = lr_
            for param_group_s in optimizer_s.param_groups:
                param_group_s['lr'] = lr_
            for param_group_loc in optimizer_loc.param_groups:
                param_group_loc['lr'] = lr_

            iter_num = iter_num + 1
            writer.add_scalar('info/lr', lr_, iter_num)
            writer.add_scalar('info/loss', loss.clone().detach().cpu().numpy(), iter_num)
            if edhaf_terms is not None:
                for _name in ('dis', 'align', 'ps', 'reg', 'edge'):
                    writer.add_scalar('edhaf/{}'.format(_name), float(edhaf_terms[_name]), iter_num)
                writer.add_scalar('edhaf/total', float(edhaf_terms['total'].detach()), iter_num)
                writer.add_scalar('edhaf/phi', edhaf_terms['phi'], iter_num)

            logging.info('iteration %d : loss : %f' % (iter_num, loss.item()))

            if iter_num % 20 == 0:
                writer = write_image_log2(writer, iter_num, volume_w_batch, volume_s_batch, outputs_w, outputs_s,
                                          scrib_batch, uncertainty_w, uncertainty_s, volume_w_new, volume_s_new,
                                          outputs_w_new, outputs_s_new, scrib_w_new, scrib_s_new,
                                          w_cut_batch, s_cut_batch, outputs_w_cut, outputs_s_cut,
                                          w_cut_scrib, s_cut_scrib, 15)

            if iter_num > 0 and iter_num % 200 == 0:
                model_w.eval()
                dice_all_w = test_util.validation_all_case_monai(model_w,
                                                                 num_classes=num_classes,
                                                                 val_loader=val_loader,
                                                                 patch_size=args.patch_size)
                dice_avg_w = dice_all_w
                logging.info('iteration {}, average model_w DSC: {:.3f}'.format(iter_num, dice_avg_w))

                if dice_avg_w > best_dice_avg_w:
                    best_dice_avg_w = dice_avg_w
                    save_mode_path = os.path.join(snapshot_path,
                                                  'model_w_iter_{}_dice_{}.pth'.format(iter_num, best_dice_avg_w))
                    save_best_path = os.path.join(snapshot_path, '{}_best_model_w.pth'.format(args.exp))
                    torch.save(model_w.state_dict(), save_mode_path)
                    torch.save(model_w.state_dict(), save_best_path)
                    logging.info("save best model_w to {}".format(save_mode_path))
                writer.add_scalar('Val_dice_w/Dice', dice_avg_w, iter_num)
                writer.add_scalar('Val_dice_w/Best_dice', best_dice_avg_w, iter_num)

                logging.info('iteration %d : model_w_mean_dice : %f' % (iter_num, dice_avg_w))
                model_w.train()

                model_s.eval()
                dice_all_s = test_util.validation_all_case_monai(model_s,
                                                                 num_classes=num_classes,
                                                                 val_loader=val_loader,
                                                                 patch_size=args.patch_size)
                dice_avg_s = dice_all_s
                logging.info('iteration {}, average model_s DSC: {:.3f}'.format(iter_num, dice_avg_s))

                if dice_avg_s > best_dice_avg_s:
                    best_dice_avg_s = dice_avg_s
                    save_mode_path = os.path.join(snapshot_path,
                                                  'model_s_iter_{}_dice_{}.pth'.format(iter_num, best_dice_avg_s))
                    save_best_path = os.path.join(snapshot_path, '{}_best_model_s.pth'.format(args.exp))
                    torch.save(model_s.state_dict(), save_mode_path)
                    torch.save(model_s.state_dict(), save_best_path)
                    logging.info("save best model_s to {}".format(save_mode_path))
                writer.add_scalar('Val_dice_s/Dice', dice_avg_s, iter_num)
                writer.add_scalar('Val_dice_s/Best_dice', best_dice_avg_s, iter_num)

                logging.info('iteration %d : model_s_mean_dice : %f' % (iter_num, dice_avg_s))
                model_s.train()

            if iter_num % 3000 == 0:
                save_mode_path = os.path.join(snapshot_path, 'model_w_iter_' + str(iter_num) + '.pth')
                torch.save(model_w.state_dict(), save_mode_path)
                logging.info("save model_w to {}".format(save_mode_path))

                save_mode_path = os.path.join(snapshot_path, 'model_s_iter_' + str(iter_num) + '.pth')
                torch.save(model_s.state_dict(), save_mode_path)
                logging.info("save model_s to {}".format(save_mode_path))

            if iter_num >= max_iterations:
                break
        if iter_num >= max_iterations:
            iterator.close()
            break
    writer.close()
    return "Training Finished!"

if __name__ == "__main__":
    if not args.deterministic:
        cudnn.benchmark = True
        cudnn.deterministic = False
    else:
        cudnn.benchmark = False
        cudnn.deterministic = True

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)

    snapshot_path = "../{}_model_final/{}".format(args.exp, args.dataset_name)
    if not os.path.exists(snapshot_path):
        os.makedirs(snapshot_path)
    if os.path.exists(snapshot_path + '/code'):
        shutil.rmtree(snapshot_path + '/code')
    shutil.copytree('.', snapshot_path + '/code',
                    shutil.ignore_patterns(['.git', '__pycache__']))

    logging.basicConfig(filename=snapshot_path + "/log.txt", level=logging.INFO,
                        format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))
    train(args, snapshot_path)
