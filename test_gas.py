import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from torch import autograd
from scipy.special import comb, perm

import numpy as np
import random

import sys, os

sys.path.append("./exp_gas/gas_model")
sys.path.append("./src")
from gas_model import mlp, Model_for_shap
# from adult_model import mlp, Model_for_shap
# from train_gas import load_data, validate, save_checkpoint
# from captum.attr import *

# from shap_utils import permutation_sample_serial, permutation_circ_mov
from old.evaluation import pearsonr_corr

import argparse
import time
# sys.path.append("../DeepCTR-Torch/deepctr_torch/models")


@torch.no_grad()
def faithful_eval(f, x, reference, score):


    instance_num, feature_num = x.shape
    class_index = f.forward(x).argmax(dim=1).unsqueeze(dim=1)
    f.set_class_index(class_index)

    mask = torch.zeros_like(score)
    arange = torch.arange(instance_num)
    reference_batch = reference.unsqueeze(dim=0).repeat((instance_num, 1))

    baseline_value = f.forward_m_batch(reference_batch)
    deltas = torch.zeros_like(score).type(torch.float)
    # shapley_rank = score.argsort(dim=1, descending=True)
    # shapley_rank = score.argsort(dim=1, descending=False)
    # shapley_rank = torch.randperm(feature_num).unsqueeze(dim=0).repeat((instance_num, 1))
    shapley_rank = torch.randn((instance_num, feature_num)).argsort(dim=1)

    for rank_index in range(feature_num):
        mask[arange, shapley_rank[:, rank_index]] = 1
        x_mask = mask * x + (1 - mask) * reference.unsqueeze(dim=0)
        cur_value = f.forward_m_batch(x_mask)
        deltas[arange, shapley_rank[:, rank_index]] = (cur_value - baseline_value).squeeze(dim=1) # torch.abs(cur_value - baseline_value).squeeze(dim=1)
        baseline_value = cur_value.clone()

    # delta_rank = deltas.argsort(dim=1, descending=True)
    # faithful = pearsonr_corr(score.abs(), deltas)
    faithful = pearsonr_corr(score, deltas)
    return faithful



@torch.no_grad()
def fidelity_eval(f, x, reference, score):


    instance_num, feature_num = x.shape
    class_index = f.forward(x).argmax(dim=1).unsqueeze(dim=1)
    f.set_class_index(class_index)

    mask = torch.zeros_like(score)
    arange = torch.arange(instance_num)
    reference_batch = reference.unsqueeze(dim=0).repeat((instance_num, 1))

    logit = f.logit_m_batch(x)
    logit_buf = torch.zeros((instance_num, feature_num+1))
    shapley_rank = score.argsort(dim=1, descending=True)
    logit_buf[:, 0:1] = logit - f.logit_m_batch(reference_batch)

    for rank_index in range(feature_num):
        mask[arange, shapley_rank[:, rank_index]] = 1
        x_mask = mask * x + (1 - mask) * reference.unsqueeze(dim=0)
        cur_value = logit - f.logit_m_batch(x_mask)
        logit_buf[:, rank_index:rank_index+1] = cur_value # torch.abs(cur_value - baseline_value).squeeze(dim=1)

    # delta_rank = deltas.argsort(dim=1, descending=True)
    # faithful = pearsonr_corr(score.abs(), deltas)

    # print(logit_buf[1])
    fidelity = logit_buf.mean()

    fidelity_1 = logit_buf.mean(dim=0)

    import matplotlib.pyplot as plt
    plt.plot(fidelity_1)
    plt.show()


    return fidelity


# @torch.no_grad()
# def faithful_eval(f, x, reference, score):
#
#
#     instance_num, feature_num = x.shape
#     class_index = f.forward(x).argmax(dim=1).unsqueeze(dim=1)
#     f.set_class_index(class_index)
#
#     # mask = torch.ones_like(score)
#     arange = torch.arange(instance_num)
#     # reference_batch = reference.unsqueeze(dim=0).repeat((instance_num, 1))
#
#     top_value = f.forward_m_batch(x)
#     deltas = torch.zeros_like(score).type(torch.float)
#     shapley_rank = torch.abs(score).argsort(dim=1, descending=True)
#
#     for rank_index in range(feature_num):
#         mask = torch.ones_like(score)
#         mask[arange, shapley_rank[:, rank_index]] = 0
#         x_mask = mask * x + (1 - mask) * reference.unsqueeze(dim=0)
#         cur_value = f.forward_m_batch(x_mask)
#         deltas[arange, shapley_rank[:, rank_index]] = (top_value - cur_value).squeeze(dim=1) # torch.abs(cur_value - baseline_value).squeeze(dim=1)
#         # baseline_value = cur_value.clone()
#
#     # delta_rank = deltas.argsort(dim=1, descending=True)
#     # faithful = pearsonr_corr(score.abs(), deltas)
#     faithful = pearsonr_corr(score, deltas)
#     return faithful


# @torch.no_grad()
# def generate_score(f, x, reference, batch_size=256, k=2):
#
#     class_idx = f(x).argmax(dim=1)
#     f.set_class_index(class_idx)
#     feature_num = x.shape[1]
#     crop_size = feature_num//k
#     outputs = f.forward_m(x)
#     outputs0 = f.forward_m(reference.unsqueeze(dim=0))
#     mask = torch.zeros(batch_size, feature_num).type(torch.int) # .type(torch.bool)
#     mask2 = torch.ones(batch_size, feature_num) # .type(torch.bool)
#
#     for idx in range(batch_size):
#         # crop_size = torch.randint(low=1, high=feature_num, size=(1,))
#         rand_perm = torch.randperm(feature_num)
#         selected_feature1 = rand_perm[0:crop_size]
#         selected_feature2 = rand_perm[crop_size:crop_size+crop_size]
#         # print(selected_feature)
#         mask[idx, selected_feature1] = 1
#         mask2[idx, selected_feature1] = 0
#
#     # print(crop_size)
#
#     x1 = x * mask + reference.unsqueeze(dim=0) * (1-mask)
#     x2 = x * mask2 + reference.unsqueeze(dim=0) * (1-mask2)
#     outputs1 = f.forward_m(x1)
#     outputs2 = f.forward_m(x2)
#
#     # print(outputs, outputs1, outputs2, outputs0)
#
#     heatmap = torch.zeros(1, feature_num)
#     # v1 = outputs1 - outputs0
#     v1 = ( -outputs2 + outputs1 )
#     # v1 = 1 / 2 * (outputs - outputs2 + outputs1 - outputs0)
#     # v2 = 1 / 2 * (outputs - outputs1 + outputs2 - outputs0)
#     mask = mask.type(torch.bool)
#
#     # print(v1)
#
#     for idx in range(batch_size):
#         heatmap[:, mask[idx]] += v1[idx]
#         # heatmap[:, ~mask[idx]] += v2[idx]
#
#     feature_freq = mask.sum(dim=0)
#     heatmap /= feature_freq
#     heatmap -= (heatmap.sum() - (outputs - outputs0))/feature_num
#
#     # print(outputs)
#     # print(outputs0)
#     # print(feature_freq)
#     # hegsns
#
#     return heatmap


# def mask_generation(batch_size, feature_num, antithetical=True):
#
#     bucket_num = batch_size//feature_num
#     queue = torch.arange(feature_num).unsqueeze(dim=0).repeat((bucket_num, 1))
#     mask = torch.zeros((bucket_num * feature_num + 1, feature_num)).type(torch.int)
#     location_map = torch.zeros((feature_num, bucket_num)).type(torch.long)
#
#     for idx in range(bucket_num):
#         if antithetical and idx > bucket_num // 2:
#             queue[idx] = torch.flip(queue[bucket_num - 1 - idx], dims=(0,))
#         else:
#             queue[idx] = queue[idx, torch.randperm(feature_num)]
#
#         for index in range(feature_num):
#             mask[idx * feature_num + index, queue[idx, 0:index+1]] = 1
#             location_map[queue[idx, index], idx] = idx * feature_num + index
#
#             # if queue[idx, index] == 0:
#             #     print(queue[idx, 0:index+1])
#             #     print(queue[idx, 0:index])
#             #     print(location_map[queue[idx, index], idx])
#             #     print(location_map[queue[idx, index], idx]-1)
#             #     print(mask[idx * feature_num + index])
#             #     print(mask[idx * feature_num + index-1])
#             #
#             #     hegsns
#
#     location_map_wo = location_map - 1
#     location_map_wo[location_map_wo % feature_num == (feature_num - 1)] = -1
#
#     return mask, location_map, location_map_wo, queue


def mask_generation(batch_size, feature_num):

    bucket_num = batch_size//feature_num
    bucket_range = torch.arange(bucket_num).unsqueeze(dim=1)

    # mask = torch.zeros((bucket_num * feature_num, feature_num)).type(torch.int)
    # location_map = torch.zeros((feature_num, bucket_num)).type(torch.long)
    #
    # for idx in range(bucket_num):
    #     if idx >= bucket_num // 2:
    #         queue[idx] = torch.flip(queue[bucket_num - 1 - idx], dims=(0,))
    #     else:
    #         queue[idx] = queue[idx, torch.randperm(feature_num)]

    # for idx in range(bucket_num):
    #     for index in range(feature_num):
    #         mask[idx * feature_num + index, queue[idx, 0:index+1]] = 1
    # location_map[queue[idx, index], idx] = idx * feature_num + index

    queue_half = torch.randn((bucket_num//2, feature_num)).argsort(dim=1)
    queue = torch.cat([queue_half, torch.flip(queue_half, dims=(0,1))], dim=0)

    mask = torch.zeros((bucket_num, feature_num, feature_num)).type(torch.int)
    for index in range(feature_num):
        mask[bucket_range, index, queue[:, 0:index + 1]] = 1
        # print(mask[:, index, :].sum(dim=1))

    mask = mask.reshape((-1, feature_num))
    location_map = (queue.argsort(dim=1) + torch.arange(bucket_num).unsqueeze(dim=1) * feature_num).T

    # print(location_map[0])
    # print(location_map[-1])
    # print(queue[0])
    # print(queue[1])
    # for idx in range(bucket_num):
    #     for index in range(feature_num):
    #
    #         if queue[idx, index] == 0:
    #             print(queue[idx])
    #             print(queue[bucket_num - 1 - idx])
    #             print(location_map[queue[idx, index], idx])
    #             print(location_map[queue[idx, index], bucket_num - 1 - idx])
    #             print(mask[idx * feature_num + index])
    #             print(mask[(bucket_num - 1 - idx) * feature_num + index])
    #
    #             hegsns

    # location_map_wo = location_map - 1
    # location_map_wo[location_map_wo % feature_num == (feature_num - 1)] = -1

    return mask, location_map, queue


# def mask_selection(feature_idx, feature_num, location_map):
#
#     return location_map




@torch.no_grad()
def generate_score(f, x, reference, batch_size=256, k=2):

    class_idx = f(x).argmax(dim=1)
    f.set_class_index(class_idx)
    feature_num = x.shape[1]
    # crop_size = feature_num//k
    # queue = torch.arange(feature_num).unsqueeze(dim=0).repeat((batch_size, 1))
    # mask = torch.zeros(batch_size, feature_num).type(torch.int) # .type(torch.bool)
    # for idx in range(batch_size):
    #     rand_perm = queue[idx, torch.randperm(feature_num)]
    #     mask[idx, rand_perm[0:crop_size]] = 1

    mask = torch.randint(0, 2, size=(batch_size, feature_num))

    # Pair sampling is not work? No.
    # mask = torch.randint(0, 2, size=(batch_size//2, feature_num))
    # mask = torch.cat([mask, 1-mask], dim=0)

    x_mask = x * mask + reference.unsqueeze(dim=0) * (1-mask)
    outputs_mask = f.forward_m(x_mask).squeeze(dim=1)
    # print(outputs, outputs1, outputs2, outputs0)

    mask = mask.type(torch.bool)
    fv_buf = torch.zeros((feature_num, batch_size))
    bv_buf = torch.zeros((feature_num, batch_size))

    for feature_idx in range(feature_num):
        cmask = mask.T[feature_idx]
        fv_buf[feature_idx, cmask] = outputs_mask[cmask]
        bv_buf[feature_idx, ~cmask] = outputs_mask[~cmask]

    heatmap = fv_buf.sum(dim=1)/mask.sum(dim=0) - bv_buf.sum(dim=1)/(batch_size-mask.sum(dim=0)) # + (outputs - outputs0)
    heatmap = heatmap.unsqueeze(dim=0)

    # Nnormalize
    outputs = f.forward_m(x)
    outputs0 = f.forward_m(reference.unsqueeze(dim=0))

    # Nnormalize
    # print(heatmap.sum())
    heatmap -= (heatmap.sum() - (outputs - outputs0))/feature_num
    # heatmap -= (heatmap.sum() - (outputs - outputs0))*heatmap.abs()/heatmap.abs().sum()

    # print(heatmap)
    # hegsns

    return heatmap


# @torch.no_grad()
# def generate_score_MS(f, x, reference, batch_size=256, k=2):
#
#     class_idx = f(x).argmax(dim=1)
#     f.set_class_index(class_idx)
#     feature_num = x.shape[1]
#     mask, location_map, location_map_wo, queue = mask_generation(batch_size, feature_num)
#
#     x_mask = x * mask + reference.unsqueeze(dim=0) * (1-mask)
#     outputs_mask = f.forward_m(x_mask).squeeze(dim=1)
#     heatmap = torch.zeros((feature_num,))
#
#     for feature_idx in range(feature_num):
#
#         heatmap[feature_idx] = outputs_mask[location_map[feature_idx]].mean() - \
#                                     outputs_mask[location_map_wo[feature_idx]].mean()
#
#     heatmap = heatmap.unsqueeze(dim=0)
#
#     # Nnormalize
#     # print(heatmap.sum())
#     # heatmap -= (heatmap.sum() - (outputs - outputs0))/feature_num
#     # heatmap -= (heatmap.sum() - (outputs - outputs0))*heatmap.abs()/heatmap.abs().sum()
#
#     # print(heatmap)
#     # hegsns
#
#     return heatmap


@torch.no_grad()
def generate_score_MS(f, x, reference, batch_size=256):

    class_idx = f(x).argmax(dim=1)
    f.set_class_index(class_idx)
    feature_num = x.shape[1]
    mask, location_map, queue = mask_generation(batch_size, feature_num)

    x_mask = x * mask + reference.unsqueeze(dim=0) * (1-mask)
    x_mask0 = x * (1-mask) + reference.unsqueeze(dim=0) * mask
    outputs = f.forward_m(x)
    outputs0 = f.forward_m(reference.unsqueeze(dim=0))

    group_sv = (outputs - f.forward_m(x_mask0) +
                    f.forward_m(x_mask) - outputs0).squeeze(dim=1)
    # group_sv = (f.forward_m(x_mask) - f.forward_m(x_mask0)).squeeze(dim=1)

    heatmap = torch.zeros((feature_num,))

    for feature_idx in range(feature_num):
        heatmap[feature_idx] = group_sv[location_map[feature_idx]].mean()
        # heatmap[feature_idx] = group_sv[mask[:, feature_idx] == 1].mean() - group_sv[mask[:, feature_idx] == 0].mean()
        # print(feature_idx)
        # print(queue)
        # print(torch.where(queue == feature_idx))
        # print(mask[:, feature_idx] == 1)
        # print(mask[:, feature_idx] == 0)
        # hegsns

    heatmap = heatmap.unsqueeze(dim=0)

        # print(location_map[feature_idx])
        # print(location_map[feature_idx, 0] + location_map[feature_idx, -1]) # torch.flip(location_map[feature_idx], dims=(0,)))
        # print(location_map[feature_idx, 1] + location_map[feature_idx, -2]) # torch.flip(location_map[feature_idx], dims=(0,)))
        #
        # for idx in range(bucket_num):
        #     print(mask[location_map[feature_idx, idx]] + mask[location_map[feature_idx, bucket_num-1-idx]])
        # print(group_sv[location_map[feature_idx]])
        # hegsns
        # 1, 2, 3, 4, 5
        # 5, 4, 3, 2, 1
        # f(1,2) - f(3,4,5)
        # f(2,3,4,5) - f(1)
        # f(1,2) - f(1) + f(2,3,4,5) - f(3,4,5)

    # Nnormalize
    heatmap -= (outputs - outputs0)
    # heatmap -= (heatmap.sum() - (outputs - outputs0))/feature_num
    # heatmap -= (heatmap.sum() - (outputs - outputs0))*heatmap.abs()/heatmap.abs().sum()
    # print(heatmap.sum(), outputs - outputs0)
    # hegsns

    return heatmap


@torch.no_grad()
def feature_classify(feature_rank, buck_num=1):

    if buck_num == 1:
        return feature_rank

    buf = []
    feat_rank = feature_rank
    for idx in range(buck_num-1):
        M = len(feat_rank)
        buf.append(feat_rank[:M//2])
        feat_rank = feat_rank[M//2:]

    buf.append(feat_rank)

    return buf

@torch.no_grad()
def mask_generation(feature_buck, N, feat_num):

    masks = torch.zeros(N, feat_num)
    buck_num = len(feature_buck)
    indexes = torch.arange(N).unsqueeze(dim=1)
    for idx in range(buck_num):
        feature_buf = feature_buck[idx]
        m = len(feature_buf)
        score = torch.randn(N, m)
        indexes2 = score.argsort(dim=1)[:, :m // 2].type(torch.long)
        # print(indexes, indexes2)
        # print(feature_buf)
        indexes3 = feature_buf.unsqueeze(dim=0).repeat(N, 1)[indexes, indexes2]
        masks[indexes, indexes3] = 1

    return masks





@torch.no_grad()
def generate_score2(f, x, reference, sample_num=128):

    # feature_buck = feature_classify(torch.arange(8), 3)
    # masks = mask_generation(feature_buck, 4, 8)
    #
    # print(feature_buck)
    # print(masks)
    #
    # hegsns

    class_idx = f(x).argmax(dim=1)
    f.set_class_index(class_idx)
    feature_num = x.shape[1]

    N_init = sample_num
    Depth = 1
    group_sv = []
    feature_rank = [torch.arange(feature_num)]
    N = N_init
    mask_buf = []
    for idx in range(Depth):

        feature_buck = feature_classify(feature_rank, idx + 1)
        masks = mask_generation(feature_buck, N, feature_num)
        mask_buf.append(masks)
        all_masks = torch.cat(mask_buf, dim=0)

        x_mask = x * masks + reference.unsqueeze(dim=0) * (1 - masks)
        x_mask0 = x * (1 - masks) + reference.unsqueeze(dim=0) * masks

        gsv = (f.forward_m(x_mask) - f.forward_m(x_mask0)).squeeze(dim=1)

        group_sv.append(gsv)
        group_sv_tensor = torch.cat(group_sv, dim=0)
        # group_sv_tensor = gsv

        attr = torch.zeros((feature_num,))
        for feature_idx in range(feature_num):
            indexes = all_masks[:, feature_idx].type(torch.bool)
            attr[feature_idx] = group_sv_tensor[indexes].mean()
            # indexes = masks[:, feature_idx].type(torch.bool)
            # attr[feature_idx] = gsv[indexes].mean()

        feature_rank = attr.argsort()
        # N //= 2

    # print(attr)
    # hegsns
    return attr.unsqueeze(dim=0)


@torch.no_grad()
def mask_generation_orch(N, feat_num):

    masks = torch.zeros(N, feat_num)
    score = torch.randn(feat_num)
    ssort = score.argsort(dim=0)
    indexes0 = ssort[:feat_num//2]
    indexes1 = ssort[feat_num//2:]
    # score = torch.randn(N, feat_num)
    # ssort = score.argsort(dim=1).type(torch.long)

    for idx in range(N):
        score0 = torch.randn(feat_num//2)
        score1 = torch.randn(feat_num//2)
        s0sort = score0.argsort(dim=0)
        s1sort = score1.argsort(dim=0)
        indexes0_0 = s0sort[:feat_num//4]
        indexes0_1 = s0sort[feat_num//4:]
        indexes1_0 = s1sort[:feat_num//4]
        indexes1_1 = s1sort[feat_num//4:]
        # print(indexes0_0, indexes0_1)
        indexes0_ = torch.cat([indexes0[indexes0_0], indexes1[indexes1_0]], dim=0)
        indexes1_ = torch.cat([indexes0[indexes0_1], indexes1[indexes1_1]], dim=0)
        indexes0 = indexes0_
        indexes1 = indexes1_
        masks[idx, indexes0] = 0
        masks[idx, indexes1] = 1

    return masks

@torch.no_grad()
def generate_score_orch(f, x, reference, sample_num=32):

    # feature_buck = feature_classify(torch.arange(8), 3)
    # masks = mask_generation(feature_buck, 4, 8)
    #
    # print(feature_buck)
    # print(masks)
    #
    # hegsns

    class_idx = f(x).argmax(dim=1)
    f.set_class_index(class_idx)
    feature_num = x.shape[1]

    masks = mask_generation_orch(sample_num, feature_num)

    x_mask = x * masks + reference.unsqueeze(dim=0) * (1 - masks)
    x_mask0 = x * (1 - masks) + reference.unsqueeze(dim=0) * masks

    gsv = (f.forward_m(x_mask) - f.forward_m(x_mask0)).squeeze(dim=1)
    attr = torch.zeros((feature_num,))
    for feature_idx in range(feature_num):
        indexes = masks[:, feature_idx].type(torch.bool)
        attr[feature_idx] = gsv[indexes].mean()
        # indexes = masks[:, feature_idx].type(torch.bool)
        # attr[feature_idx] = gsv[indexes].mean()

    feature_rank = attr.argsort()
        # N //= 2

    # print(attr)
    # hegsns
    return attr.unsqueeze(dim=0)

from evaluation import fidelity_eval_1d, faithful_eval_1d


@torch.no_grad()
def shapreg_shapley(model, data_loader, reference): # , shapley_value_gt, shapley_ranking_gt):

    shapley_value_buf = []
    shapley_rank_buf = []
    MAE_buf = []
    L2_buf = []
    mAP_buf = []
    x_buf = []
    total_time = 0


    for index, (_, y, x, sh_gt, rk_gt) in enumerate(data_loader):

        # if index > 7:
        #     continue

        pred_class = model.forward(x).argmax(dim=1)
        model.set_class_index(pred_class)

        # sh_gt = (sh_gt - sh_gt.min())/(sh_gt.max() - sh_gt.min())
        shapley_gt = sh_gt.numpy()
        ranking_gt = rk_gt.numpy()
        # ranking_gt = sh_gt.argsort(dim=1).numpy()
        # feat_num = x.shape[-1]
        # print(x)

        # attr = generate_score_MS(model, x, reference, batch_size=512)
        attr = generate_score2(model, x, reference, sample_num=512)
        # attr = generate_score_orch(model, x, reference, sample_num=32)
        # attr = permutation_circ_mov(model.forward_m, x, reference, batch_size=64, antithetical=True) # False) #
        ranking = attr.argsort(dim=1).numpy()
        shapley_value_buf.append(attr)
        shapley_rank_buf.append(ranking)

        rank_mAP = ((ranking == ranking_gt).astype(np.float).sum(axis=1)/ranking_gt.shape[-1]).mean(axis=0)
        mAP_buf.append(rank_mAP)
        mAP = np.array(mAP_buf).mean(axis=0)
        # mAP_std = np.array(mAP_buf).std(axis=0)

        # print((ranking == ranking_gt).astype(np.float).sum(axis=1))
        # print(rank_mAP)
        # print(y, model.forward(x))
        # print(ranking_gt)
        # print(ranking)
        # # hegsns
        #
        # print(sh_gt)
        # # print(sh_gt.sum())
        # print(attr)
        # # print(attr.sum())

        mae = np.abs(shapley_gt - attr.numpy()).sum()
        l2_error = np.sqrt(np.square(shapley_gt - attr.numpy()).sum())

        MAE_buf.append(mae)
        L2_buf.append(l2_error)

        mae_mean = np.array(MAE_buf).mean(axis=0)
        l2_mean = np.array(L2_buf).mean(axis=0)

        x_buf.append(x.numpy())

        ae = np.abs(shapley_gt - attr.numpy())

        # for fea_index in range(ae.shape[-1]):
        #     print("Index: {}, MSE: {}".format(fea_index, ae[0, fea_index]))

        # print("Index: {}, MSE: {}, MMSE: {}".format(index, mae_mean, l2_mean))
        # print("Index: {}, MSE: {}, Rank: {}".format(index, mae_mean, mAP))
        print("Index: {}, MSE: {}, Rank: {}".format(index, mae, rank_mAP))
        # print("Index: {}, Rank Precision: {}, ACC: {}, ACC std: {}".format(index, rank_mAP, mAP, mAP_std))
        # stop

        # import matplotlib.pyplot as plt
        # plt.scatter(L2_buf, MAE_buf)
        # plt.show()
        # hegsns

        if index == 100:
            break
        # break

    shapley_value_buf = np.concatenate(shapley_value_buf, axis=0)
    shapley_rank_buf = np.concatenate(shapley_rank_buf, axis=0)
    x_buf = np.concatenate(x_buf, axis=0)

    shapley_value_buf = torch.from_numpy(shapley_value_buf).type(torch.float)
    shapley_rank_buf = torch.from_numpy(shapley_rank_buf).type(torch.int)
    x_buf = torch.from_numpy(x_buf).type(torch.float)

    # faith = faithful_eval(model, x_buf, reference, shapley_value_buf)
    # fidelity = fidelity_eval(model, x_buf, reference, shapley_value_buf)
    _, _, _, fidelity = fidelity_eval_1d(model, x_buf, reference, shapley_value_buf, device=torch.device("cpu"))
    fidelity_mean = fidelity[:, 31] # .mean() # dim=0)
    # print(faith)
    # print(fidelity[:len(reference)//2].mean(dim=1))
    print(fidelity_mean.mean())
    hegsns

    return shapley_value_buf, shapley_rank_buf, total_time

        # attr_buf = []
        #
        # for index in range(10):
        #     attr = interaware_kernel_shap(model.forward, z, reference, error_matrix)
        #     # print(attr)
        #     # print(attr.argsort(axis=1))
        #     attr_buf.append(attr.reshape(1, -1))
        #
        # attr_buf = torch.cat(attr_buf, dim=0)
        # MSE = torch.square(attr_buf - shapley_gt).mean(dim=0) # .sum(dim=1) #
        # MSE_sum = torch.square(attr_buf - shapley_gt).sum(dim=1).mean(dim=0) #  #
        # print("MSE: {}".format(MSE_sum))


parser = argparse.ArgumentParser()
parser.add_argument("--sample_num", type=int, help="number of samples", default=16) # for good shapley value ranking
parser.add_argument("--circ_num", type=int, help="number of circle for average", default=1) # for approaching y
parser.add_argument('--antithetical', action='store_true', help='antithetical sampling.')
parser.add_argument("--softmax", action='store_true', help="softmax model output.")
parser.add_argument("--save", action='store_true', help="save estimated shapley value.")
args = parser.parse_args()


if __name__ == "__main__":

    # datasets_torch, cate_attrib_book, dense_feat_index, sparse_feat_index = load_data('./adult-dataset/adult.csv', val_size=0.2, test_size=0.2, run_num=0) #
    # x_train, y_train, z_train, x_val, y_val, z_val, x_test, y_test, z_test = datasets_torch
    # print(x_train.shape)

    # print(cate_attrib_book)

    # checkpoint = torch.load("./adult-dataset/model_adult_m_1_r_0.pth.tar")
    checkpoint = torch.load("./exp_gas/gas_model/model_gas_softplus_r_0.pth.tar")

    # print(checkpoint)
    dense_feat_index  = checkpoint["dense_feat_index"]
    sparse_feat_index = checkpoint["sparse_feat_index"]
    cate_attrib_book  = checkpoint["cate_attrib_book"]

    model = mlp(input_dim=checkpoint["input_dim"],
                output_dim=checkpoint["output_dim"],
                layer_num=checkpoint["layer_num"],
                hidden_dim=checkpoint["hidden_dim"],
                activation=checkpoint["activation"])

    model.load_state_dict(checkpoint["state_dict"])

    model_for_shap = Model_for_shap(model, dense_feat_index, sparse_feat_index, cate_attrib_book)

    x_test = checkpoint["test_data_x"]
    y_test = checkpoint["test_data_y"]
    z_test = checkpoint["test_data_z"]
    shapley_value_gt = checkpoint["test_shapley_value"]
    shapley_ranking_gt = checkpoint["test_shapley_ranking"]
    reference = checkpoint["reference_test"]

    N = shapley_value_gt.shape[0]
    print(N)
    data_loader = DataLoader(TensorDataset(x_test[0:N], y_test[0:N], z_test[0:N], shapley_value_gt, shapley_ranking_gt[0:N]), batch_size=1, shuffle=False, drop_last=False, pin_memory=True)
    # data_loader = DataLoader(TensorDataset(x_test, y_test, z_test, shapley_value_gt, shapley_ranking_gt), batch_size=1, shuffle=False, drop_last=False, pin_memory=True)

    # print(x_test[:, 0:5])
    # print(z_test[:, 0:5])


    shapley_value, shapley_rank, total_time = shapreg_shapley(model_for_shap, data_loader, reference) #, shapley_value_gt, shapley_ranking_gt)
    # save_checkpoint_name = "../results/permutation_" + "att_"*args.antithetical + "gas_" + model.activation_str.split(".")[-1] + "_s_" + str(args.sample_num) + "_KS_r_" + str(checkpoint["round_index"]) + ".pth.tar"

    # if args.save:
    #     save_checkpoint(save_checkpoint_name,
    #                     round_index=checkpoint["round_index"],
    #                     shapley_value_gt=shapley_value_gt,
    #                     shapley_ranking_gt=shapley_ranking_gt,
    #                     shapley_value=shapley_value,
    #                     shapley_rank=shapley_rank,
    #                     sample_num=args.sample_num,
    #                     total_time=total_time,
    #                     )
