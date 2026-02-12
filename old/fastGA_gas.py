import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader, Dataset
from torch import autograd
from scipy.special import comb, perm
import random
import numpy as np

import sys, os

sys.path.append("./gas_model")
sys.path.append("./adult_model")
from gas_model import mlp, Model_for_shap
# from adult_model import mlp, Model_for_shap
# from train_gas import load_data, validate, save_checkpoint
# from captum.attr import *

# from shap_utils import permutation_sample_serial, permutation_circ_mov
from evaluation import pearsonr_corr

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
    shapley_rank = torch.abs(score).argsort(dim=1, descending=True)

    for rank_index in range(feature_num):
        mask[arange, shapley_rank[:, rank_index]] = 1
        x_mask = mask * x + (1 - mask) * reference.unsqueeze(dim=0)
        cur_value = f.forward_m_batch(x_mask)
        deltas[arange, shapley_rank[:, rank_index]] = torch.abs(cur_value - baseline_value).squeeze(dim=1)
        baseline_value = cur_value.clone()

    # delta_rank = deltas.argsort(dim=1, descending=True)
    faithful = pearsonr_corr(score.abs(), deltas)
    return faithful



class XAIDataSet(Dataset):

    def __init__(self, *data_tuple): # 图片路径、注解文件路径、图片尺寸、每个grid cell预测的box数量、类别文件
        self.dataset = TensorDataset(*data_tuple)

    def __getitem__(self, index):

        return self.dataset.__getitem__(index), index

    def __len__(self):
        return len(self.dataset)


class Rollout:
    def __init__(self, size, dim, data):

        self.max_len = size
        self.data_dim = dim
        self.time_buf = torch.zeros(self.max_len,).type(torch.long)
        self.buffer = torch.zeros(self.max_len, self.data_dim)
        self.data = data

        return

    def insert(self, index, value):

        time = self.time_buf[index]
        self.buffer[index] = time/(time+1) * self.buffer[index] + value/(time+1)
        self.time_buf[index] = self.time_buf[index] + 1

        # if index == 0:
        #     print(self.buffer[index])

    def sample(self, batch_size):

        valid_index = torch.where(self.time_buf > 0)[0]
        # idx_idx = torch.randint(0, valid_index.shape[0], size=(batch_size,))
        idx = random.sample(list(valid_index), batch_size)
        return self.buffer[idx, :], self.data[idx, :]

    def __len__(self):
        return (self.time_buf > 0).sum()

        # vaild_buffer = self.buffer[self.time_buf > 0]
        # vaild_len = vaild_buffer.shape[0]
        # idx = torch.randint(0, vaild_len, size=(batch_size,))
        # return vaild_buffer[idx] # not the explanation of x

# @torch.no_grad()
# def mask_generation(feature_num):
#
#     mask = torch.zeros((feature_num + 1, feature_num)).type(torch.int)
#     location_map = torch.zeros((feature_num,)).type(torch.long)
#     queue = torch.randperm(feature_num)
#     for index in range(feature_num):
#         mask[index, queue[0:index+1]] = 1
#         location_map[queue[index]] = index
#
#     location_map_wo = location_map - 1
#     location_map_wo[location_map_wo % feature_num == (feature_num - 1)] = -1
#
#     return mask, location_map, location_map_wo, queue
#
# @torch.no_grad()
# def generate_score(f, x, reference):
#
#     class_idx = f(x).argmax(dim=1)
#     f.set_class_index(class_idx)
#     feature_num = x.shape[1]
#     mask, location_map, location_map_wo, queue = mask_generation(feature_num)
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
#     return heatmap


def mask_generation(batch_size, feature_num):

    bucket_num = batch_size//feature_num
    queue = torch.arange(feature_num).unsqueeze(dim=0).repeat((bucket_num, 1))
    mask = torch.zeros((bucket_num * feature_num, feature_num)).type(torch.int)
    location_map = torch.zeros((feature_num, bucket_num)).type(torch.long)

    for idx in range(bucket_num):
        if idx >= bucket_num // 2:
            queue[idx] = torch.flip(queue[bucket_num - 1 - idx], dims=(0,))
        else:
            queue[idx] = queue[idx, torch.randperm(feature_num)]

        for index in range(feature_num):
            mask[idx * feature_num + index, queue[idx, 0:index+1]] = 1
            location_map[queue[idx, index], idx] = idx * feature_num + index

    return mask, location_map, queue


@torch.no_grad()
def generate_score(f, x, reference, batch_size=256):

    class_idx = f(x).argmax(dim=1)
    f.set_class_index(class_idx)
    feature_num = x.shape[1]
    mask, location_map, queue = mask_generation(batch_size, feature_num)

    x_mask = x * mask + reference.unsqueeze(dim=0) * (1-mask)
    x_mask0 = x * (1-mask) + reference.unsqueeze(dim=0) * mask
    # outputs = f.forward_m(x)
    # outputs0 = f.forward_m(reference.unsqueeze(dim=0))

    group_sv = (f.forward_m(x_mask) - f.forward_m(x_mask0)).squeeze(dim=1)

    heatmap = torch.zeros((feature_num,))

    for feature_idx in range(feature_num):
        heatmap[feature_idx] = group_sv[location_map[feature_idx]].mean()

    heatmap = heatmap.unsqueeze(dim=0)

    return heatmap


@torch.no_grad()
def permutation_sample_serial(f, x, reference, antithetical=True):

    M = x.shape[-1]
    batch_size = 1
    queue = torch.arange(M).unsqueeze(dim=0).repeat((batch_size, 1))

    for idx in range(batch_size):
        if antithetical and idx > batch_size//2:
            queue[idx] = torch.flip(queue[batch_size-1-idx], dims=(0,))
        else:
            queue[idx] = queue[idx, torch.randperm(M)]

    arange = torch.arange(batch_size)
    S = torch.zeros_like(queue).type(torch.long)
    baseline_value = f(reference.unsqueeze(dim=0)).repeat((batch_size, 1))
    fv_buf = torch.zeros_like(queue).type(torch.float)
    bv_buf = torch.zeros_like(queue).type(torch.float)
    for index in range(M):
        S[arange, queue[:, index]] = 1
        # print(S.shape, x.shape, reference.shape)
        x_mask = S * x + (1-S) * reference.unsqueeze(dim=0)
        cur_value = f(x_mask)
        fv_buf[arange, queue[:, index]] = (cur_value).squeeze(dim=1)
        bv_buf[arange, queue[:, index]] = (baseline_value).squeeze(dim=1)
        baseline_value = cur_value

    deltas = fv_buf.mean(dim=0) - bv_buf.mean(dim=0)
    # print(S.shape)
    return deltas.unsqueeze(dim=0)


def train_epoch(model, train_loader, criterion, optimizer, target_model, reference, rollbuffer):

    for (data, index_buf) in train_loader:
        _, _, x, sv_gt, _ = data
        batch_size = x.shape[0]

        with torch.no_grad():
            for idx in range(batch_size):
                explanation = generate_score(target_model, x[idx].unsqueeze(dim=0), reference)
                rollbuffer.insert(index_buf[idx], explanation)

                # target_model.set_class_index(class_index[idx])
                # ps_explanation = permutation_sample_serial(target_model.forward_m, x[idx].unsqueeze(dim=0), reference)
                # rollbuffer.insert(index_buf[idx], ps_explanation)

        update_batchsize = 256
        if len(rollbuffer) >= update_batchsize:

            y_target, x_sample = rollbuffer.sample(update_batchsize)
            y = model(x_sample)
            loss_value = criterion(y, y_target)
            print(float(loss_value))
            optimizer.zero_grad()
            loss_value.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.1, norm_type=2)  # necessary!!!
            optimizer.step()

            # y = model(x)
            # loss_value = ((y - sv_gt)**2).mean() # criterion(y, sv_gt)
            # print(float(loss_value))
            # optimizer.zero_grad()
            # loss_value.backward()
            # # for name, parms in model.named_parameters():
            # #     print('-->name:', name, '-->grad_requirs:', parms.requires_grad, \
            # #           ' -->grad_value:', parms.grad)
            # nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.1, norm_type=2)  # necessary!!!
            # optimizer.step()

# def train_epoch2(model, train_loader, criterion, optimizer, target_model, reference, rollbuffer):
#
#     for (data, index_buf) in train_loader:
#         _, _, x, sv_gt, _ = data
#         batch_size = x.shape[0]
#         with torch.no_grad():
#             class_index = target_model(x).argmax(dim=1).unsqueeze(dim=1)
#             for idx in range(batch_size):
#                 target_model.set_class_index(class_index[idx])
#                 ps_explanation = permutation_sample_serial(target_model.forward_m, x[idx].unsqueeze(dim=0), reference)
#
#         y = model(x)
#         loss_value = criterion(y, ps_explanation)
#         print(float(loss_value))
#         optimizer.zero_grad()
#         loss_value.backward()
#         nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.1, norm_type=2)  # necessary!!!
#         optimizer.step()


        # batch_size, feature_num = x.shape
        # N = 256
        # y_target1_buf = torch.zeros((batch_size, N))
        # S_buf = torch.randint(0, 2, size=(batch_size, N, feature_num))
        # for idx in range(N):
        #
        #     # S = torch.randint(0, 2, size=(batch_size, feature_num))
        #     S = S_buf[:, idx, :]
        #     with torch.no_grad():
        #
        #         class_index = target_model(x).argmax(dim=1).unsqueeze(dim=1)
        #         target_model.set_class_index(class_index)
        #         y_target1 = target_model.forward_m_batch(S * x + reference.unsqueeze(dim=0) * (1-S))
        #         y_target0 = target_model.forward_m_batch((1-S) * x + reference.unsqueeze(dim=0) * S)
        #
        #     y_target1_buf[:, idx] = y_target1
        #
        # for feature_idx in range(feature_num):
        #
        #     y_target1_buf
        #
        #
        # y_target1 = y_target1_buf.mean(dim=1).unsqueeze(dim=1)
        #
        # # print(y_target1.shape)
        # # print((y * S).shape)
        # loss_value = ((((y * S - y_target1)**2).sum(dim=1))/S.sum(dim=1)).mean() #  + ((y * S + y_target0)**2).sum(dim=1)




def train(model, train_loader, val_loader, criterion, optimizer, target_model, reference, rollbuffer, max_epoch=100): # , round_num=0, checkpoint=None, save_path="./"):

    best_acc = 0
    best_state_dict = None
    model.train()
    for epoch in range(max_epoch):

        print("Epoch {} ========================".format(epoch))
        train_epoch(model, train_loader, criterion, optimizer, target_model, reference, rollbuffer)
        # val_acc, _ = validate(model, val_loader, criterion, epoch)
        # if val_acc > best_acc:
        #     best_acc = val_acc
        #     best_state_dict = copy.deepcopy(model.state_dict())

    return best_state_dict


def explainer_train(data_loader, target_model, reference, rollbuffer, max_epoch=100): # , shapley_value_gt, shapley_ranking_gt):

    explainer = mlp(input_dim=checkpoint["input_dim"],
                output_dim=checkpoint["input_dim"],
                layer_num=5,
                hidden_dim=256,
                activation="torch.nn.functional.relu")
    optimizer = torch.optim.Adam(explainer.parameters(), lr=1e-3)
    # optimizer = torch.optim.SGD(explainer.parameters(), lr=1e-3)
    criterion = torch.nn.MSELoss()

    best_state_dict = train(explainer, data_loader, None, criterion, optimizer, target_model, reference, rollbuffer, max_epoch=max_epoch) # , round_num=0, save_path="./adult-dataset/")


    # for index, (_, y, x, sh_gt, rk_gt) in enumerate(data_loader):
    #
    # return shapley_value_buf, shapley_rank_buf, total_time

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
    checkpoint = torch.load("./gas_model/model_gas_softplus_r_0.pth.tar")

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

    # x_train = checkpoint["train_data_x"]
    # y_train = checkpoint["train_data_y"]
    # z_train = checkpoint["train_data_z"]
    # reference = checkpoint["reference_train"]

    N = shapley_value_gt.shape[0]
    # N = 1
    print(N)
    # data_loader = DataLoader(XAIDataSet(x_train, y_train, z_train), batch_size=256, shuffle=True, drop_last=False, pin_memory=True)
    # data_loader = DataLoader(XAIDataSet(x_test[0:N], y_test[0:N], z_test[0:N]), batch_size=1, shuffle=True, drop_last=False, pin_memory=True)
    data_loader = DataLoader(XAIDataSet(x_test[0:N], y_test[0:N], z_test[0:N], shapley_value_gt[0:N], shapley_ranking_gt[0:N]), batch_size=8, shuffle=True, drop_last=False, pin_memory=True)
    # data_loader = DataLoader(TensorDataset(x_test, y_test, z_test, shapley_value_gt, shapley_ranking_gt), batch_size=1, shuffle=False, drop_last=False, pin_memory=True)

    # print(x_test[:, 0:5])
    # print(z_test[:, 0:5])

    rollbuffer = Rollout(size=N, dim=128, data=x_test[0:N])
    shapley_value, shapley_rank, total_time = explainer_train(data_loader, model_for_shap, reference, rollbuffer, max_epoch=512) #, shapley_value_gt, shapley_ranking_gt)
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
