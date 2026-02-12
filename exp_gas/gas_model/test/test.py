import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from torch import autograd

import numpy as np

import sys, os

sys.path.append("../")
from gas_model import mlp, Model_for_shap
from train_gas import load_data, validate, save_checkpoint
# from captum.attr import *

sys.path.append("../../../meta_shap")
from shap_utils import permutation_sample_serial
from shap_utils import sample_shap, sample_shap2

import argparse
import time
# sys.path.append("../DeepCTR-Torch/deepctr_torch/models")

@torch.no_grad()
def shapreg_shapley(model, data_loader, reference): # , shapley_value_gt, shapley_ranking_gt):

    shapley_value_buf = []
    shapley_rank_buf = []
    MAE_buf = []
    L2_buf = []
    mAP_buf = []
    total_time = 0

    cumu_mae_sum = 0
    MAE_buf = []
    for index, (_, y, x, sh_gt, rk_gt) in enumerate(data_loader):

        # if index != 2:
        #     continue

        pred_class = model.forward(x).argmax(dim=1)
        model.set_class_index(pred_class)

        shapley_gt = sh_gt.numpy()[0]
        # ranking_gt = rk_gt.numpy()
        feat_num = x.shape[-1]

        # print(x)

        cumu_mae = 0
        N = 32



        MAE_min_buf = []


        cumu_mae = 0

        for feature_index in range(128):

            for idx in range(10):

                select_index = np.random.choice(np.arange(feat_num), 5)
                action = np.zeros(feat_num)
                action[select_index] = 1
                action[feature_index] = 1
                action_tensor = torch.from_numpy(action).type(torch.int)
                # attr = sample_shap(model.forward_m, x, reference, feature_index, action_tensor)
                attr = sample_shap2(model.forward_m, x, reference, feature_index, 32)


                ranking = attr.argsort(axis=1)
                shapley_value_buf.append(attr)
                shapley_rank_buf.append(ranking)

                # rank_mAP = ((ranking == ranking_gt).astype(np.float).sum(axis=1)/ranking_gt.shape[-1]).mean(axis=0)
                # mAP_buf.append(rank_mAP)
                # mAP = np.array(mAP_buf).mean(axis=0)
                # mAP_std = np.array(mAP_buf).std(axis=0)
                # print(shapley_gt[feature_index], attr.numpy())

                mae = np.abs(shapley_gt[feature_index] - attr.numpy()).sum()
                l2_error = np.sqrt(np.square(shapley_gt[feature_index] - attr.numpy()).sum())

                # mae_mean = np.array(MAE_buf).mean(axis=0)
                # l2_mean = np.array(L2_buf).mean(axis=0)

                MAE_min_buf.append(mae)

            mae_min = np.array(MAE_min_buf).min()
            cumu_mae += mae_min

            # print("Sample Index: {}, MSE: {}, MMSE: {}".format(idx, cumu_mae, l2_error))

            # feature_mae[feature_index] += mae

        MAE_buf.append(cumu_mae)
        print("Index: {}, MSE: {}".format(index, np.array(MAE_buf).mean()))
        # print("Feature mea rank:", feature_mae.argsort())

        # cumu_mae = 0
        # for feature_index in range(128):
        #
        #     attr = sample_shap2(model.forward_m, x, reference, feature_index, 32)
        #
        #     ranking = attr.argsort(axis=1)
        #     shapley_value_buf.append(attr)
        #     shapley_rank_buf.append(ranking)
        #
        #     # rank_mAP = ((ranking == ranking_gt).astype(np.float).sum(axis=1)/ranking_gt.shape[-1]).mean(axis=0)
        #     # mAP_buf.append(rank_mAP)
        #     # mAP = np.array(mAP_buf).mean(axis=0)
        #     # mAP_std = np.array(mAP_buf).std(axis=0)
        #     # print(shapley_gt[feature_index], attr.numpy())
        #
        #     mae = np.abs(shapley_gt[feature_index] - attr.numpy()).sum()
        #     l2_error = np.sqrt(np.square(shapley_gt[feature_index] - attr.numpy()).sum())
        #
        #     # mae_mean = np.array(MAE_buf).mean(axis=0)
        #     # l2_mean = np.array(L2_buf).mean(axis=0)
        #
        #     # print("Feature Index: {}, MSE: {}, MMSE: {}".format(feature_index, mae, l2_error))
        #
        #     # mae_min = np.array(MAE_buf).mean()
        #     cumu_mae += mae
        #
        # print("Index: {}, MSE: {}".format(index, cumu_mae))
        # # print("Sample Index: {}, MSE: {}".format(idx, cumu_mae))
        # # print("Feature


        # for iii in range(2):
        #
        #     MAE_buf = []
        #     feature_mae = np.zeros(128)
        #
        #     for idx in range(10):
        #         cumu_mae = 0
        #         for feature_index in range(128):
        #
        #             # select_index = np.random.choice(np.arange(feat_num), 6)
        #             # action = np.zeros(feat_num)
        #             # action[select_index] = 1
        #             # action[feature_index] = 1
        #             # action_tensor = torch.from_numpy(action).type(torch.int)
        #             attr = sample_shap2(model.forward_m, x, reference, feature_index, int(resource[feature_index]))
        #
        #
        #             ranking = attr.argsort(axis=1)
        #             shapley_value_buf.append(attr)
        #             shapley_rank_buf.append(ranking)
        #
        #             # rank_mAP = ((ranking == ranking_gt).astype(np.float).sum(axis=1)/ranking_gt.shape[-1]).mean(axis=0)
        #             # mAP_buf.append(rank_mAP)
        #             # mAP = np.array(mAP_buf).mean(axis=0)
        #             # mAP_std = np.array(mAP_buf).std(axis=0)
        #             # print(shapley_gt[feature_index], attr.numpy())
        #
        #             mae = np.abs(shapley_gt[feature_index] - attr.numpy()).sum()
        #             l2_error = np.sqrt(np.square(shapley_gt[feature_index] - attr.numpy()).sum())
        #
        #             # mae_mean = np.array(MAE_buf).mean(axis=0)
        #             # l2_mean = np.array(L2_buf).mean(axis=0)
        #
        #             # print("Feature Index: {}, MSE: {}, MMSE: {}".format(feature_index, mae, l2_error))
        #
        #             # mae_min = np.array(MAE_buf).mean()
        #             cumu_mae += mae
        #             feature_mae[feature_index] += mae
        #
        #         # print("Sample Index: {}, MSE: {}".format(idx, cumu_mae))
        #         # print("Feature mea rank:", feature_mae.argsort())
        #
        #         MAE_buf.append(cumu_mae)
        #         # L2_buf.append(l2_error)
        #
        #     # cumu_mae_sum += cumu_mae
        #
        #     print("MAX: {}, MIN: {}, MEAN: {}".format(np.array(MAE_buf).max(), np.array(MAE_buf).min(), np.array(MAE_buf).mean()))
        #     # print(feature_mae/100)
        #
        #     resource = np.round(resource.sum() * torch.nn.functional.softmax(torch.from_numpy(feature_mae)))
        #     # print(resource)
        #
        #     print("------------------------------------")
            # hegsns


        # hegsns

        # print("Index: {}, MAE: {}".format(index, cumu_mae))
        # print("Index: {}, MAE: {}".format(index, cumu_mae_sum/(index+1)))
        # print("Index: {}, Rank Precision: {}, ACC: {}, ACC std: {}".format(index, rank_mAP, mAP, mAP_std))
        # stop

        if index == 100:
            break

        # break

    shapley_value_buf = np.concatenate(shapley_value_buf, axis=0)
    shapley_rank_buf = np.concatenate(shapley_rank_buf, axis=0)

    shapley_value_buf = torch.from_numpy(shapley_value_buf).type(torch.float)
    shapley_rank_buf = torch.from_numpy(shapley_rank_buf).type(torch.int)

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

    checkpoint = torch.load("../model_gas_softplus_KS_r_0.pth.tar")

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
    #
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
