import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from torch import autograd

import numpy as np

import sys, os

sys.path.append("../")
sys.path.append("../../adult_model")
from gas_model import mlp, Model_for_shap
# from adult_model import mlp, Model_for_shap

# from train_gas import load_data, validate, save_checkpoint
# from captum.attr import *

# sys.path.append("../../../meta_shap")
# from shap_utils import permutation_sample_serial, permutation_circ_mov
from shapreg import removal, games, shapley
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
    # shapley_rank = score.argsort(dim=1, descending=True)
    shapley_rank = torch.randn((instance_num, feature_num)).argsort(dim=1)

    for rank_index in range(feature_num):
        mask[arange, shapley_rank[:, rank_index]] = 1
        x_mask = mask * x + (1 - mask) * reference.unsqueeze(dim=0)
        cur_value = f.forward_m_batch(x_mask)
        deltas[arange, shapley_rank[:, rank_index]] = torch.abs(cur_value - baseline_value).squeeze(dim=1)
        baseline_value = cur_value.clone()

    # delta_rank = deltas.argsort(dim=1, descending=True)
    faithful = pearsonr_corr(score.abs(), deltas)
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


# Kernal SHAP
# import shap
def ks_shapley_value(imputer, x, batch_size):

    x = x.numpy()
    game = games.PredictionGame(imputer, x[0])

    attr = shapley.ShapleyRegression(game, paired_sampling=False, detect_convergence=False,
                                     n_samples=1, batch_size=batch_size,
                                     bar=False)

    return attr.values.reshape(1, -1)

    # reference = reference.unsqueeze(dim=0).numpy()
    # explainer = shap.KernelExplainer(f, reference)
    # x = x[0].numpy()
    # attr = explainer.shap_values(x, nsamples=batch_size)[0].reshape(1, -1)
    #
    # return attr


@torch.no_grad()
def shapreg_shapley(model, data_loader, reference): # , shapley_value_gt, shapley_ranking_gt):

    shapley_value_buf = []
    shapley_rank_buf = []
    MAE_buf = []
    L2_buf = []
    mAP_buf = []
    x_buf = []
    total_time = 0

    imputer = removal.MarginalExtension(reference.unsqueeze(dim=0).numpy(), model.forward_m_np)

    for index, (_, y, x, sh_gt, rk_gt) in enumerate(data_loader):

        # if index != 2:
        #     continue

        pred_class = model.forward(x).argmax(dim=1)
        model.set_class_index(pred_class)

        shapley_gt = sh_gt.numpy()
        ranking_gt = rk_gt.numpy()
        # feat_num = x.shape[-1]
        # print(x)


        # attr = ks_shapley_value(model.forward_m_np, x, reference, batch_size=2048) # True) #
        attr = ks_shapley_value(imputer, x, batch_size=1024) # True) #
        # attr = permutation_circ_mov(model.forward_m, x, reference, batch_size=64, antithetical=True) # False) #
        ranking = attr.argsort(axis=1)
        shapley_value_buf.append(attr)
        shapley_rank_buf.append(ranking)

        rank_mAP = ((ranking == ranking_gt).astype(np.float).sum(axis=1)/ranking_gt.shape[-1]).mean(axis=0)
        mAP_buf.append(rank_mAP)
        mAP = np.array(mAP_buf).mean(axis=0)
        # mAP_std = np.array(mAP_buf).std(axis=0)

        # print(shapley_gt, attr.numpy())

        mae = np.abs(shapley_gt - attr).sum()
        l2_error = np.sqrt(np.square(shapley_gt - attr).sum())

        MAE_buf.append(mae)
        L2_buf.append(l2_error)

        mae_mean = np.array(MAE_buf).mean(axis=0)
        l2_mean = np.array(L2_buf).mean(axis=0)
        x_buf.append(x.numpy())

        # ae = np.abs(shapley_gt - attr)

        # for fea_index in range(ae.shape[-1]):
        #     print("Index: {}, MSE: {}".format(fea_index, ae[0, fea_index]))

        print("Index: {}, MSE: {}, rank ACC: {}".format(index, mae_mean, mAP))
        # print("Index: {}, MSE: {}, Score: {}".format(index, mae, score))
        # print("Index: {}, Rank Precision: {}, ACC: {}, ACC std: {}".format(index, rank_mAP, mAP, mAP_std))
        # stop

        # import matplotlib.pyplot as plt
        # plt.scatter(L2_buf, MAE_buf)
        # plt.show()
        # hegsns

        if index == 100:
            # hegsns
            break
        # break

    shapley_value_buf = np.concatenate(shapley_value_buf, axis=0)
    shapley_rank_buf = np.concatenate(shapley_rank_buf, axis=0)
    x_buf = np.concatenate(x_buf, axis=0)

    shapley_value_buf = torch.from_numpy(shapley_value_buf).type(torch.float)
    shapley_rank_buf = torch.from_numpy(shapley_rank_buf).type(torch.int)
    x_buf = torch.from_numpy(x_buf).type(torch.float)

    faith = faithful_eval(model, x_buf, reference, shapley_value_buf)
    ave_fidelity = fidelity_eval(model, x_buf, reference, shapley_value_buf)

    print(faith)
    print(ave_fidelity)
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

    # checkpoint = torch.load("../../adult-dataset/model_adult_m_1_r_0.pth.tar")
    checkpoint = torch.load("../model_gas_softplus_r_0.pth.tar")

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
