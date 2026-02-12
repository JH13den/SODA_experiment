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
from shap_utils import permutation_sample_serial, sample_shap

import argparse
import time
# sys.path.append("../DeepCTR-Torch/deepctr_torch/models")

# SHEAR
def get_second_order_grad(model, x, device=None):

    # x = torch.FloatTensor(x).to(device)
    # print(x.dtype)

    with torch.set_grad_enabled(True):

        if x.nelement() < 2:
            return np.array([])

        x.requires_grad = True

        y = model(x)
        grads = autograd.grad(y, x, create_graph=True)[0].squeeze()

        grad_list = []
        for j, grad in enumerate(grads):
            grad2 = autograd.grad(grad, x, retain_graph = True)[0].squeeze()
            grad_list.append(grad2)

        grad_matrix = torch.stack(grad_list)
        return torch.abs(grad_matrix)



@torch.no_grad()
def distance_estimation(x, reference):

    distance_vector = torch.abs(x - reference.unsqueeze(dim=0)).squeeze(dim=0)
    distance_i, distance_j = torch.meshgrid(distance_vector, distance_vector)
    distance_matrix = distance_i * distance_j

    return distance_matrix


@torch.no_grad()
def error_term_estimation(mlp, x, reference):
    # interaction_scores = {}
    device = torch.device("cpu")
    grad_matrix_1 = get_second_order_grad(mlp, x, device)
    distance_matrix = distance_estimation(x, reference)
    error_matrix = grad_matrix_1 * distance_matrix * (1-torch.eye(distance_matrix.shape[0]))
    # error_matrix = grad_matrix_1 * (1-torch.eye(distance_matrix.shape[0]))

    # print(grad_matrix_1.shape)
    # print(distance_matrix[33])

    return error_matrix


@torch.no_grad()
def shapreg_shapley(model, data_loader, reference): # , shapley_value_gt, shapley_ranking_gt):

    shapley_value_buf = []
    shapley_rank_buf = []
    MAE_buf = []
    L2_buf = []
    mAP_buf = []
    total_time = 0


    for index, (_, y, x, sh_gt, rk_gt) in enumerate(data_loader):

        # if index != 2:
        #     continue

        pred_class = model.forward(x).argmax(dim=1)
        model.set_class_index(pred_class)

        shapley_gt = sh_gt.numpy()
        # ranking_gt = rk_gt.numpy()
        # feat_num = x.shape[-1]
        # print(x)

        error_matrix = error_term_estimation(model.forward_m, x, reference).detach().numpy()
        # print(error_matrix)

        attr = torch.zeros(1, 128)

        for feature_index in range(128):
            error_vector = error_matrix[feature_index]
            topK_node = (error_vector.argsort()[::-1])[0:5]

            action_tensor = torch.zeros(128).type(torch.int)
            action_tensor[feature_index] = 1
            action_tensor[list(topK_node)] = 1
            attr[0, feature_index] = sample_shap(model.forward_m, x, reference, feature_index, action_tensor)

        ranking = attr.argsort(dim=1)
        shapley_value_buf.append(attr)
        shapley_rank_buf.append(ranking)

        # rank_mAP = ((ranking == ranking_gt).astype(np.float).sum(axis=1)/ranking_gt.shape[-1]).mean(axis=0)
        # mAP_buf.append(rank_mAP)
        # mAP = np.array(mAP_buf).mean(axis=0)
        # mAP_std = np.array(mAP_buf).std(axis=0)

        # print(shapley_gt, attr.numpy())

        mae = np.abs(shapley_gt - attr.numpy()).sum()
        l2_error = np.sqrt(np.square(shapley_gt - attr.numpy()).sum())

        MAE_buf.append(mae)
        L2_buf.append(l2_error)

        mae_mean = np.array(MAE_buf).mean(axis=0)
        l2_mean = np.array(L2_buf).mean(axis=0)

        ae = np.abs(shapley_gt - attr.numpy())

        # for fea_index in range(ae.shape[-1]):
        #     print("Index: {}, MSE: {}".format(fea_index, ae[0, fea_index]))

        print("Index: {}, MSE: {}, MMSE: {}".format(index, mae_mean, l2_mean))
        # print("Index: {}, MSE: {}, MMSE: {}".format(index, mae, l2_error))
        # print("Index: {}, Rank Precision: {}, ACC: {}, ACC std: {}".format(index, rank_mAP, mAP, mAP_std))
        # stop

        if index == 100:
            hegsns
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
    save_checkpoint_name = "../results/permutation_" + "att_"*args.antithetical + "gas_" + model.activation_str.split(".")[-1] + "_s_" + str(args.sample_num) + "_KS_r_" + str(checkpoint["round_index"]) + ".pth.tar"

    if args.save:
        save_checkpoint(save_checkpoint_name,
                        round_index=checkpoint["round_index"],
                        shapley_value_gt=shapley_value_gt,
                        shapley_ranking_gt=shapley_ranking_gt,
                        shapley_value=shapley_value,
                        shapley_rank=shapley_rank,
                        sample_num=args.sample_num,
                        total_time=total_time,
                        )
