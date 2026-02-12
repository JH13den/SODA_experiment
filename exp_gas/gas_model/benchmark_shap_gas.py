import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import OneHotEncoder
import pandas as pd
from torch import autograd

import sys, os

from gas_model import mlp, Model_for_shap
from train_gas import load_data, validate, save_checkpoint
# from captum.attr import *

sys.path.append("../../meta_shap")
from shap_utils import permutation_sample_serial
from eff_shap_utils import Efficient_shap
from shapreg import removal, games, shapley

# # APS
# @torch.no_grad()
# def generate_shapley_value(model, data_loader, reference):
#     # model.eval()
#     # val_acc, _ = validate(model, data_loader, None, 0)
#     # print("Testing ACC: {}".format(val_acc))
#
#     # print(reference)
#     # reference = reference.numpy()
#
#     shapley_value_buf = []
#     shapley_rank_buf = []
#     for index, (_, y, x) in enumerate(data_loader):
#
#         pred_class = model.forward(x).argmax(dim=1)
#         model.set_class_index(pred_class)
#
#         attr = permutation_sample_serial(model.forward_m, x, reference, batch_size=4096, antithetical=True)
#
#         shapley_value_buf.append(attr)
#         shapley_rank_buf.append(attr.argsort(dim=1))
#
#         # for idx in range(5):
#         #     attr = permutation_sample_serial(model.forward_m, x, reference, batch_size=4096, antithetical=True)
#         #     print(attr)
#         #     shapley_value_buf.append(attr)
#         #     shapley_rank_buf.append(attr.argsort(axis=1))
#         #     print(idx)
#         # shapley_value_buf = torch.cat(shapley_value_buf, dim=0)
#         # shapley_rank_buf = torch.cat(shapley_rank_buf, dim=0)
#         #
#         # # print(shapley_value_buf.std(dim=0)/shapley_value_buf.mean(dim=0))
#         # print(shapley_value_buf.std(dim=0))
#         #
#         # break
#
#         print(index, "/", len(data_loader))
#         # print(attr)
#         # if index == 10:
#         #     break
#
#     shapley_value_buf = torch.cat(shapley_value_buf, dim=0)
#     shapley_rank_buf = torch.cat(shapley_rank_buf, dim=0)
#
#     return shapley_value_buf, shapley_rank_buf

# # Kernal SHAP
# import shap
# def generate_shapley_value(model, data_loader, reference):
#     # model.eval()
#     # val_acc, _ = validate(model, data_loader, None, 0)
#     # print("Testing ACC: {}".format(val_acc))
#
#     # print(reference)
#     reference = reference.unsqueeze(dim=0).numpy()
#
#     shapley_value_buf = []
#     shapley_rank_buf = []
#     for index, (_, y, x) in enumerate(data_loader):
#
#         pred_class = model.forward(x).argmax(dim=1)
#         model.set_class_index(pred_class)
#
#         x = x[0].numpy()
#         print(x.shape)
#         print(reference.shape)
#
#         for idx in range(5):
#             explainer = shap.KernelExplainer(model.forward_m_np, reference)
#             attr = explainer.shap_values(x, nsamples=16384)[0]
#             shapley_value_buf.append(attr.reshape(1, -1))
#             shapley_rank_buf.append(attr.reshape(1, -1).argsort(axis=1))
#
#             print(attr.reshape(1, -1))
#             print(idx)
#         shapley_value_buf = np.concatenate(shapley_value_buf, axis=0)
#         shapley_rank_buf = np.concatenate(shapley_rank_buf, axis=0)
#
#         # print(shapley_value_buf.std(axis=0)/shapley_value_buf.mean(axis=0))
#         print(shapley_value_buf.std(axis=0))
#
#         print(index)
#         # print(attr)
#         # if index == 10:
#         #     break
#
#         break
#
#     shapley_value_buf = torch.cat(shapley_value_buf, dim=0)
#     shapley_rank_buf = torch.cat(shapley_rank_buf, dim=0)
#
#     return shapley_value_buf, shapley_rank_buf

# # KS + Pair Sampling
# def generate_shapley_value(model, data_loader, reference):
#     # model.eval()
#     # val_acc, _ = validate(model, data_loader, None, 0)
#     # print("Testing ACC: {}".format(val_acc))
#
#     # print(reference)
#     reference = reference.unsqueeze(dim=0).numpy()
#     imputer = removal.MarginalExtension(reference, model.forward_m_np)
#
#     shapley_value_buf = []
#     shapley_rank_buf = []
#     for index, (_, y, x) in enumerate(data_loader):
#
#         pred_class = model.forward(x).argmax(dim=1)
#         model.set_class_index(pred_class)
#
#         x = x.numpy()
#         y = y.numpy()
#         # print(x.shape)
#         game = games.PredictionGame(imputer, x[0])
#
#         attr = shapley.ShapleyRegression(game, paired_sampling=True, detect_convergence=False,
#                                          n_samples=16, batch_size=4096,
#                                          bar=False)
#
#         shapley_value_buf.append(attr.values.reshape(1, -1))
#         shapley_rank_buf.append(attr.values.argsort(axis=1))
#
#
#         # for idx in range(5):
#         #
#         #     attr = shapley.ShapleyRegression(game, paired_sampling=True, detect_convergence=False,
#         #                                      n_samples=8, batch_size=4096,
#         #                                      bar=False)
#         #
#         #     shapley_value_buf.append(attr.values.reshape(1, -1))
#         #     shapley_rank_buf.append(attr.values.argsort(axis=1))
#         #
#         #     print(attr.values.reshape(1, -1))
#         #     print(idx)
#         # shapley_value_buf = np.concatenate(shapley_value_buf, axis=0)
#         # shapley_rank_buf = np.concatenate(shapley_rank_buf, axis=0)
#         #
#         # # print(shapley_value_buf.std(axis=0)/shapley_value_buf.mean(axis=0))
#         # print(shapley_value_buf.std(axis=0))
#
#         print(index)
#         # print(attr)
#         if index == 100:
#             break
#
#         # break
#
#     shapley_value_buf = torch.from_numpy(np.concatenate(shapley_value_buf, axis=0))
#     shapley_rank_buf = torch.from_numpy(np.concatenate(shapley_rank_buf, axis=0))
#
#     return shapley_value_buf, shapley_rank_buf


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


def generate_shapley_value(model, data_loader, reference):

    eff_shap_agent = Efficient_shap(model.forward_m, reference, 12)

    shapley_value_buf = []
    shapley_rank_buf = []
    for index, (_, y, x) in enumerate(data_loader):

        pred_class = model.forward(x).argmax(dim=1)
        model.set_class_index(pred_class)
        error_matrix = error_term_estimation(model.forward_m, x, reference).detach().numpy()
        # print(error_matrix)
        eff_shap_agent.feature_selection(error_matrix)

        for idx in range(5):



            attr = eff_shap_agent.forward(x)
            print(attr)
            shapley_value_buf.append(attr)
            shapley_rank_buf.append(attr.argsort(axis=1))
            print(idx)

        shapley_value_buf = torch.cat(shapley_value_buf, dim=0)
        shapley_rank_buf = torch.cat(shapley_rank_buf, dim=0)

        # print(shapley_value_buf.std(dim=0) / shapley_value_buf.mean(dim=0))
        print(shapley_value_buf.std(dim=0))

        print(index)
        # print(attr)
        # if index == 10:
        #     break

        break




if __name__ == "__main__":

    datasets_torch, cate_attrib_book, dense_feat_index, sparse_feat_index = load_data('../Gas_Dataset/gas.csv', val_size=0.2, test_size=0.2, run_num=0) #
    x_train, y_train, z_train, x_val, y_val, z_val, x_test, y_test, z_test = datasets_torch
    # print(x_train.shape)

    # print(cate_attrib_book)

    model_checkpoint_fname = "./model_gas_softplus_r_0.pth.tar"

    checkpoint = torch.load(model_checkpoint_fname)
    # print(checkpoint)
    # x_test = checkpoint["test_data_x"]
    # y_test = checkpoint["test_data_y"]
    # z_test = checkpoint["test_data_z"]
    # dense_feat_index = checkpoint["dense_feat_index"]
    # sparse_feat_index = checkpoint["sparse_feat_index"]
    # cate_attrib_book = checkpoint["cate_attrib_book"]

    model = mlp(input_dim= checkpoint["input_dim"] ,
                output_dim=checkpoint["output_dim"],
                layer_num= checkpoint["layer_num"] ,
                hidden_dim=checkpoint["hidden_dim"],
                activation=checkpoint["activation"])

    model.load_state_dict(checkpoint["state_dict"])

    model_for_shap = Model_for_shap(model, dense_feat_index, sparse_feat_index, cate_attrib_book)

    print(x_train.shape, x_val.shape, x_test.shape)

    x_train = torch.cat([x_train, x_val], dim=0)
    y_train = torch.cat([y_train, y_val], dim=0)
    z_train = torch.cat([z_train, z_val], dim=0)
    train_loader = DataLoader(TensorDataset(x_train, y_train, z_train), batch_size=1, shuffle=False, drop_last=False, pin_memory=True)
    test_loader = DataLoader(TensorDataset(x_test, y_test, z_test), batch_size=1, shuffle=False, drop_last=False, pin_memory=True)

    print(x_train.shape, y_train.shape, z_train.shape)

    reference_dense_train = x_train[:, dense_feat_index].mean(dim=0)
    # reference_sparse = -torch.ones_like(sparse_feat_index).type(torch.long) # -1 for background noise
    # reference_train = reference_dense_train.clone()

    reference_dense_test = x_test[:, dense_feat_index].mean(dim=0)
    # reference_test = torch.cat((reference_dense_test, reference_sparse), dim=0)

    checkpoint["cate_attrib_book"] = cate_attrib_book
    checkpoint["dense_feat_index"] = dense_feat_index
    checkpoint["sparse_feat_index"] = sparse_feat_index

    # shapley_value_train, shapley_rank_train = generate_shapley_value(model_for_shap, train_loader, reference_dense_train)
    #
    checkpoint["train_shapley_value"] = None # shapley_value_train
    checkpoint["train_shapley_ranking"] = None # shapley_rank_train

    shapley_value_test, shapley_rank_test = generate_shapley_value(model_for_shap, test_loader, reference_dense_test)

    checkpoint["test_shapley_value"] = shapley_value_test
    checkpoint["test_shapley_ranking"] = shapley_rank_test

    # save_checkpoint("./model_gas_softplus_KS_r_0.pth.tar", # model_checkpoint_fname,
    #                 round_index=checkpoint["round_index"],
    #                 state_dict=checkpoint["state_dict"],
    #                 layer_num =checkpoint["layer_num"],
    #                 input_dim =checkpoint["input_dim"],
    #                 hidden_dim=checkpoint["hidden_dim"],
    #                 output_dim=checkpoint["output_dim"],
    #                 activation=checkpoint["activation"],
    #                 test_data_x=checkpoint["test_data_x"][0:len(shapley_value_test)],
    #                 test_data_y=checkpoint["test_data_y"],
    #                 test_data_z=checkpoint["test_data_z"][0:len(shapley_value_test)],
    #                 reference_test=reference_dense_test,
    #                 test_shapley_value=checkpoint["test_shapley_value"],
    #                 test_shapley_ranking=checkpoint["test_shapley_ranking"],
    #                 train_data_x=x_train,
    #                 train_data_y=y_train,
    #                 train_data_z=z_train,
    #                 reference_train=reference_dense_train,
    #                 train_shapley_value=checkpoint["train_shapley_value"],
    #                 train_shapley_ranking=checkpoint["train_shapley_ranking"],
    #                 cate_attrib_book=cate_attrib_book,
    #                 dense_feat_index=dense_feat_index,
    #                 sparse_feat_index=sparse_feat_index,
    #                 )



