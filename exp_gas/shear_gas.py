import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from torch import autograd

import numpy as np
import math
import sys, os

import argparse
import time

sys.path.append("./gas_model")
sys.path.append("../src")

from eff_shap_utils import Efficient_shap
from gas_model import mlp, Model_for_shap
from evaluation import fidelity_eval_1d, faithful_eval_1d
from algorithm import Algorithmname
from functional import save_checkpoint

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
def exp_generation(model, data_loader, reference, device=torch.device("cpu"), args=None): # , shapley_value_gt, shapley_ranking_gt):

    total_time = 0
    attr_buf = []
    faith_buf = []
    fidelity_buf = []
    topK = int(math.log2(args.sample_num//reference.shape[0])) - 1
    explainer = Efficient_shap(model.forward_m, reference, topK, antithetical=False)

    for index, (_, _, x, sh_gt, rk_gt) in enumerate(data_loader):

        # if index != 2:
        #     continue

        # x = x.to(device)

        model.set_class_index(model(x).argmax(dim=1))
        t0 = time.time()

        error_matrix = error_term_estimation(model.forward_m, x, reference).detach().numpy()
        explainer.feature_selection(error_matrix)
        attr = explainer.forward(x)
        total_time += time.time() - t0

        faith = faithful_eval_1d(model, x, reference, attr, device)
        _, _, fidelity, _ = fidelity_eval_1d(model, x, reference, attr, device)

        attr_buf.append(attr)
        faith_buf.append(faith)
        fidelity_buf.append(fidelity)

        faith_mean = torch.tensor(faith_buf, device=device).mean(dim=0)
        fidelity_mean = torch.cat(fidelity_buf, dim=0).mean(dim=0)

        print("Index: {}, Faith: {}, Fidelity: {}".format(index, faith_mean, fidelity_mean))

    attr_buf = torch.cat(attr_buf, dim=0)
    fidelity_buf = torch.cat(fidelity_buf, dim=0)

    return attr_buf, faith_mean, fidelity_buf, total_time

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
parser.add_argument("--sample_num", type=int, help="number of samples", default=512) # for good shapley value ranking
# parser.add_argument("--batch_size", type=int, help="mini-batch size", default=2) # for good shapley value ranking
parser.add_argument("--gpu", type=int, help="gpu id", default=None) # for good shapley value ranking
parser.add_argument("--save", action='store_true', help="save estimated shapley value.")
args = parser.parse_args()


if __name__ == "__main__":

    args.device = torch.device("cuda:" + str(args.gpu)) if args.gpu is not None else torch.device("cpu")
    checkpoint = torch.load("./gas_model/model_gas_softplus_r_0.pth.tar")

    dense_feat_index  = checkpoint["dense_feat_index"]
    sparse_feat_index = checkpoint["sparse_feat_index"]
    cate_attrib_book  = checkpoint["cate_attrib_book"]

    model = mlp(input_dim=checkpoint["input_dim"],
                output_dim=checkpoint["output_dim"],
                layer_num=checkpoint["layer_num"],
                hidden_dim=checkpoint["hidden_dim"],
                activation=checkpoint["activation"])

    model.load_state_dict(checkpoint["state_dict"])
    model = model.to(args.device)
    model_for_shap = Model_for_shap(model, dense_feat_index, sparse_feat_index, cate_attrib_book)

    x_test = checkpoint["test_data_x"]
    y_test = checkpoint["test_data_y"]
    z_test = checkpoint["test_data_z"]
    shapley_value_gt = checkpoint["test_shapley_value"]
    shapley_ranking_gt = checkpoint["test_shapley_ranking"]
    reference = checkpoint["reference_test"].to(args.device)

    N = shapley_value_gt.shape[0]
    data_loader = DataLoader(TensorDataset(x_test[0:N], y_test[0:N], z_test[0:N], shapley_value_gt, shapley_ranking_gt[0:N]), batch_size=1, shuffle=False, drop_last=False, pin_memory=True)
    # data_loader = DataLoader(TensorDataset(x_test, y_test, z_test, shapley_value_gt, shapley_ranking_gt), batch_size=1, shuffle=False, drop_last=False, pin_memory=True)
    # print(x_test[:, 0:5])
    # print(z_test[:, 0:5])

    attr, faith, fidelity, total_time = exp_generation(model_for_shap, data_loader, reference, device=args.device, args=args) #, shapley_value_gt, shapley_ranking_gt)
    # save_checkpoint_name = "../results/permutation_" + "att_"*args.antithetical + "gas_" + model.activation_str.split(".")[-1] + "_s_" + str(args.sample_num) + "_KS_r_" + str(checkpoint["round_index"]) + ".pth.tar"

    if args.save:

        save_checkpoint_name = "./results/shear_s_" + str(args.sample_num) + ".pth.tar"

        save_checkpoint(save_checkpoint_name,
                        round_index=checkpoint["round_index"],
                        shapley_value_gt=shapley_value_gt,
                        shapley_ranking_gt=shapley_ranking_gt,
                        attr=attr.to(torch.device("cpu")),
                        sample_num=args.sample_num,
                        faith=faith.to(torch.device("cpu")),
                        fidelity=fidelity.to(torch.device("cpu")),
                        total_time=total_time,
                        )
