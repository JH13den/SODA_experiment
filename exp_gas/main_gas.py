import torch
from torch.utils.data import TensorDataset, DataLoader
import numpy as np

import sys, os

sys.path.append("./gas_model")
sys.path.append("../src")

from gas_model import mlp, Model_for_shap
from evaluation import fidelity_eval_1d, faithful_eval_1d
from algorithm import SODA
from functional import save_checkpoint
from captum.attr import KernelShap, Lime, DeepLift, IntegratedGradients, ShapleyValueSampling
from ps import Permuation_Sampling

import argparse
import time
# sys.path.append("../DeepCTR-Torch/deepctr_torch/models")


@torch.no_grad()
def exp_generation(model, data_loader, reference, device=torch.device("cpu"), args=None): # , shapley_value_gt, shapley_ranking_gt):

    total_time = 0
    attr_buf = []
    faith_buf = []
    fidelity_buf = []
    explainer = SODA(data_type="table", sample_num=args.sample_num, device=device)

    for index, (_, _, x) in enumerate(data_loader):

        # if index != 2:
        #     continue

        x = x.to(device)
        t0 = time.time()
        attr, _, _ = explainer.explain(model, x, reference)
        total_time += time.time() - t0

        faith = 0 # faithful_eval_1d(model, x, reference, attr, device)
        _, _, _, fidelity = fidelity_eval_1d(model, x, reference, attr, device)

        attr_buf.append(attr)
        faith_buf.append(faith)
        fidelity_buf.append(fidelity)

        faith_mean = 0 # torch.tensor(faith_buf, device=device).mean(dim=0)
        # fidelity_mean = torch.cat(fidelity_buf, dim=0).mean()

        fidelity = fidelity - fidelity.min(dim=1)[0].unsqueeze(dim=1)
        fidelity_mean = fidelity.mean(dim=0)[:fidelity.shape[1] // 2].mean()

        print("Index: {}, Faith: {}, Fidelity: {}".format(index, faith_mean, fidelity_mean))

    attr_buf = torch.cat(attr_buf, dim=0)
    fidelity_buf = torch.cat(fidelity_buf, dim=0)

    if args.save:

        save_checkpoint_name = "./results/" + "GAS_" + args.alg + "_s_" + str(args.sample_num) + ".pth.tar"

        save_checkpoint(save_checkpoint_name,
                        round_index=checkpoint["round_index"],
                        shapley_value_gt=None,
                        shapley_ranking_gt=None,
                        attr=attr_buf.to(torch.device("cpu")),
                        sample_num=args.sample_num,
                        faith=fidelity_buf.to(torch.device("cpu")),
                        fidelity=fidelity_buf.to(torch.device("cpu")),
                        total_time=total_time/args.N,
                        )

    return attr_buf, faith_mean, fidelity_buf, total_time


@torch.no_grad()
def exp_generation_baseline(model, data_loader, reference, device=torch.device("cpu"), args=None): # , shapley_value_gt, shapley_ranking_gt):

    total_time = 0

    if args.alg == "KS":
        explainer = KernelShap(model)

    elif args.alg == "LIME":
        explainer = Lime(model)

    elif args.alg == "PS":
        explainer = ShapleyValueSampling(model) # sample_num=args.sample_num, device=device)

    elif args.alg == "DeepLift":
        explainer = DeepLift(model)

    elif args.alg == "ig":
        explainer = IntegratedGradients(model)

    else:
        return


    attr_buf = []
    faith_buf = []
    fidelity_buf = []

    for index, (_, _, x) in enumerate(data_loader):

        # if index != 2:
        #     continue

        x = x.to(device)
        label = model(x).argmax(dim=1)

        if device != torch.device("cpu"):
            torch.cuda.synchronize()

        t0 = time.time()

        if args.alg == "KS":
            attr = explainer.attribute(x, target=label, n_samples=args.sample_num)

        elif args.alg == "LIME":
            attr = explainer.attribute(x, target=label, n_samples=args.sample_num)

        elif args.alg == "PS":
            attr = explainer.attribute(x, target=label, n_samples=args.sample_num) # (model, x, reference)

        elif args.alg == "DeepLift":
            attr = explainer.attribute(x, target=label, baselines=0)
            attr = attr.type(torch.float32)

        if args.alg == "ig":

            attr = explainer.attribute(x, target=label, baselines=reference.unsqueeze(dim=0), n_steps=args.sample_num)
            attr = attr.type(torch.float32)
            # print(attr)
            # heatmap = heatmap.mean(dim=1)
            # heatmap_max = heatmap.max(dim=-1)[0].max(dim=-1)[0].reshape(-1, 1, 1)
            # heatmap_min = heatmap.min(dim=-1)[0].min(dim=-1)[0].reshape(-1, 1, 1)
            # heatmap_norm = (heatmap - heatmap_min) / (heatmap_max - heatmap_min)

        if device != torch.device("cpu"):
            torch.cuda.synchronize()

        total_time += time.time() - t0

        faith = 0 # faithful_eval_1d(model, x, reference, attr, device)
        _, _, _, fidelity = fidelity_eval_1d(model, x, reference, attr, device)

        attr_buf.append(attr)
        faith_buf.append(faith)
        fidelity_buf.append(fidelity)

        faith_mean = 0 # torch.tensor(faith_buf, device=device).mean(dim=0)
        # fidelity_mean = torch.cat(fidelity_buf, dim=0).mean() # dim=0)
        fidelity_mean = torch.cat(fidelity_buf, dim=0)[:, 31].mean() # dim=0)

        print("Index: {}, Time: {}, Fidelity: {}".format(index, total_time, fidelity_mean))

    attr_buf = torch.cat(attr_buf, dim=0)
    fidelity_buf = torch.cat(fidelity_buf, dim=0)

    if args.save:

        save_checkpoint_name = "./results/" + "GAS_" + args.alg + "_s_" + str(args.sample_num) + ".pth.tar"

        save_checkpoint(save_checkpoint_name,
                        round_index=checkpoint["round_index"],
                        shapley_value_gt=None,
                        shapley_ranking_gt=None,
                        attr=attr_buf.to(torch.device("cpu")),
                        sample_num=args.sample_num,
                        faith=fidelity_buf.to(torch.device("cpu")),
                        fidelity=fidelity_buf.to(torch.device("cpu")),
                        total_time=total_time/args.N,
                        )

    return attr_buf, faith_mean, fidelity_buf, total_time




parser = argparse.ArgumentParser()
parser.add_argument("--sample_num", type=int, help="number of samples", default=32) # for good shapley value ranking
parser.add_argument("--batch_size", type=int, help="mini-batch size", default=128) # for good shapley value ranking
parser.add_argument("--gpu", type=int, help="gpu id", default=None) # for good shapley value ranking
parser.add_argument("--save", action='store_true', help="save estimated shapley value.")
parser.add_argument("--alg", type=str, default="DeepLift")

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
    # model_for_shap = Model_for_shap(model, dense_feat_index, sparse_feat_index, cate_attrib_book)

    x_test = checkpoint["test_data_x"]
    y_test = checkpoint["test_data_y"]
    z_test = checkpoint["test_data_z"]
    shapley_value_gt = checkpoint["test_shapley_value"]
    shapley_ranking_gt = checkpoint["test_shapley_ranking"]
    reference = checkpoint["reference_test"].to(args.device)

    N = z_test.shape[0]
    args.N = N
    # data_loader = DataLoader(TensorDataset(x_test[0:N], y_test[0:N], z_test[0:N], shapley_value_gt, shapley_ranking_gt[0:N]), batch_size=args.batch_size, shuffle=False, drop_last=False, pin_memory=True)
    data_loader = DataLoader(TensorDataset(x_test, y_test, z_test), batch_size=args.batch_size, shuffle=False, drop_last=False, pin_memory=True)
    # print(x_test[:, 0:5])
    # print(z_test[:, 0:5])

    if args.alg == "soda":
        attr, faith, fidelity, total_time = exp_generation(model, data_loader, reference, device=args.device, args=args) #, shapley_value_gt, shapley_ranking_gt)

    else:
        exp_generation_baseline(model, data_loader, reference, device=args.device, args=args)

    # save_checkpoint_name = "../results/permutation_" + "att_"*args.antithetical + "gas_" + model.activation_str.split(".")[-1] + "_s_" + str(args.sample_num) + "_KS_r_" + str(checkpoint["round_index"]) + ".pth.tar"


