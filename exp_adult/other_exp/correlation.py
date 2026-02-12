import torch
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import matplotlib.pyplot as plt
import sys, os

sys.path.append("../adult_model")
sys.path.append("../../src")

from adult_model import mlp, Model_for_shap
from algorithm_ablation import SODA

import argparse
import time
# sys.path.append("../DeepCTR-Torch/deepctr_torch/models")


@torch.no_grad()
def exp_generation(model, data_loader, reference, device=torch.device("cpu"), args=None): # , shapley_value_gt, shapley_ranking_gt):

    args.sample_num = 1024
    args.batch_size = 128 # 512
    feature_index = 6
    sample_num = args.sample_num//4
    print(model.sparse_feature_index)
    # feature_index_buf = torch.cat([model.dense_feature_index, model.sparse_feature_index], dim=0)
    feature_index_buf = [1,3,4,5,6,8,10,11]

    total_time = 0
    pho_buf = []
    MSE_buf = []
    explainer = SODA(data_type="table", sample_num=args.sample_num, device=device, feature_index=feature_index)

    for index, (_, _, x, sh_gt, _) in enumerate(data_loader):

        if index == 0:

            x = x.repeat((args.batch_size, 1)).to(device)
            sh_gt = sh_gt.to(device)


            for idx, feature_index in enumerate(feature_index_buf):

                attr, _, group_sv = explainer.explain(model, x, reference)

                group_sv_mean = group_sv.mean(dim=1).unsqueeze(dim=1)
                gpsv1 = group_sv[:, :sample_num]
                gpsv2 = group_sv[:, sample_num:]
                pho = torch.mean((gpsv1 - group_sv_mean) * (gpsv2 - group_sv_mean), dim=1) + group_sv.var(dim=1)
                print(gpsv1.shape)
                group_sv_avg = (gpsv1 + gpsv2)/2
                group_sv_variance = group_sv_avg.var(dim=1) # .reshape((args.batch_size, 16, sample_num//16)).mean(dim=1).var(dim=1)

                MSE_sum = torch.square(group_sv_avg - sh_gt[:, [feature_index]]).sum(dim=1) # torch.sqrt(torch.square(attr - sh_gt).sum(dim=1))  # .mean(axis=0)  # #
                plt.plot(pho, MSE_sum, linewidth=0, marker=".", alpha=1, label=("Feature "+str(int(idx+1))))

                pho_buf.append(pho.unsqueeze(dim=0))
                MSE_buf.append(MSE_sum.unsqueeze(dim=0))

            # pho_buf = torch.cat(pho_buf, dim=0)
            # MSE_buf = torch.cat(MSE_buf, dim=0)
            # pho_mean = pho_buf.mean(dim=0)
            # MSE_mean = MSE_buf.mean(dim=0)
            plt.xticks(fontsize=20)
            plt.yticks(fontsize=20)
            plt.xlim([0.5, 1])
            plt.ylim([65, 110])
            plt.xlabel(r"$\rho + \sigma^2$", fontsize=20)
            plt.ylabel("Square Error", fontsize=20)
            plt.legend(loc='best', fontsize=20, ncol=1, frameon=True)
            plt.grid()
            # plt.gca().yaxis.set_major_formatter(mtick.FormatStrFormatter('%.0f'))

            plt.subplots_adjust(left=0.15, bottom=0.15, top=0.98, right=0.96, wspace=0.01)  # (left=0.125, bottom=0.155, top=0.965, right=0.97, wspace=0.01)
            plt.savefig("../figure/error_vs_rho.pdf")
            # plt.show()


            plt.show()
            # plt.close()
            # print(pho_buf)


            break



    return attr_buf, MMSE, total_time



parser = argparse.ArgumentParser()
parser.add_argument("--sample_num", type=int, help="number of samples", default=512) # for good shapley value ranking
parser.add_argument("--batch_size", type=int, help="mini-batch size", default=2) # for good shapley value ranking
parser.add_argument("--gpu", type=int, help="gpu id", default=None) # for good shapley value ranking
parser.add_argument("--save", action='store_true', help="save estimated shapley value.")
parser.add_argument("--alg", type=str, default="soda")

args = parser.parse_args()


if __name__ == "__main__":

    args.device = torch.device("cuda:" + str(args.gpu)) if args.gpu is not None else torch.device("cpu")
    checkpoint = torch.load("../adult_model/model_adult_m_1_r_0.pth.tar")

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
    model_for_shap = Model_for_shap(model, dense_feat_index, sparse_feat_index, cate_attrib_book, args.device)

    x_test = checkpoint["test_data_x"]
    y_test = checkpoint["test_data_y"]
    z_test = checkpoint["test_data_z"]
    shapley_value_gt = checkpoint["test_shapley_value"]
    shapley_ranking_gt = checkpoint["test_shapley_ranking"]
    reference = checkpoint["reference_test"].to(args.device)

    N = shapley_value_gt.shape[0]
    args.N = N
    data_loader = DataLoader(TensorDataset(x_test, y_test, z_test, shapley_value_gt, shapley_ranking_gt), batch_size=1, shuffle=False, drop_last=False, pin_memory=True)
    # data_loader = DataLoader(TensorDataset(x_test, y_test, z_test), batch_size=args.batch_size, shuffle=False, drop_last=False, pin_memory=True)
    # print(x_test[:, 0:5])
    # print(z_test[:, 0:5])

    attr, MMSE, total_time = exp_generation(model_for_shap, data_loader, reference, device=args.device, args=args) #, shapley_value_gt, shapley_ranking_gt)


    # save_checkpoint_name = "../results/permutation_" + "att_"*args.antithetical + "gas_" + model.activation_str.split(".")[-1] + "_s_" + str(args.sample_num) + "_KS_r_" + str(checkpoint["round_index"]) + ".pth.tar"


