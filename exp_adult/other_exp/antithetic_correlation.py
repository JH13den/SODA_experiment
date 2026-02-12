import torch
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import matplotlib.pyplot as plt
import sys, os

sys.path.append("../adult_model")
sys.path.append("../../src")

from adult_model import mlp, Model_for_shap
from algorithm_antithetic import SODA

import argparse
import time
# sys.path.append("../DeepCTR-Torch/deepctr_torch/models")


@torch.no_grad()
def exp_generation(model, data_loader, reference, device=torch.device("cpu"), args=None): # , shapley_value_gt, shapley_ranking_gt):

    # args.sample_num = 1024
    feature_index = 0
    sample_num1 = 256
    args.sample_num = sample_num1 * 4

    sample_num2_buf = [4, 8, 16, 32, 64]

    print(model.sparse_feature_index)
    # feature_index_buf = torch.cat([model.dense_feature_index, model.sparse_feature_index], dim=0)
    feature_index_buf = [1,3,4,5,6,8,10,11]

    total_time = 0
    pho_buf = []
    pho_antithetic_buf = []

    for index, (_, _, x, sh_gt, _) in enumerate(data_loader):

        if index == 0:

            explainer = SODA(data_type="table", sample_num=args.sample_num, device=device, feature_index=feature_index)
            explainer_antithetic = SODA(data_type="table", sample_num=args.sample_num, device=device, feature_index=feature_index, antithetic=True)

            for sample_num2 in sample_num2_buf:


                args.batch_size = sample_num2 # * 2  # 512
                x_batch = x.repeat((args.batch_size, 1)).to(device)

                attr, _, group_sv = explainer.explain(model, x_batch, reference)

                group_sv_mean = group_sv.mean() # .unsqueeze(dim=1)
                group_sv = group_sv.mean(dim=0) # .unsqueeze(dim=1)
                gpsv1 = group_sv[:sample_num1]
                gpsv2 = group_sv[sample_num1:]
                # print(gpsv1.shape)
                # print(gpsv2.shape)

                pho = torch.mean((gpsv1 - group_sv_mean) * (gpsv2 - group_sv_mean), dim=0) + group_sv.var()

                attr, _, group_sv = explainer_antithetic.explain(model, x_batch, reference)

                group_sv_mean = group_sv.mean()  # .unsqueeze(dim=1)
                group_sv = group_sv.mean(dim=0)  # .unsqueeze(dim=1)
                gpsv1 = group_sv[:sample_num1]
                gpsv2 = group_sv[sample_num1:]
                # print(gpsv1.shape)
                # print(gpsv2.shape)

                pho_antithetic = torch.mean((gpsv1 - group_sv_mean) * (gpsv2 - group_sv_mean), dim=0) + group_sv.var()

                pho_buf.append(pho)
                pho_antithetic_buf.append(pho_antithetic)
                print(pho, pho_antithetic)

            pho_buf = torch.cat(pho_buf, dim=0).numpy() # + 1e-3
            pho_antithetic_buf = torch.cat(pho_antithetic_buf, dim=0).numpy() # + 1e-3

            bar_width = 0.2
            plt.bar(np.log2(np.array(sample_num2_buf)), pho_buf, width=bar_width, color="blue", label="Vanilla")
            plt.bar(np.log2(np.array(sample_num2_buf)) + bar_width, pho_antithetic_buf + 1e-3, width=bar_width, color="red", label="Antithetic")

            for ii, x in enumerate(np.log2(np.array(sample_num2_buf))):
                y = pho_buf[ii]
                y_str = str(round(y, 2))
                plt.text(x-0.2, y+0.005, y_str, fontsize=20)

                y2 = pho_antithetic_buf[ii]
                y_str2 = ("%.1e" % y2)[:1] + (r"$e^{%d}$" % (np.log10(y2)-1))
                plt.text(x + bar_width - 0.1, y2 + 0.003, y_str2, fontsize=20)
            #
            # plt.plot(np.log2(np.array(sample_num2_buf)), pho_buf, linewidth=2, color="blue", label="Vanilla")
            # plt.plot(np.log2(np.array(sample_num2_buf)), pho_antithetic_buf, linewidth=2, color="red", label="Antithetic")

            plt.xticks(fontsize=20)
            plt.xticks(np.log2(np.array(sample_num2_buf)), [(r"$2^{%s}$" % str(int(np.log2(x)))) for x in np.array(sample_num2_buf)], fontsize=15)

            plt.yticks(fontsize=20)
            plt.xlim([1.5, 7])
            plt.ylim([0, pho_buf[0] + 0.02])
            plt.xlabel(r"Sampling #", fontsize=20)
            plt.ylabel(r"$\rho + \sigma^2$", fontsize=20)
            plt.legend(loc='best', fontsize=20, ncol=1, frameon=True)
            plt.grid(axis="y")
            # # plt.gca().yaxis.set_major_formatter(mtick.FormatStrFormatter('%.0f'))
            #
            plt.subplots_adjust(left=0.175, bottom=0.13, top=0.98, right=0.98, wspace=0.01)  # (left=0.125, bottom=0.155, top=0.965, right=0.97, wspace=0.01)
            plt.savefig("../figure/vanilla_vs_antithetic.pdf")
            plt.show()
            #
            #
            # plt.show()
            # # plt.close()
            # # print(pho_buf)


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


