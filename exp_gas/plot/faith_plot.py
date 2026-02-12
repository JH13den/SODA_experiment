import torch
from torch.utils.data import TensorDataset, DataLoader
import numpy as np

import sys, os

sys.path.append("../gas_model")
sys.path.append("../../src")

from gas_model import mlp, Model_for_shap
from evaluation import fidelity_eval_1d, faithful_eval_1d
import matplotlib.pyplot as plt
import seaborn as sns

import argparse
import time
# sys.path.append("../DeepCTR-Torch/deepctr_torch/models")

checkpoint_attr = {
    "GA":[
        "../results/ga_s_128.pth.tar",
        "../results/ga_s_256.pth.tar",
        "../results/ga_s_512.pth.tar",
        "../results/ga_s_1024.pth.tar",
        "../results/ga_s_2048.pth.tar",
    ],
    "KS":[
        "../results/ks_s_128.pth.tar",
        "../results/ks_s_256.pth.tar",
        "../results/ks_s_512.pth.tar",
        "../results/ks_s_1024.pth.tar",
        "../results/ks_s_2048.pth.tar",
    ],
    "SHEAR":[
        "../results/shear_s_256.pth.tar",
        "../results/shear_s_512.pth.tar",
        "../results/shear_s_1024.pth.tar",
        "../results/shear_s_2048.pth.tar",
    ],
}


checkpoint = torch.load("../gas_model/model_gas_softplus_r_0.pth.tar")

model = mlp(input_dim=checkpoint["input_dim"],
            output_dim=checkpoint["output_dim"],
            layer_num=checkpoint["layer_num"],
            hidden_dim=checkpoint["hidden_dim"],
            activation=checkpoint["activation"])

model.load_state_dict(checkpoint["state_dict"])

x_test = checkpoint["test_data_x"]
y_test = checkpoint["test_data_y"]
z_test = checkpoint["test_data_z"]
shapley_value_gt = checkpoint["test_shapley_value"]
shapley_ranking_gt = checkpoint["test_shapley_ranking"]
reference = checkpoint["reference_test"]
N = shapley_value_gt.shape[0]

algorithm_buf = ["GA", "SHEAR", "KS"]
marker_buf = ['^', '>', '<', 'v', 's', 'o', 'p', 'h']
color_buf = ["blue", "orange", "black", "magenta", "green", "red", "#5d1451", "#a87900"] #

for alg_index, alg in enumerate(algorithm_buf):

    print(alg)
    # print(checkpoint_attr)
    fname_buf = checkpoint_attr[alg]
    faith_buf = []
    fidelity_buf = []
    n_sample_buf = np.zeros((len(fname_buf)))

    for checkpoint_attr_index, checkpoint_attr_fname in enumerate(fname_buf):

        x_buf = []
        x_attr_buf = []
        logit_buf = []
        checkpoint_alg_attr = torch.load(checkpoint_attr_fname)
        attr = checkpoint_alg_attr["attr"]
        n_sample = checkpoint_alg_attr["sample_num"]
        data_loader = DataLoader(TensorDataset(x_test[0:N], attr),
                                 batch_size=256, shuffle=False, drop_last=False, pin_memory=True)

        for index, (x, x_attr) in enumerate(data_loader):
            # if index != 2:
            #     continue

            x_buf.append(x)
            x_attr_buf.append(x_attr)
            _, perturb_ratio, _, logit = fidelity_eval_1d(model, x, reference, x_attr)

            logit_buf.append(logit)

        x_buf = torch.cat(x_buf, dim=0)
        x_attr_buf = torch.cat(x_attr_buf, dim=0)
        faith = faithful_eval_1d(model, x_buf, reference, x_attr_buf)
        fidelity = torch.cat(logit_buf, dim=0).mean()

        faith_buf.append(faith)
        fidelity_buf.append(fidelity)
        n_sample_buf[checkpoint_attr_index] = n_sample

    print("Faith:", faith_buf)
    print("Fidelity:", fidelity_buf)

    plt.figure(1)
    sns.tsplot(time=np.log2(n_sample_buf), data=faith_buf,
               marker=marker_buf[alg_index],
               condition=algorithm_buf[alg_index],
               linewidth=0.5, markersize=8,
               color=color_buf[alg_index],
               ci=[50],
               )

    plt.figure(2)
    sns.tsplot(time=np.log2(n_sample_buf), data=fidelity_buf,
               marker=marker_buf[alg_index],
               condition=algorithm_buf[alg_index],
               linewidth=0.5, markersize=8,
               color=color_buf[alg_index],
               ci=[50],
               )

plt.figure(1)
plt.xlabel("Eval. number", fontsize=18)
plt.ylabel("Faithfulness", fontsize=18)
plt.legend(loc="best", fontsize=18, frameon=True)

plt.xticks(np.log2(n_sample_buf), ["$2^{}$".format(int(x)) for x in np.log2(n_sample_buf)], fontsize=18)
plt.yticks(fontsize=18)
plt.ylim([0, 1])
plt.grid()
plt.subplots_adjust(left=0.18, bottom=0.13, top=0.99, right=0.99, wspace=0.01)
plt.savefig("../figure/faithful.png")

plt.figure(2)
plt.xlabel("Eval. number", fontsize=18)
plt.ylabel("Fidelity", fontsize=18)
plt.legend(loc="best", fontsize=18, frameon=True)

plt.xticks(np.log2(n_sample_buf), ["$2^{}$".format(int(x)) for x in np.log2(n_sample_buf)], fontsize=18)
plt.yticks(fontsize=18)
# plt.ylim([-1.7, 3.3])
plt.grid()
plt.subplots_adjust(left=0.18, bottom=0.13, top=0.99, right=0.99, wspace=0.01)
plt.savefig("../figure/fidelity.png")
plt.show()



    # plt.plot(np.log2(n_sample_buf), faith_buf)
    # plt.show()
    # plt.plot(np.log2(n_sample_buf), fidelity_buf)
    # plt.show()


