
import torch
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.ticker as mtick

import sys, time
sys.path.append("../src")


checkpoint_buf = {

    "SODA":[
        "../results/imageNet_resnet50_soda_s_16/eval_result.pth.tar",
        "../results/imageNet_resnet50_soda_s_32/eval_result.pth.tar",
        "../results/imageNet_resnet50_soda_s_64/eval_result.pth.tar",
        "../results/imageNet_resnet50_soda_s_128/eval_result.pth.tar",
        "../results/imageNet_resnet50_soda_s_256/eval_result.pth.tar",
        "../results/imageNet_resnet50_soda_s_512/eval_result.pth.tar",
    ],

    "w/o RC":[
        "../results/imageNet_resnet50_soda_ablation_s_16/eval_result.pth.tar",
        "../results/imageNet_resnet50_soda_ablation_s_32/eval_result.pth.tar",
        "../results/imageNet_resnet50_soda_ablation_s_64/eval_result.pth.tar",
        "../results/imageNet_resnet50_soda_ablation_s_128/eval_result.pth.tar",
        "../results/imageNet_resnet50_soda_ablation_s_256/eval_result.pth.tar",
        "../results/imageNet_resnet50_soda_ablation_s_512/eval_result.pth.tar",
    ],

    "Random":[
        "../results/imageNet_resnet50_rand_s_16/eval_result.pth.tar",
        "../results/imageNet_resnet50_rand_s_32/eval_result.pth.tar",
        "../results/imageNet_resnet50_rand_s_64/eval_result.pth.tar",
        "../results/imageNet_resnet50_rand_s_128/eval_result.pth.tar",
        "../results/imageNet_resnet50_rand_s_256/eval_result.pth.tar",
        "../results/imageNet_resnet50_rand_s_512/eval_result.pth.tar",
    ],

}


algorithm_buf = ["SODA", "w/o RC", "Random"] #
marker_buf = ['^', '>', '<', 'v', 's', 'o', 'p', 'h']
color_buf = ["blue", "magenta", "green", "red", "black", "red", "#a87900", "#5d1451"]

bar_width = 1
sample_num_buf = ["16", "32", "64", "128", "256", "512"] #

@torch.no_grad()
def main():
    # checkpoint = torch.load("../results/imageNet_resnet50_s_512/eval_result.pth.tar")
    # checkpoint = torch.load("../results/imageNet_resnet50_soda_s_128/eval_result.pth.tar")
    # checkpoint = torch.load("../results/imageNet_resnet50_ig_s_64/eval_result.pth.tar")
    # checkpoint = torch.load("../results/imageNet_resnet50_ig_s_128/eval_result.pth.tar")
    for alg_index, alg in enumerate(algorithm_buf):

        fname_buf = checkpoint_buf[alg]
        # fname_buf = checkpoint_buf_softmax[alg]
        fidelity_buf = []

        for checkpoint_index, checkpoint_fname in enumerate(fname_buf):


            checkpoint = torch.load(checkpoint_fname)
            fidelity_vs_perturb = checkpoint["fidelity_vs_perturb"]
            # mask_ratio = checkpoint["mask_ratio"]
            # print(fidelity_vs_perturb.shape)
            # print(mask_ratio.shape)

            fidelity_mean = (fidelity_vs_perturb[:len(fidelity_vs_perturb)//2] - fidelity_vs_perturb.min()).mean()

            fidelity_buf.append(fidelity_mean)

        soda_axis = np.arange(len(fidelity_buf)) * 8 * bar_width + bar_width * (alg_index + 1)

        plt.bar(soda_axis, fidelity_buf, width=bar_width, color=color_buf[alg_index], label=algorithm_buf[alg_index])

    plt.xticks(soda_axis - 2 * bar_width, sample_num_buf, fontsize=15)
    plt.yticks(fontsize=15)

    plt.ylim([0, 16])
    plt.xlabel("Sample #", fontsize=15)
    plt.ylabel(r"$\Delta$ Fidelity", fontsize=15)
    plt.legend(loc='upper left', fontsize=15, ncol=3)
    plt.grid(axis='y')

    plt.subplots_adjust(left=0.11, bottom=0.11, top=0.98, right=0.98, wspace=0.01) # (left=0.125, bottom=0.155, top=0.965, right=0.97, wspace=0.01)
    plt.savefig("../figure/ablation_ImageNet.pdf")
    # plt.show()
    plt.close()




if __name__ == "__main__":

    with torch.no_grad():
        main()


