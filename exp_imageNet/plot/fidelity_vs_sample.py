
import torch
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.ticker as mtick

import sys, time
sys.path.append("../src")


checkpoint_buf = {

    "SODA":[
        "../results/imageNet_resnet50_soda_s_64/eval_result.pth.tar",
        "../results/imageNet_resnet50_soda_s_128/eval_result.pth.tar",
        "../results/imageNet_resnet50_soda_s_256/eval_result.pth.tar",
        "../results/imageNet_resnet50_soda_s_512/eval_result.pth.tar",
    ],

    "IG":[
        "../results/imageNet_resnet50_ig_s_64/eval_result.pth.tar",
        "../results/imageNet_resnet50_ig_s_128/eval_result.pth.tar",
        "../results/imageNet_resnet50_ig_s_256/eval_result.pth.tar",
        "../results/imageNet_resnet50_ig_s_512/eval_result.pth.tar",
    ],

    "RISE":[
        "../results/imageNet_resnet50_rise_s_64/eval_result.pth.tar",
        "../results/imageNet_resnet50_rise_s_128/eval_result.pth.tar",
        "../results/imageNet_resnet50_rise_s_256/eval_result.pth.tar",
        "../results/imageNet_resnet50_rise_s_512/eval_result.pth.tar",
    ],

    "GradCAM":[
        "../results/imageNet_resnet50_gradcam_s_512/eval_result.pth.tar",
        "../results/imageNet_resnet50_gradcam_s_512/eval_result.pth.tar",
        "../results/imageNet_resnet50_gradcam_s_512/eval_result.pth.tar",
        "../results/imageNet_resnet50_gradcam_s_512/eval_result.pth.tar",
    ],

}

throughput_checkpoint_buf = {

    "SODA":{
        "fidelity": [
            "../results/imageNet_resnet50_soda_s_64/eval_result.pth.tar",
            "../results/imageNet_resnet50_soda_s_128/eval_result.pth.tar",
            "../results/imageNet_resnet50_soda_s_256/eval_result.pth.tar",
            "../results/imageNet_resnet50_soda_s_512/eval_result.pth.tar",
        ],
        "throughput": [
            "../results/imageNet_resnet50_soda_s_64/eval_throughput.pth.tar",
            "../results/imageNet_resnet50_soda_s_128/eval_throughput.pth.tar",
            "../results/imageNet_resnet50_soda_s_256/eval_throughput.pth.tar",
            "../results/imageNet_resnet50_soda_s_512/eval_throughput.pth.tar",
        ],
    },

    "IG":{
        "fidelity": [
        "../results/imageNet_resnet50_ig_s_1/eval_result.pth.tar",
        "../results/imageNet_resnet50_ig_s_2/eval_result.pth.tar",
        "../results/imageNet_resnet50_ig_s_4/eval_result.pth.tar",
        "../results/imageNet_resnet50_ig_s_64/eval_result.pth.tar",
        # "../results/imageNet_resnet50_ig_s_128/eval_result.pth.tar",
        # "../results/imageNet_resnet50_ig_s_256/eval_result.pth.tar",
        # "../results/imageNet_resnet50_ig_s_512/eval_result.pth.tar",
        ],
        "throughput": [
        "../results/imageNet_resnet50_ig_s_1/eval_throughput.pth.tar",
        "../results/imageNet_resnet50_ig_s_2/eval_throughput.pth.tar",
        "../results/imageNet_resnet50_ig_s_4/eval_throughput.pth.tar",
        "../results/imageNet_resnet50_ig_s_64/eval_throughput.pth.tar",
        # "../results/imageNet_resnet50_ig_s_128/eval_throughput.pth.tar",
        # "../results/imageNet_resnet50_ig_s_256/eval_throughput.pth.tar",
        # "../results/imageNet_resnet50_ig_s_512/eval_throughput.pth.tar",
        ],
    },

    "RISE":{
        "fidelity": [
        "../results/imageNet_resnet50_rise_s_64/eval_result.pth.tar",
        "../results/imageNet_resnet50_rise_s_128/eval_result.pth.tar",
        "../results/imageNet_resnet50_rise_s_256/eval_result.pth.tar",
        "../results/imageNet_resnet50_rise_s_512/eval_result.pth.tar",
        ],
        "throughput": [
        "../results/imageNet_resnet50_rise_s_64/eval_throughput.pth.tar",
        "../results/imageNet_resnet50_rise_s_128/eval_throughput.pth.tar",
        "../results/imageNet_resnet50_rise_s_256/eval_throughput.pth.tar",
        "../results/imageNet_resnet50_rise_s_512/eval_throughput.pth.tar",
        ],
    },

    "GradCAM":{
        "fidelity": [
            "../results/imageNet_resnet50_gradcam_s_512/eval_result.pth.tar",
        ],
        "throughput": [
            "../results/imageNet_resnet50_gradcam_s_512/eval_throughput.pth.tar",
        ],
    },
}


algorithm_buf = ["SODA", "IG", "RISE", "GradCAM"]
marker_buf = ['^', '>', '<', 'v', 's', 'o', 'p', 'h']
color_buf = ["blue", "magenta", "green", "red", "black", "red", "#a87900", "#5d1451"]

bar_width = 1
sample_num_buf = ["64", "128", "256", "512"]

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
    plt.legend(loc='upper left', fontsize=15, ncol=2)
    plt.grid(axis='y')

    plt.subplots_adjust(left=0.11, bottom=0.11, top=0.99, right=0.98, wspace=0.01) # (left=0.125, bottom=0.155, top=0.965, right=0.97, wspace=0.01)
    plt.savefig("../figure/fidelity_vs_sample_ImageNet.pdf")
    # plt.show()
    plt.close()



    for alg_index, alg in enumerate(algorithm_buf):

        fname_buf = throughput_checkpoint_buf[alg]["fidelity"]
        fname_buf2 = throughput_checkpoint_buf[alg]["throughput"]
        # fname_buf = checkpoint_buf_softmax[alg]
        fidelity_buf = []
        throughput_buf = []

        for checkpoint_index, checkpoint_fname in enumerate(fname_buf):

            # print(checkpoint_fname)
            checkpoint = torch.load(checkpoint_fname)
            checkpoint2 = torch.load(fname_buf2[checkpoint_index])

            fidelity_vs_perturb = checkpoint["fidelity_vs_perturb"]
            throughput = checkpoint2["throughput"]
            # mask_ratio = checkpoint["mask_ratio"]
            # print(fidelity_vs_perturb.shape)
            # print(mask_ratio.shape)

            fidelity_mean = (fidelity_vs_perturb[:len(fidelity_vs_perturb)//2] - fidelity_vs_perturb.min()).mean()

            fidelity_buf.append(fidelity_mean)
            throughput_buf.append(throughput)

        print(fidelity_buf)
        print(throughput_buf)

        plt.plot(fidelity_buf, np.log10(np.array(throughput_buf)),
                 marker=marker_buf[alg_index],
                 label=algorithm_buf[alg_index],
                 linewidth=1.0, markersize=10,
                 color=color_buf[alg_index])

    plt.ylabel("Throughput", fontsize=15)
    plt.xlabel(r"$\Delta$ Fidelity", fontsize=15)
    plt.legend(loc='upper center', fontsize=15, frameon=True)
    # plt.xscale("log")
    # plt.xticks(np.log2(n_sample_buf), ["$2^{}$".format(int(x)) for x in np.log2(n_sample_buf)], fontsize=15)
    #

    plt.yticks(fontsize=15)
    plt.yticks(np.array([1,2,3,4]), ["$10^{}$".format(int(x)) for x in [1,2,3,4]], fontsize=15)
    plt.xticks(fontsize=15)
    plt.gca().xaxis.set_major_formatter(mtick.FormatStrFormatter('%.0f'))
    # plt.gca().ticklabel_format(style='sci', scilimits=(-5, 1), axis='x')
    # plt.ticklabel_format(style='sci', scilimits=(-1, 0), axis='both')
    plt.grid()
    plt.xlim([5, 13])
    plt.ylim([0.7, 3.5])
    plt.subplots_adjust(left=0.12, bottom=0.12, top=0.975, right=0.97, wspace=0.01)
    plt.savefig("../figure/Throughput_vs_fidelity_ImageNet.pdf")
    # plt.savefig("../figure/Throughput_vs_ACC_adult.png")

    # plt.show()
    plt.close()



if __name__ == "__main__":

    with torch.no_grad():
        main()


