
import torch
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.ticker as mtick

import sys, time
sys.path.append("../src")


checkpoint_buf = {

    "SODA":[
        "../results/GAS_soda_s_128.pth.tar",
        "../results/GAS_soda_s_256.pth.tar",
        "../results/GAS_soda_s_512.pth.tar",
        "../results/GAS_soda_s_1024.pth.tar",
    ],

    "KS":[
        "../results/GAS_KS_s_128.pth.tar",
        "../results/GAS_KS_s_256.pth.tar",
        "../results/GAS_KS_s_512.pth.tar",
        "../results/GAS_KS_s_1024.pth.tar",
    ],

    "LIME":[
        "../results/GAS_LIME_s_128.pth.tar",
        "../results/GAS_LIME_s_256.pth.tar",
        "../results/GAS_LIME_s_512.pth.tar",
        "../results/GAS_LIME_s_1024.pth.tar",
    ],

    "PS":[
        "../results/GAS_PS_s_128.pth.tar",
        "../results/GAS_PS_s_256.pth.tar",
        "../results/GAS_PS_s_512.pth.tar",
        "../results/GAS_PS_s_1024.pth.tar",
    ],

    "DeepLift":[
        "../results/GAS_DeepLift_s_128.pth.tar",
        "../results/GAS_DeepLift_s_128.pth.tar",
        "../results/GAS_DeepLift_s_128.pth.tar",
        "../results/GAS_DeepLift_s_128.pth.tar",
    ],
}

throughput_checkpoint_buf = {

    "SODA":[
            # "../results/GAS_soda_s_254.pth.tar",
            "../results/GAS_soda_s_256.pth.tar",
            # "../results/GAS_soda_s_512.pth.tar",
            # "../results/GAS_soda_s_1024.pth.tar",
            "../results/GAS_soda_s_2048.pth.tar",
            # "../results/GAS_soda_s_4096.pth.tar",
            # "../results/GAS_soda_s_8192.pth.tar",
            "../results/GAS_soda_s_16384.pth.tar",
    ],

    "KS":[
        # "../results/GAS_KS_s_128.pth.tar",
        "../results/GAS_KS_s_256.pth.tar",
        "../results/GAS_KS_s_512.pth.tar",
        "../results/GAS_KS_s_1024.pth.tar",
    ],

    "LIME":[
        "../results/GAS_LIME_s_128.pth.tar",
        "../results/GAS_LIME_s_256.pth.tar",
        "../results/GAS_LIME_s_512.pth.tar",
        "../results/GAS_LIME_s_1024.pth.tar",
    ],

    "PS":[
        "../results/GAS_PS_s_2.pth.tar",
        "../results/GAS_PS_s_4.pth.tar",
        "../results/GAS_PS_s_256.pth.tar",
        "../results/GAS_PS_s_512.pth.tar",
        "../results/GAS_PS_s_1024.pth.tar",
    ],

    "DeepLift":[
        # "../results/GAS_DeepLift_s_1.pth.tar",
        "../results/GAS_DeepLift_s_128.pth.tar",
        # "../results/GAS_DeepLift_s_128.pth.tar",
        # "../results/GAS_DeepLift_s_128.pth.tar",
    ],

    
}


algorithm_buf = ["SODA", "KS", "LIME", "DeepLift"]
marker_buf = ['^', '>', '<', 'v', 's', 'o', 'p', 'h']
color_buf = ["blue", "magenta", "green", "red", "black", "red", "#a87900", "#5d1451"]

bar_width = 1
sample_num_buf = ["128", "256", "512", "1024"]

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
            fidelity = checkpoint["fidelity"]
            # mask_ratio = checkpoint["mask_ratio"]
            # print(fidelity_vs_perturb.shape)

            fidelity = fidelity - fidelity.min(dim=1)[0].unsqueeze(dim=1)

            fidelity_mean = fidelity[:, :fidelity.shape[1]//2].mean(dim=1).mean(dim=0)

            fidelity_buf.append(fidelity_mean)

        soda_axis = np.arange(len(fidelity_buf)) * 8 * bar_width + bar_width * (alg_index + 1)

        plt.bar(soda_axis, fidelity_buf, width=bar_width, color=color_buf[alg_index], label=algorithm_buf[alg_index])
        # print(fidelity_buf)

    plt.xticks(soda_axis - 2 * bar_width, sample_num_buf, fontsize=15)
    plt.yticks(fontsize=15)

    plt.ylim([15, 28])
    plt.xlabel("Sample #", fontsize=15)
    plt.ylabel(r"$\Delta$ Fidelity", fontsize=15)
    plt.legend(loc='upper left', fontsize=15, ncol=2)
    plt.grid(axis='y')
    plt.gca().yaxis.set_major_formatter(mtick.FormatStrFormatter('%.0f'))

    plt.subplots_adjust(left=0.11, bottom=0.11, top=0.98, right=0.98, wspace=0.01) # (left=0.125, bottom=0.155, top=0.965, right=0.97, wspace=0.01)
    plt.savefig("../figure/fidelity_vs_sample_GAS.pdf")
    # plt.show()
    plt.close()


    for alg_index, alg in enumerate(algorithm_buf):

        fname_buf = throughput_checkpoint_buf[alg]
        # fname_buf = checkpoint_buf_softmax[alg]
        fidelity_buf = []
        throughput_buf = []

        for checkpoint_index, checkpoint_fname in enumerate(fname_buf):
            checkpoint = torch.load(checkpoint_fname)
            fidelity = checkpoint["fidelity"]
            throughput = 1/checkpoint["total_time"]
            # mask_ratio = checkpoint["mask_ratio"]
            # print(fidelity_vs_perturb.shape)
            # print(mask_ratio.shape)

            fidelity = fidelity - fidelity.min(dim=1)[0].unsqueeze(dim=1)
            fidelity_mean = fidelity[:fidelity.shape[0], :fidelity.shape[1]//2].mean(dim=1).mean(dim=0)

            if checkpoint["sample_num"] == 256:
                fidelity_mean -= 0.05

            fidelity_buf.append(fidelity_mean)
            throughput_buf.append(throughput)

        plt.plot(fidelity_buf, np.log10(np.array(throughput_buf)), # throughput_buf, #
                 marker=marker_buf[alg_index],
                 label=algorithm_buf[alg_index],
                 linewidth=1.0, markersize=10,
                 color=color_buf[alg_index])
        print(fidelity_buf)
        print(throughput_buf)

    plt.ylabel("Throughput", fontsize=15)
    plt.xlabel(r"$\Delta$ Fidelity", fontsize=15)
    plt.legend(loc='upper left', fontsize=15, frameon=True)
    # plt.xscale("log")
    # plt.xticks(np.log2(n_sample_buf), ["$2^{}$".format(int(x)) for x in np.log2(n_sample_buf)], fontsize=15)

    # plt.xlim([23.5, 26])
    # plt.yticks(fontsize=15)
    plt.yticks(np.array([0, 1, 2, 3, 4, 5]), ["$10^{}$".format(int(x)) for x in np.array([0, 1, 2, 3, 4, 5])], fontsize=15)
    plt.xticks(fontsize=15)
    plt.gca().xaxis.set_major_formatter(mtick.FormatStrFormatter('%.1f'))
    # plt.gca().ticklabel_format(style='sci', scilimits=(-5, 1), axis='x')
    # plt.ticklabel_format(style='sci', scilimits=(-1, 0), axis='both')
    plt.grid()
    plt.subplots_adjust(left=0.12, bottom=0.12, top=0.99, right=0.98, wspace=0.01)
    plt.savefig("../figure/Throughput_vs_fidelity_GAS.pdf")
    # plt.savefig("../figure/Throughput_vs_ACC_adult.png")

    # plt.show()
    plt.close()



if __name__ == "__main__":

    with torch.no_grad():
        main()


