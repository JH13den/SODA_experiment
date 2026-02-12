
import torch
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.ticker as mtick

import sys, time
sys.path.append("../src")


checkpoint_buf = {

    "SODA":[
        "../results/Adult_soda_s_26.pth.tar",
        "../results/Adult_soda_s_52.pth.tar",
        "../results/Adult_soda_s_104.pth.tar",
        "../results/Adult_soda_s_208.pth.tar",
        "../results/Adult_soda_s_416.pth.tar",
        "../results/Adult_soda_s_832.pth.tar",
    ],

    "KS":[
        "../results/Adult_KS_s_26.pth.tar",
        "../results/Adult_KS_s_52.pth.tar",
        "../results/Adult_KS_s_104.pth.tar",
        "../results/Adult_KS_s_208.pth.tar",
        "../results/Adult_KS_s_416.pth.tar",
        "../results/Adult_KS_s_832.pth.tar",
    ],

    "PS":[
        "../results/Adult_PS_s_26.pth.tar",
        "../results/Adult_PS_s_52.pth.tar",
        "../results/Adult_PS_s_104.pth.tar",
        "../results/Adult_PS_s_208.pth.tar",
        "../results/Adult_PS_s_416.pth.tar",
        "../results/Adult_PS_s_832.pth.tar",
    ],

}

throughput_checkpoint_buf = {

    "SODA":[
            # "../results/Adult_soda_s_14.pth.tar",
            "../results/Adult_soda_s_26.pth.tar",
            "../results/Adult_soda_s_52.pth.tar",
            "../results/Adult_soda_s_104.pth.tar",
            "../results/Adult_soda_s_208.pth.tar",
            "../results/Adult_soda_s_416.pth.tar",
            "../results/Adult_soda_s_832.pth.tar",
    ],

    "KS":[
        "../results/Adult_KS_s_13.pth.tar",
        "../results/Adult_KS_s_26.pth.tar",
        "../results/Adult_KS_s_52.pth.tar",
        "../results/Adult_KS_s_104.pth.tar",
        "../results/Adult_KS_s_208.pth.tar",
    ],

    "PS":[
        "../results/Adult_PS_s_26.pth.tar",
        "../results/Adult_PS_s_52.pth.tar",
        "../results/Adult_PS_s_104.pth.tar",
        "../results/Adult_PS_s_208.pth.tar",
        "../results/Adult_PS_s_416.pth.tar",
        "../results/Adult_PS_s_832.pth.tar",
    ],

    
}


algorithm_buf = ["SODA", "KS", "PS"]
marker_buf = ['^', '>', '<', 'v', 's', 'o', 'p', 'h']
color_buf = ["blue", "magenta", "green", "red", "black", "red", "#a87900", "#5d1451"]

bar_width = 1
sample_num_buf = ["26", "52", "104", "208", "416", "832"]

@torch.no_grad()
def main():
    # checkpoint = torch.load("../results/imageNet_resnet50_s_512/eval_result.pth.tar")
    # checkpoint = torch.load("../results/imageNet_resnet50_soda_s_128/eval_result.pth.tar")
    # checkpoint = torch.load("../results/imageNet_resnet50_ig_s_64/eval_result.pth.tar")
    # checkpoint = torch.load("../results/imageNet_resnet50_ig_s_128/eval_result.pth.tar")
    for alg_index, alg in enumerate(algorithm_buf):

        fname_buf = checkpoint_buf[alg]
        # fname_buf = checkpoint_buf_softmax[alg]
        L2error_buf = []
        sample_num_buf = []

        for checkpoint_index, checkpoint_fname in enumerate(fname_buf):


            checkpoint = torch.load(checkpoint_fname)
            L2error = checkpoint["MMSE"]
            # mask_ratio = checkpoint["mask_ratio"]
            # print(fidelity_vs_perturb.shape)


            L2error_mean = L2error.mean(dim=0)

            L2error_buf.append(L2error_mean)
            sample_num_buf.append(checkpoint["sample_num"])

        soda_axis = np.arange(len(L2error_buf)) * 8 * bar_width + bar_width * (alg_index + 1)

        plt.bar(soda_axis, np.log10(np.array(L2error_buf)), width=bar_width, color=color_buf[alg_index], label=algorithm_buf[alg_index])

        # plt.plot(np.log2(np.array(sample_num_buf)), np.log10(np.array(L2error_buf)), # L2error_buf, #
        #          marker=marker_buf[alg_index],
        #          label=algorithm_buf[alg_index],
        #          linewidth=1.0, markersize=10,
        #          color=color_buf[alg_index])

        # plt.plot(sample_num_buf, np.log10(np.array(L2error_buf)), # L2error_buf,
        #         width=bar_width, color=color_buf[alg_index], label=algorithm_buf[alg_index])

        print(np.log10(np.array(L2error_buf)))
        
    plt.xticks(soda_axis - bar_width, sample_num_buf, fontsize=15)
    # plt.yticks(fontsize=15)

    plt.yticks(np.array([-3, -2, -1, 0, 1]), [(r"$10^{%s}$" % str(int(x))) for x in np.array([-3, -2, -1, 0, 1])], fontsize=15)
    # plt.xticks(np.array([4, 5, 6, 7, 8, 9, 10]), [(r"$2^{%s}$" % str(int(x))) for x in np.array([4, 5, 6, 7, 8, 9, 10])], fontsize=15)
    # plt.xlim([4.5, 10])
    plt.ylim([-3, 0.2])
    plt.xlabel("Sample #", fontsize=15)
    plt.ylabel(r"L2 Error", fontsize=15)
    plt.legend(loc='best', fontsize=15, ncol=1)
    plt.grid(axis='y')
    # plt.gca().yaxis.set_major_formatter(mtick.FormatStrFormatter('%.0f'))

    plt.subplots_adjust(left=0.135, bottom=0.12, top=0.96, right=0.98, wspace=0.01) # (left=0.125, bottom=0.155, top=0.965, right=0.97, wspace=0.01)
    plt.savefig("../figure/L2error_vs_sample_Adult.pdf")
    plt.show()



    for alg_index, alg in enumerate(algorithm_buf):

        fname_buf = throughput_checkpoint_buf[alg]
        # fname_buf = checkpoint_buf_softmax[alg]
        L2error_buf = []
        throughput_buf = []

        for checkpoint_index, checkpoint_fname in enumerate(fname_buf):
            checkpoint = torch.load(checkpoint_fname)
            throughput = 1/checkpoint["total_time"]
            # mask_ratio = checkpoint["mask_ratio"]
            # print(fidelity_vs_perturb.shape)
            # print(mask_ratio.shape)

            L2error = checkpoint["MMSE"]
            # mask_ratio = checkpoint["mask_ratio"]
            # print(fidelity_vs_perturb.shape)

            L2error_mean = L2error.mean(dim=0)

            L2error_buf.append(L2error_mean)
            throughput_buf.append(throughput)

        plt.plot(np.log10(np.array(L2error_buf)), np.log10(np.array(throughput_buf)),
                 marker=marker_buf[alg_index],
                 label=algorithm_buf[alg_index],
                 linewidth=1.0, markersize=10,
                 color=color_buf[alg_index])

    plt.ylabel("Throughput", fontsize=15)
    plt.xlabel(r"L2 Error", fontsize=15)
    plt.legend(loc='lower left', fontsize=15, frameon=True)
    # plt.xscale("log")
    # plt.xticks(np.log2(n_sample_buf), ["$2^{}$".format(int(x)) for x in np.log2(n_sample_buf)], fontsize=15)

    print(throughput_buf)
    # plt.yticks(fontsize=15)
    plt.yticks(np.array([0, 1, 2, 3, 4, 5]), ["$10^{}$".format(int(x)) for x in np.array([0, 1, 2, 3, 4, 5])], fontsize=15)
    plt.xticks(np.array([-3, -2, -1, 0, 1]), [(r"$10^{%s}$" % str(int(x))) for x in np.array([-3, -2, -1, 0, 1])], fontsize=15)
    plt.xticks(fontsize=15)
    plt.xlim([-3, 0.5])

    # plt.gca().xaxis.set_major_formatter(mtick.FormatStrFormatter('%.0f'))
    # plt.gca().ticklabel_format(style='sci', scilimits=(-5, 1), axis='x')
    # plt.ticklabel_format(style='sci', scilimits=(-1, 0), axis='both')
    plt.grid()
    plt.subplots_adjust(left=0.12, bottom=0.12, top=0.99, right=0.98, wspace=0.01)
    plt.savefig("../figure/Throughput_vs_L2error_Adult.pdf")
    # plt.savefig("../figure/Throughput_vs_ACC_adult.png")

    plt.show()
    # plt.close()



if __name__ == "__main__":

    with torch.no_grad():
        main()


