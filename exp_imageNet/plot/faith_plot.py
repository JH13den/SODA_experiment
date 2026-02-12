from torch.utils.data import Dataset
import os
import cv2
import xml.etree.ElementTree as ET
import torch
import torchvision.transforms as transforms
import torchvision.models as models
from torch.utils.data import DataLoader
from PIL import Image
import numpy as np
import pandas as pd
import json
import matplotlib.pyplot as plt
# import seaborn as sns
# from sklearn.metrics import auc

import sys, time
sys.path.append("../src")
from evaluation import fidelity_eval_2d, faithful_eval_2d
from dataset import ImageNetDataSet, ExplanationDataSet
from algorithm import Algorithmname
from functional import save_checkpoint

import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--gpu", type=int, help="gpu id", default=None) # for good shapley value ranking
parser.add_argument("--save_path", type=str, default="./results")
args = parser.parse_args()

checkpoint_fname_buf = {
    "GA": [
        "./results/imageNet_s_512",
    ],
}


@torch.no_grad()
def main():

    args.device = torch.device("cuda:" + str(args.gpu)) if args.gpu is not None else torch.device("cpu")
    model = models.resnet18(pretrained=True).eval().to(args.device)
    model.eval()
    reference = torch.zeros((3, 224, 224), device=args.device)

    algorithm_buf = ["GA"]
    marker_buf = ['^', '>', '<', 'v', 's', 'o', 'p', 'h']
    color_buf = ["blue", "orange", "black", "magenta", "green", "red", "#5d1451", "#a87900"] #

    dataset = ImageNetDataSet(imgs_dir="./dataset")
    data_loader = DataLoader(dataset,
                             batch_size=16,
                             shuffle=False,
                             pin_memory=False,
                             num_workers=4)

    for alg_index, alg in enumerate(algorithm_buf):

        print(alg)
        fname_buf = checkpoint_fname_buf[alg]
        faith_buf = []
        fidelity_buf = []
        n_sample_buf = np.zeros((len(fname_buf)))

        for checkpoint_attr_index, checkpoint_attr_fname in enumerate(fname_buf):

            # dataset = ExplanationDataSet(dir=checkpoint_attr_fname)
            # data_loader = DataLoader(dataset,
            #                          batch_size=2,
            #                          shuffle=False,
            #                          pin_memory=False,
            #                          num_workers=4)
            x_buf = []
            x_attr_buf = []
            logit_buf = []
            # n_sample = checkpoint_attr["sample_num"]

            for index, (image, attr) in enumerate(data_loader):

                # x_buf.append(x)
                # x_attr_buf.append(x_attr)
                # print(image.shape)
                # print(attr.shape)

                image = image.to(args.device)
                # attr = attr.to(args.device)

                x_perturb = reference.clone().unsqueeze(dim=0).repeat((2, 28*28, 1, 1, 1))
                x_perturb = x_perturb.reshape(-1, 3, 224, 224)
                print(x_perturb.shape)

                with torch.no_grad():
                    y_perturb = model(x_perturb)

                # _, perturb_ratio, _, logit = fidelity_eval_2d(model, image, reference, attr, device=args.device)

                logit_buf.append(logit)

            # x_buf = torch.cat(x_buf, dim=0)
            # x_attr_buf = torch.cat(x_attr_buf, dim=0)
            # faith = faithful_eval_1d(model, x_buf, reference, x_attr_buf)
            fidelity = torch.cat(logit_buf, dim=0).mean()

            # faith_buf.append(faith)
            fidelity_buf.append(fidelity)
            # n_sample_buf[checkpoint_attr_index] = n_sample

    #     plt.figure(1)
    #     sns.tsplot(time=np.log2(n_sample_buf), data=faith_buf,
    #                marker=marker_buf[alg_index],
    #                condition=algorithm_buf[alg_index],
    #                linewidth=0.5, markersize=8,
    #                color=color_buf[alg_index],
    #                ci=[50],
    #                )
    #
    #     plt.figure(2)
    #     sns.tsplot(time=np.log2(n_sample_buf), data=fidelity_buf,
    #                marker=marker_buf[alg_index],
    #                condition=algorithm_buf[alg_index],
    #                linewidth=0.5, markersize=8,
    #                color=color_buf[alg_index],
    #                ci=[50],
    #                )
    #
    # plt.figure(1)
    # plt.xlabel("Eval. number", fontsize=18)
    # plt.ylabel("Faithfulness", fontsize=18)
    # plt.legend(loc="best", fontsize=18, frameon=True)
    #
    # plt.xticks(np.log2(n_sample_buf), ["$2^{}$".format(int(x)) for x in np.log2(n_sample_buf)], fontsize=18)
    # plt.yticks(fontsize=18)
    # plt.ylim([0, 1])
    # plt.grid()
    # plt.subplots_adjust(left=0.18, bottom=0.13, top=0.99, right=0.99, wspace=0.01)
    #
    #
    # plt.figure(2)
    # plt.xlabel("Eval. number", fontsize=18)
    # plt.ylabel("Fidelity", fontsize=18)
    # plt.legend(loc="best", fontsize=18, frameon=True)
    #
    # plt.xticks(np.log2(n_sample_buf), ["$2^{}$".format(int(x)) for x in np.log2(n_sample_buf)], fontsize=18)
    # plt.yticks(fontsize=18)
    # plt.ylim([-1.7, 3.3])
    # plt.grid()
    # plt.subplots_adjust(left=0.18, bottom=0.13, top=0.99, right=0.99, wspace=0.01)
    # plt.show()



        # plt.plot(np.log2(n_sample_buf), faith_buf)
        # plt.show()
        # plt.plot(np.log2(n_sample_buf), fidelity_buf)
        # plt.show()


if __name__ == "__main__":

    with torch.no_grad():
        main()


