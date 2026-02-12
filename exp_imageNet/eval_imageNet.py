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
from dataset import ExplanationDataSet
from algorithm import SODA
from functional import save_checkpoint

import argparse

model_names = sorted(name for name in models.__dict__
    if name.islower() and not name.startswith("__")
    and callable(models.__dict__[name]))

parser = argparse.ArgumentParser()

parser.add_argument("--print_freq", type=int, help="", default=100) # for good shapley value ranking
parser.add_argument("--gpu", type=int, help="gpu id", default=None) # for good shapley value ranking
parser.add_argument("--batch_size", type=int, help="mini-batch size", default=32) # for good shapley value ranking
parser.add_argument("--save", action='store_true', help="save estimated shapley value.")
parser.add_argument("--import_path", type=str, default="./results/imageNet_resnet50_s_512")
parser.add_argument("--eval", type=str, default="fidelity")
# parser.add_argument("--save_path", type=str, default="./results")
args = parser.parse_args()

@torch.no_grad()
def export_heatmap(image_path, target_path, **kwargs):

    image_fname = image_path[image_path.rfind("/") + 1:]
    save_checkpoint_name = os.path.join(target_path, image_fname[:-5] + ".pth.tar")
    save_checkpoint(save_checkpoint_name, **kwargs)

    # plt.imshow(img, alpha=0.8)
    # sns.heatmap(heatmap, alpha=0.2, cmap=plt.get_cmap('jet'))
    # plt.imshow(heatmap, alpha=0.8)
    # plt.colorbar()
    # plt.show()


@torch.no_grad()
def exp_eval(model, data_loader, reference, device=torch.device("cpu"), args=None):

    # with torch.no_grad():

    batch_num = len(data_loader)
    runing_time = 0
    fidelity_vs_perturb_buf = []

    for index, (image, attr, _) in enumerate(data_loader):

        t0 = time.time()

        image = image.to(device)
        attr = attr.to(device)

        fidelity_vs_perturb, mask_ratio, _, _ = fidelity_eval_2d(model, image, attr, reference, block=16)
        fidelity_vs_perturb_buf.append(fidelity_vs_perturb.cpu())

        batch_time = time.time() - t0
        runing_time += batch_time
        remaining_time = runing_time * (batch_num / (index + 1) - 1)

        if index % args.print_freq == 0:
            print("Index {}, Batch time {}, Remaining time {}".format(index, batch_time, remaining_time))

        # if index == 100:
        #     break

    print(torch.cat(fidelity_vs_perturb_buf, dim=0).shape)

    fidelity_vs_perturb_mean = torch.cat(fidelity_vs_perturb_buf, dim=0).mean(dim=0)

    if args.save:
        save_checkpoint(os.path.join(args.import_path, "eval_result.pth.tar"),
            fidelity_vs_perturb=fidelity_vs_perturb_mean,
            mask_ratio=mask_ratio,
        )

@torch.no_grad()
def throughput_eval(data_loader, N):

    runing_time = 0

    for index, (_, _, exp_time) in enumerate(data_loader):

        runing_time += exp_time.sum()

    throughput = N/runing_time

    if args.save:
        save_checkpoint(os.path.join(args.import_path, "eval_throughput.pth.tar"),
                        throughput=throughput,
                        )

    print("Throughput {}, save to {}".format(throughput, os.path.join(args.import_path, "eval_throughput.pth.tar")))
#
        # if index == 9:
        #     break

    # heatmap_buf = torch.cat(heatmap_buf, dim=0)
    #
    # if args.save:
    #     label_buf = torch.cat(label_buf, dim=0).squeeze(dim=1).cpu().numpy()
    #     classname_buf = [args.label_to_name[str(idx)] for idx in label_buf]
    #     data_info = pd.DataFrame({"Filename": image_path_buf,
    #                               "Prediction Index": label_buf,
    #                               "Prediction Class":  classname_buf},
    #                              )
    #     data_info.to_csv(os.path.join(args.save_path, "data_info.csv"))

    # return heatmap_buf, total_time

def load_config(path):
    import json
    config_f = open(os.path.join(path, "config.json"), 'r')
    config_json = config_f.read()
    config_dict = json.loads(config_json)[0]
    config_f.close()
    return config_dict


def main():

    args.device = torch.device("cuda:" + str(args.gpu)) if args.gpu is not None else torch.device("cpu")



    dataset = ExplanationDataSet(dir=args.import_path)
    config = load_config(args.import_path)

    model = models.__dict__[config["model"]](pretrained=True).eval().to(args.device)

    # print("{} testing instances.".format(len(dataset)))

    # sampler = torch.utils.data.RandomSampler(dataset)
    data_loader = DataLoader(dataset,
                             batch_size=args.batch_size,
                             shuffle=False,
                             pin_memory=False,
                             num_workers=4)
                             # sampler=test_sampler)

    reference = torch.zeros((3, 224, 224), device=args.device)

    # if args.save or arg.export:
    #     args.save_path = os.path.join(args.save_path, "imageNet_" + args.model + "_s_" + str(args.sample_num))
    #
    #     if not os.path.exists(args.save_path):
    #         os.makedirs(args.save_path)
    #     # if not os.path.exists(os.path.join(args.save_path, "explanation_case")):
    #     #     os.makedirs(os.path.join(args.save_path, "explanation_case"))

    if args.eval == "fidelity":
        exp_eval(model, data_loader, reference, args.device, args)

    else:
        throughput_eval(data_loader, len(dataset))


# img = np.zeros((224, 224))  # 把channel那一维放到最后
# plt.imshow(img)
# plt.show()

if __name__ == "__main__":

    main()
