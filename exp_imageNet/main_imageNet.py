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
from dataset import ImageNetDataSet
from algorithm import SODA
from functional import save_checkpoint


from captum.attr import IntegratedGradients, GuidedGradCam
from rise import RISE
import argparse

model_names = sorted(name for name in models.__dict__
    if name.islower() and not name.startswith("__")
    and callable(models.__dict__[name]))

parser = argparse.ArgumentParser()
parser.add_argument('--model', metavar='ARCH', default='resnet18',
                    choices=model_names,
                    help='model architecture: ' +
                        ' | '.join(model_names) +
                        ' (default: resnet18)')
parser.add_argument("--sample_num", type=int, help="number of samples", default=512) # for good shapley value ranking
parser.add_argument("--batch_size", type=int, help="mini-batch size", default=32) # for good shapley value ranking
parser.add_argument("--print_freq", type=int, help="", default=100) # for good shapley value ranking
parser.add_argument("--gpu", type=int, help="gpu id", default=None) # for good shapley value ranking
parser.add_argument("--save", action='store_true', help="save estimated shapley value.")
parser.add_argument("--export", action='store_true', help="export heatmap.")
parser.add_argument("--save_path", type=str, default="./results")
parser.add_argument("--alg", type=str, default="soda")
args = parser.parse_args()

@torch.no_grad()
def export_heatmap_JPEG(image_path, attr_norm, target_path):

    img = cv2.imread(image_path)
    transfrom = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize(256),
        transforms.CenterCrop(224),
    ])
    img = transfrom(img)
    img = np.asarray(img)

    heatmap_norm = (attr_norm * 255).type(torch.uint8)  # FloatTensor转为ndarray
    heatmap_norm = 1 - heatmap_norm.unsqueeze(dim=2).repeat(1, 1, 3).numpy()  # FloatTensor转为ndarray
    heatmap_norm[:, :, 0] = 0  # GBR channel
    heatmap_norm = cv2.applyColorMap(heatmap_norm, cv2.COLORMAP_JET)

    result = cv2.addWeighted(img, 0.6, heatmap_norm, 0.4, 0)
    plt.imshow(result, cmap=plt.get_cmap('jet'))

    image_fname = image_path[image_path.rfind("/") + 1:]
    plt.savefig(os.path.join(target_path, image_fname))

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
def exp_generation_soda(model, data_loader, reference, device=torch.device("cpu"), args=None):

    total_time = 0
    # heatmap_buf = []
    # image_path_buf = []
    # label_buf = []
    explainer = SODA(data_type="image", sample_num=args.sample_num, device=device)
    batch_num = len(data_loader)
    runing_time = 0

    # with torch.no_grad():
    for index, (image, image_path) in enumerate(data_loader):

        image = image.to(device)

        t0 = time.time()
        heatmap, heatmap_norm, label = explainer.explain(model, image, reference)
        exp_time = time.time() - t0
        total_time += exp_time

        if args.save:

            for img_index, img_path in enumerate(image_path):
                export_heatmap(image_path=img_path,
                               target_path=args.save_path,
                               attr=heatmap[img_index].cpu(),
                               instance=image[img_index].cpu(),
                               sample_num=args.sample_num,
                               total_time=exp_time / args.batch_size,
                               prediciton_index=label[img_index].cpu(),
                               prediction_class=args.label_to_name[str(int(label[img_index].cpu()))],
                               model=args.model,
                               )

        if args.export:
            for img_index, img_path in enumerate(image_path):
                export_heatmap_JPEG(img_path, heatmap_norm[img_index].cpu(), args.save_path)

            if (index + 1) * args.batch_size > 1000:
                break

            # image_path_buf.extend(image_path)
            # label_buf.append(label)
        # heatmap_buf.append(heatmap)
        # del heatmap, heatmap_norm, label

        batch_time = time.time() - t0
        runing_time += batch_time
        remaining_time = runing_time*(batch_num/(index+1)-1)
        # if device is not torch.device("cpu"):
        #     torch.cuda.empty_cache()

        if index % args.print_freq == 0:
            print("Index {}, Exp Time {}, Batch time {}, Remaining time {}".format(index, exp_time, batch_time, remaining_time))

        if (index+1)*args.batch_size > 1000:
            break


def exp_generation_baseline(model, data_loader, reference, device=torch.device("cpu"), args=None):

    total_time = 0

    if args.alg == "ig":
        explainer = IntegratedGradients(model)

    elif args.alg == "rise":
        explainer = RISE(sample_num=args.sample_num, p1=0.5, device=device)

    elif args.alg == "gradcam":
        explainer = GuidedGradCam(model, model.layer4[-1])

    else:
        return


    batch_num = len(data_loader)
    runing_time = 0

    # with torch.no_grad():
    for index, (image, image_path) in enumerate(data_loader):

        image = image.to(device)
        outputs = model(image)
        class_idx = outputs.argmax(dim=1)

        t0 = time.time()

        if args.alg == "ig":

            heatmap = explainer.attribute(image, target=class_idx, baselines=reference, n_steps=args.sample_num)
            heatmap = heatmap.mean(dim=1)
            heatmap_max = heatmap.max(dim=-1)[0].max(dim=-1)[0].reshape(-1, 1, 1)
            heatmap_min = heatmap.min(dim=-1)[0].min(dim=-1)[0].reshape(-1, 1, 1)
            heatmap_norm = (heatmap - heatmap_min) / (heatmap_max - heatmap_min)

        elif args.alg == "rise":
            heatmap, heatmap_norm, label = explainer.explain(model, image, None)

        elif args.alg == "gradcam":

            for module in model.modules():
                if isinstance(module, torch.nn.ReLU):
                    module.inplace = False

            heatmap = explainer.attribute(image, class_idx)
            heatmap = heatmap.mean(dim=1)
            heatmap_max = heatmap.max(dim=-1)[0].max(dim=-1)[0].reshape(-1, 1, 1)
            heatmap_min = heatmap.min(dim=-1)[0].min(dim=-1)[0].reshape(-1, 1, 1)
            heatmap_norm = (heatmap - heatmap_min) / (heatmap_max - heatmap_min)

        # print(heatmap_norm.shape)

        exp_time = time.time() - t0
        total_time += exp_time

        if args.save:

            for img_index, img_path in enumerate(image_path):
                export_heatmap(image_path=img_path,
                               target_path=args.save_path,
                               attr=heatmap[img_index].cpu(),
                               instance=image[img_index].cpu(),
                               sample_num=args.sample_num,
                               total_time=exp_time / args.batch_size,
                               prediciton_index=class_idx[img_index].cpu(),
                               prediction_class=args.label_to_name[str(int(class_idx[img_index].cpu()))],
                               model=args.model,
                               )

        if args.export:
            for img_index, img_path in enumerate(image_path):
                export_heatmap_JPEG(img_path, heatmap_norm[img_index].cpu(), args.save_path)

        batch_time = time.time() - t0
        runing_time += batch_time
        remaining_time = runing_time * (batch_num / (index + 1) - 1)
        # if device is not torch.device("cpu"):
        #     torch.cuda.empty_cache()

        if index % args.print_freq == 0:
            print("Index {}, Exp Time {}, Batch time {}, Remaining time {}".format(index, exp_time, batch_time,
                                                                                   remaining_time))

        if (index+1)*args.batch_size > 1000:
            break



def export_config(path):
    import json
    config_dict = [{"model": args.model}]
    config_json = json.dumps(config_dict)
    config_f = open(os.path.join(path, "config.json"), 'w')
    config_f.write(config_json)
    config_f.close()



def main():

    print(args)
    args.device = torch.device("cuda:" + str(args.gpu)) if args.gpu is not None else torch.device("cpu")

    dataset = ImageNetDataSet(imgs_dir="./dataset")
    # print("{} testing instances.".format(len(dataset)))

    with open("./dataset/label_info.json", "r") as json_file:
        label_to_name = json.load(json_file)
        args.label_to_name = label_to_name

    # sampler = torch.utils.data.RandomSampler(dataset)
    data_loader = DataLoader(dataset,
                             batch_size=args.batch_size,
                             shuffle=False,
                             pin_memory=False,
                             num_workers=4)
                             # sampler=test_sampler)

    # model = models.resnet18(pretrained=True).eval().to(args.device)
    model = models.__dict__[args.model](pretrained=True).eval().to(args.device)

    reference = torch.zeros((3, 224, 224), device=args.device)

    if args.save or args.export:
        args.save_path = os.path.join(args.save_path, "imageNet_" + args.model + "_" + args.alg + "_s_" + str(args.sample_num))

        if not os.path.exists(args.save_path):
            os.makedirs(args.save_path)
        # if not os.path.exists(os.path.join(args.save_path, "explanation_case")):
        #     os.makedirs(os.path.join(args.save_path, "explanation_case"))

    export_config(args.save_path)

    if args.alg == "soda":
        exp_generation_soda(model, data_loader, reference, args.device, args)

    else:
        exp_generation_baseline(model, data_loader, 0, args.device, args)




    #
    # if args.save:
    #
    #     save_checkpoint_name = os.path.join(args.save_path, "imageNet_s_" + str(args.sample_num) + ".pth.tar")
    #
    #     save_checkpoint(save_checkpoint_name,
    #                     attr=heatmap_buf.to(torch.device("cpu")),
    #                     sample_num=args.sample_num,
    #                     total_time=total_time,
    #                     )



# img = np.zeros((224, 224))  # 把channel那一维放到最后
# plt.imshow(img)
# plt.show()

if __name__ == "__main__":

    main()
