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
import matplotlib.pyplot as plt
import seaborn as sns
from captum.attr import IntegratedGradients
from sklearn.metrics import auc
from evaluation import pearsonr_corr


class ImageNetDataSet(Dataset):

    def __init__(self, imgs_dir="./n02104029"): # 图片路径、注解文件路径、图片尺寸、每个grid cell预测的box数量、类别文件
        img_names = os.listdir(imgs_dir)
        img_names.sort()
        self.transfrom = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        self.img_path = []
        for img_name in img_names:
            self.img_path.append(os.path.join(imgs_dir,img_name))

    def __getitem__(self, item):
        # height * width * channel
        img_data = cv2.imread(self.img_path[item])
        img_data = cv2.cvtColor(img_data, cv2.COLOR_BGR2RGB)
        # print(img_data)
        img_data = self.transfrom(img_data)
        return img_data, self.img_path[item]

    def __len__(self):
        return len(self.img_path)



def logit(y, idx):

    y_prob = torch.softmax(y, dim=0)[idx]

    return torch.log(y_prob / (1-y_prob+1e-8))

@torch.no_grad()
def exclude_logit(model, x, heatmap, block=8):

    heatmap_pooling = torch.nn.functional.avg_pool2d(heatmap.unsqueeze(dim=0).unsqueeze(dim=0),
                            kernel_size=block, stride=block, padding=0).squeeze(dim=0).squeeze(dim=0)
    height, weight = heatmap_pooling.shape

    patch_num = height * weight

    # Exclusion
    # patch_ranking = heatmap_pooling.reshape(-1).argsort(descending=True) # .reshape(heatmap_pooling.shape)
    # print(patch_ranking)
    #
    # x_perturb = x.clone()
    # y0 = model(x.unsqueeze(dim=0)).squeeze(dim=0)
    # class_idx = y0.argmax(dim=0)
    #
    # logit_buf = torch.zeros(patch_num+1)
    # logit_buf[0] = logit(y0, class_idx)
    # # logit.append()
    #
    # for index in range(patch_num):
    #     row, col = patch_ranking[index]//height, patch_ranking[index]%weight
    #     # print(index, row, col, patch_num)
    #     x_perturb[:, row*block:(row+1)*block, col*block:(col+1)*block] = 0
    #
    #     y_perturb = model(x_perturb.unsqueeze(dim=0)).squeeze(dim=0)
    #     logit_perturb = logit(y_perturb, class_idx)
    #     logit_buf[index+1] = logit_perturb

    # Inclusion
    patch_ranking = heatmap_pooling.reshape(-1).argsort()  # .reshape(heatmap_pooling.shape)
    print(patch_ranking)

    x_perturb = torch.zeros_like(x)
    class_idx = model(x.unsqueeze(dim=0)).squeeze(dim=0).argmax(dim=0)
    y0 = model(x_perturb.unsqueeze(dim=0)).squeeze(dim=0)

    logit_buf = torch.zeros(patch_num + 1)
    logit_buf[0] = logit(y0, class_idx)
    # logit.append()

    for index in range(patch_num):
        row, col = patch_ranking[index] // height, patch_ranking[index] % weight
        # print(index, row, col, patch_num)
        x_perturb[:, row * block:(row + 1) * block, col * block:(col + 1) * block] = x[:, row * block:(row + 1) * block, col * block:(col + 1) * block]

        y_perturb = model(x_perturb.unsqueeze(dim=0)).squeeze(dim=0)
        logit_perturb = logit(y_perturb, class_idx)
        logit_buf[index + 1] = logit_perturb

        # print(index/patch_num, row, col, logit_perturb)

    print(logit_buf)
    print(torch.arange(patch_num+1)/patch_num)

    return logit_buf, torch.arange(patch_num+1)/patch_num


def fidelity(model, x, heatmap, block=8, neg=True):
    heatmap_pooling = torch.nn.functional.avg_pool2d(heatmap.unsqueeze(dim=0).unsqueeze(dim=0),
                                                     kernel_size=block, stride=block, padding=0).squeeze(dim=0).squeeze(
        dim=0)
    height, weight = heatmap_pooling.shape

    patch_num = height * weight

    if neg == False:
        patch_ranking = heatmap_pooling.reshape(-1).argsort()  # .reshape(heatmap_pooling.shape)

    else:
        patch_ranking = heatmap_pooling.reshape(-1).argsort(descending=True)  # .reshape(heatmap_pooling.shape)

    # print(patch_ranking)

    x_perturb = torch.zeros_like(x)
    y1 = model(x.unsqueeze(dim=0)).squeeze(dim=0)
    class_idx = y1.argmax(dim=0)
    logit_y1 = logit(y1, class_idx)
    y0 = model(x_perturb.unsqueeze(dim=0)).squeeze(dim=0)

    logit_buf = torch.zeros(patch_num + 1)
    logit_buf[0] = logit_y1 - logit(y0, class_idx)
    # logit.append()

    for index in range(patch_num):
        row, col = patch_ranking[index] // height, patch_ranking[index] % weight
        # print(index, row, col, patch_num)
        x_perturb[:, row * block:(row + 1) * block, col * block:(col + 1) * block] = x[:, row * block:(row + 1) * block,
                                                                                     col * block:(col + 1) * block]
        y_perturb = model(x_perturb.unsqueeze(dim=0)).squeeze(dim=0)
        logit_buf[index + 1] = logit_y1 - logit(y_perturb, class_idx)

        # print(index/patch_num, row, col, logit_perturb)

    # print(logit_buf)
    # print(torch.arange(patch_num + 1) / patch_num)

    return logit_buf, torch.arange(patch_num + 1) / patch_num, logit_buf.mean()


@torch.no_grad()
def faithful_eval(model, x, heatmap, block=8):
    heatmap_pooling = torch.nn.functional.avg_pool2d(heatmap.unsqueeze(dim=0).unsqueeze(dim=0),
                                                     kernel_size=block, stride=block, padding=0).squeeze(dim=0).squeeze(dim=0)
    height, weight = heatmap_pooling.shape

    patch_num = height * weight
    # patch_ranking = heatmap_pooling.reshape(-1).argsort(descending=True)  # .reshape(heatmap_pooling.shape)
    patch_ranking = torch.randperm(patch_num)

    x_perturb = torch.zeros_like(x)
    class_idx = model(x.unsqueeze(dim=0)).squeeze(dim=0).argmax(dim=0)

    deltas = torch.zeros(patch_num)
    baseline_value = model(x_perturb.unsqueeze(dim=0)).squeeze(dim=0)[class_idx]

    for index in range(patch_num):
        row, col = patch_ranking[index] // height, patch_ranking[index] % weight
        # print(index, row, col, patch_num)
        x_perturb[:, row * block:(row + 1) * block, col * block:(col + 1) * block] = x[:, row * block:(row + 1) * block,
                                                                                     col * block:(col + 1) * block]
        y_perturb = model(x_perturb.unsqueeze(dim=0)).squeeze(dim=0)[class_idx]
        cur_value = y_perturb
        deltas[patch_ranking[index]] = cur_value - baseline_value # torch.abs(cur_value - baseline_value)
        baseline_value = cur_value.clone()

        # print(index/patch_num, row, col, logit_perturb)

    # print(heatmap_pooling.reshape(-1))
    # print(deltas)
    faithful = pearsonr_corr(heatmap_pooling.reshape(-1), deltas)

    # print(faithful)

    return faithful



dataset = ImageNetDataSet()
test_sampler = torch.utils.data.RandomSampler(dataset)
test_loader = DataLoader(dataset,
                         batch_size=1,
                         shuffle=False,
                         pin_memory=False,
                         num_workers=0)
                         # sampler=test_sampler)

model = models.resnet18(pretrained=True).eval()

print(len(test_loader))
image_size = 224
N = 512 # 1024
with torch.no_grad():
    for index, (image, image_path) in enumerate(test_loader):

        if index == 10:
            # print(outputs)
            outputs = model(image)
            class_idx = outputs.argmax(dim=1)

            # a = logit(outputs[0], class_idx)
            # print(a)
            # hegsns

            outputs = outputs[0, class_idx]
            outputs0 = model(torch.zeros_like(image))[0, class_idx]
            # image1, image2, mask = rand_crop1(image, batch_size=N)

            print("Predicted Class:", class_idx)

            ig = IntegratedGradients(model)
            heatmap = ig.attribute(image, target=class_idx, baselines=0)
            heatmap = heatmap.squeeze(dim=0).mean(dim=0)
            heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min())

            # heatmap_pooling = torch.nn.functional.avg_pool2d(heatmap.unsqueeze(dim=0).unsqueeze(dim=0),
            #                                                  kernel_size=16, stride=16, padding=0).squeeze(dim=0).squeeze(dim=0)
            # print(heatmap_pooling)

            # logits, ratios = exclude_logit(model, image.squeeze(dim=0), heatmap, block=16)
            # auc_ig = auc(ratios, logits)
            # print("AUC IG:", auc_ig)

            logit_buf, ratios, ave_logit_fidelity = fidelity(model, image.squeeze(dim=0), heatmap, block=16)
            print("Fidelity AUC IG:", ave_logit_fidelity)

            faithful = faithful_eval(model, image.squeeze(dim=0), heatmap, block=32)
            print("Faithfulness IG:", faithful)

            break




# heatmap = np.transpose(heatmap, (1, 2, 0))  # 把channel那一维放到最后
# img = image.squeeze(0)  # plt.imshow()只能接受3-D Tensor，所以也要用image[0]消去batch那一维
# img = (img*255).type(torch.uint8)  # plt.imshow()只能接受3-D Tensor，所以也要用image[0]消去batch那一维
# img = img.numpy()  # FloatTensor转为ndarray
# img = np.transpose(img, (1, 2, 0))  # 把channel那一维放到最后

img = cv2.imread(image_path[0])
transfrom = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(256),
            transforms.CenterCrop(224),
        ])
img = transfrom(img)
img = np.asarray(img)
# img = cv2.resize(img, heatmap.shape, interpolation=cv2.INTER_AREA)

heatmap = (heatmap*255).type(torch.uint8)  # FloatTensor转为ndarray
# print(heatmap[75:150, 75:150])

heatmap = 1-heatmap.unsqueeze(dim=2).repeat(1,1,3).numpy()  # FloatTensor转为ndarray
heatmap[:, :, 0] = 0 # GBR channel
# print(type(img), img.dtype, img.shape)
# print(type(heatmap), heatmap.dtype, heatmap.shape)
heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
# print(heatmap[75:150, 75:150, 0])
# print(heatmap[75:150, 75:150, 1])
# print(heatmap[75:150, 75:150, 2])

result = cv2.addWeighted(img, 0.6, heatmap, 0.4, 0)

# img = transforms.ToPILImage(img) # 自动转换为0-255
# heatmap = transforms.ToPILImage(heatmap) # 自动转换为0-255


# result = img * 0.4 + heatmap * 0.6
# print(result)
# sns.heatmap(result, cmap=plt.get_cmap('jet'))
# plt.imshow(result, cmap=plt.get_cmap('jet'))
plt.imshow(heatmap)


# plt.imshow(img, alpha=0.8)
# sns.heatmap(heatmap, alpha=0.2, cmap=plt.get_cmap('jet'))
# plt.imshow(heatmap, alpha=0.8)
plt.colorbar()
# plt.show()


# plt.plot(ratios, logit_buf)
# plt.show()


# img = np.zeros((224, 224))  # 把channel那一维放到最后
# plt.imshow(img)
# plt.show()

