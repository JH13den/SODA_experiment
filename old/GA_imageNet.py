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


# def rand_crop2(image, batch_size=256):
#
#     _, channel, height, weight = image.shape
#
#     xaxis = torch.randint(0, weight, size=(batch_size, 2)).sort(dim=1)[0]
#     yaxis = torch.randint(0, height, size=(batch_size, 2)).sort(dim=1)[0]
#
#     image1, image2 = image.clone().repeat(batch_size,1,1,1), image.clone().repeat(batch_size,1,1,1)
#     mask = torch.zeros(batch_size, height, weight).type(torch.bool)
#
#     for idx in range(batch_size):
#         mask[idx, xaxis[idx, 0]:xaxis[idx, 1], yaxis[idx, 0]:yaxis[idx, 1]] = True
#         image1[idx, :, ~mask[idx]] = 0 # image1.mean()
#         image2[idx, :, mask[idx]] = 0 # image1.mean()
#
#     return image1, image2, mask


def rand_crop1(image, batch_size=256, k=4):

    _, channel, height, weight = image.shape

    patch_height = height//k
    patch_weight = weight//k

    # xaxis = torch.randint(patch_weight, weight-patch_weight, size=(batch_size,))
    # yaxis = torch.randint(patch_height, height-patch_height, size=(batch_size,))
    # xaxis = torch.randint(0, weight, size=(batch_size,))
    # yaxis = torch.randint(0, height, size=(batch_size,))
    xaxis = torch.randint(-patch_weight, weight+patch_weight, size=(batch_size,))
    yaxis = torch.randint(-patch_height, height+patch_height, size=(batch_size,))

    image1, image2 = image.clone().repeat(batch_size,1,1,1), image.clone().repeat(batch_size,1,1,1)
    mask = torch.zeros(batch_size, height, weight).type(torch.bool)

    # xaxis3 = torch.randint(-patch_weight, weight + patch_weight, size=(batch_size,))
    # yaxis3 = torch.randint(-patch_height, height + patch_height, size=(batch_size,))
    # mask3 = torch.zeros(batch_size, height, weight).type(torch.bool)
    # image3 = image.clone().repeat(batch_size, 1, 1, 1)

    for idx in range(batch_size):
        mask[idx, max(0, yaxis[idx]-patch_height):min(height, yaxis[idx]+patch_height),
                    max(0, xaxis[idx]-patch_weight):min(weight, xaxis[idx]+patch_weight)] = True
        image1[idx, :, ~mask[idx]] = 0 # image1.mean() # 0 #
        image2[idx, :, mask[idx]] = 0 # image1.mean() # 0 #

        # mask3[idx, max(0, yaxis3[idx] - patch_height):min(height, yaxis3[idx] + patch_height),
        # max(0, xaxis3[idx] - patch_weight):min(weight, xaxis3[idx] + patch_weight)] = True
        # image3[idx, :, ~mask3[idx]] = 0

    return image1, image2, mask # , image3, mask3


def rand_crop3(image, batch_size=256, k=4):

    _, channel, height, weight = image.shape

    patch_height = height//k
    patch_weight = weight//k

    # xaxis = torch.randint(-patch_weight, weight + patch_weight, size=(batch_size,))
    # yaxis = torch.randint(-patch_height, height + patch_height, size=(batch_size,))
    #
    # image0 = image.clone().repeat(batch_size, 1, 1, 1)
    # mask0 = torch.zeros(batch_size, height, weight).type(torch.bool)
    # for idx in range(batch_size):
    #     mask0[idx, max(0, yaxis[idx] - patch_height):min(height, yaxis[idx] + patch_height),
    #             max(0, xaxis[idx] - patch_weight):min(weight, xaxis[idx] + patch_weight)] = True
    #     image0[idx, :, mask0[idx]] = 0
    # image1 = image0.clone()

    # xaxis = torch.randint(patch_weight, weight-patch_weight, size=(batch_size,))
    # yaxis = torch.randint(patch_height, height-patch_height, size=(batch_size,))
    # xaxis = torch.randint(0, weight, size=(batch_size,))
    # yaxis = torch.randint(0, height, size=(batch_size,))
    xaxis = torch.randint(-patch_weight, weight+patch_weight, size=(batch_size,))
    yaxis = torch.randint(-patch_height, height+patch_height, size=(batch_size,))

    image1 = image.clone().repeat(batch_size,1,1,1)
    mask = torch.zeros(batch_size, height, weight).type(torch.bool)

    for idx in range(batch_size//2):

        mask[idx, max(0, yaxis[idx]-patch_height):min(height, yaxis[idx]+patch_height),
                    max(0, xaxis[idx]-patch_weight):min(weight, xaxis[idx]+patch_weight)] = True

        image1[idx, :, ~mask[idx]] = 0
        mask[idx + batch_size // 2] = ~mask[idx]
        image1[idx + batch_size // 2, :, ~mask[idx + batch_size // 2]] = 0

    # for idx in range(batch_size):
    #
    #     mask[idx, max(0, yaxis[idx]-patch_height):min(height, yaxis[idx]+patch_height),
    #                 max(0, xaxis[idx]-patch_weight):min(weight, xaxis[idx]+patch_weight)] = True
    #
    #     image1[idx, :, ~mask[idx]] = 0

    return image1, mask # , image0


def generate_heatmap(mask, outputs, outputs1, outputs2, outputs0):
    batch_size, height, weight = mask.shape
    heatmap = torch.zeros(height, weight)
    v1 = 1 / 2 * (outputs - outputs2 + outputs1 - outputs0)
    # v2 = 1 / 2 * (outputs - outputs1 + outputs2 - outputs0)

    # v1 = outputs1 - outputs2

    for idx in range(batch_size):

        heatmap[mask[idx]] += v1[idx]
        # heatmap[~mask[idx]] += v2[idx]

    mask_freq = mask.sum(dim=0)
    heatmap /= mask_freq

    # heatmap /= batch_size
    heatmap_normal = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min()) # * 255

    heatmap_pooling = torch.nn.functional.avg_pool2d(heatmap_normal.unsqueeze(dim=0).unsqueeze(dim=0),
                                                     kernel_size=32, stride=32, padding=0).squeeze(dim=0).squeeze(dim=0)
    print(heatmap_pooling)

    return heatmap_normal, heatmap


def generate_heatmap3(mask, outputs, outputs1, outputs0):
    batch_size, height, weight = mask.shape
    v_pos = torch.zeros(height, weight)
    # v_neg = torch.zeros(height, weight)

    for idx in range(batch_size//2):
        v_pos[mask[idx]] += outputs1[idx] - outputs1[idx + batch_size//2]
        # v_pos[mask[idx]] += outputs[idx] + outputs1[idx] - outputs1[idx + batch_size//2] - outputs0
        # v_pos[mask[idx]] += outputs1[idx] # + outputs
        # v_neg[~mask[idx]] -= outputs1[idx] # + outputs
        # print(v_pos[mask[idx]])

    heatmap = v_pos/mask[0:batch_size//2].sum(dim=0)
    # heatmap = v_pos/mask.sum(dim=0) - v_neg/(~mask).sum(dim=0)
    # heatmap = v_pos/batch_size

    # print(mask.shape)
    # print(outputs1)
    # print(v_pos.max())
    # print(heatmap.max(), heatmap.min())

    heatmap[torch.isnan(heatmap)] = 0

    # print(heatmap.max(), heatmap.min())

    heatmap -= (heatmap.sum() - (outputs - outputs0))/(height * weight)
    # heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min())
    heatmap_normal = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min()) # * 255

    heatmap_pooling = torch.nn.functional.avg_pool2d(heatmap_normal.unsqueeze(dim=0).unsqueeze(dim=0),
                                                     kernel_size=32, stride=32, padding=0).squeeze(dim=0).squeeze(dim=0)
    print(heatmap_pooling)

    return heatmap_normal, heatmap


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

    print(patch_ranking)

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

    print(logit_buf)
    print(torch.arange(patch_num + 1) / patch_num)

    return logit_buf, torch.arange(patch_num + 1) / patch_num, logit_buf.mean()


@torch.no_grad()
def faithful_eval(model, x, heatmap, block=8):
    heatmap_pooling = torch.nn.functional.avg_pool2d(heatmap.unsqueeze(dim=0).unsqueeze(dim=0),
                                                     kernel_size=block, stride=block, padding=0).squeeze(dim=0).squeeze(dim=0)
    height, weight = heatmap_pooling.shape

    patch_num = height * weight
    patch_ranking = heatmap_pooling.reshape(-1).argsort(descending=True)  # .reshape(heatmap_pooling.shape)
    # patch_ranking = torch.randperm(patch_num)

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

    print(heatmap_pooling.reshape(-1))
    print(deltas)
    faithful = pearsonr_corr(heatmap_pooling.reshape(-1), deltas)

    print(faithful)

    return faithful




dataset = ImageNetDataSet(imgs_dir="./n02104029")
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
N = 512 # 1024 #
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
            image1, mask = rand_crop3(image, batch_size=N, k=4)

            print("Predicted Class:", class_idx)
            # print(image1.shape)
            # print(image2.shape)

            # outputs = model(image0)[:, class_idx]
            outputs1 = model(image1)[:, class_idx]
            # outputs2 = model(image2)[:, class_idx]
            # outputs3 = model(image3)[:, class_idx]

            # heatmap = generate_heatmap(mask, outputs, outputs1, outputs2, outputs0)
            # heatmap = generate_heatmap2(mask, outputs1, outputs3)
            heatmap, heatmap_raw = generate_heatmap3(mask, outputs, outputs1, outputs0)

            # logits, ratios = exclude_logit(model, image.squeeze(dim=0), heatmap_raw, block=16)
            # logit_buf, ratios, ave_logit_fidelity = fidelity(model, image.squeeze(dim=0), heatmap_raw, block=16)
            # print("Avg Fidelity UNEX:", ave_logit_fidelity)
            # print(heatmap)

            faithful = faithful_eval(model, image.squeeze(dim=0), heatmap_raw, block=32)
            print("Faithfulness UNEX:", faithful)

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
plt.imshow(result, cmap=plt.get_cmap('jet'))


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

