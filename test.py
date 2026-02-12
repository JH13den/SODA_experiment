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
# from old.evaluation import pearsonr_corr
import ipdb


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
        v_pos[mask[idx]] += - outputs1[idx + batch_size//2] # outputs1[idx] - outputs1[idx + batch_size//2]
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


def generate_mask(shape, strt, end, col=True):

    mask = torch.zeros(shape).type(torch.bool)

    if strt == end:
        return mask

    if strt < end:
        mask[:, strt:end] = True
    else:
        mask[:, strt:] = True
        mask[:, :end] = True

    if col == False:
        mask = mask.T

    return mask






# def attribution(model, image, class_idx, batch_size=256):
#
#     _, channel, height, width = image.shape
#
#     splitaxis = torch.randint(0, width, size=(batch_size, 1))
#     xaxis = torch.randint(0, width, size=(batch_size, 2))
#     xaxis = xaxis[torch.arange(batch_size).unsqueeze(dim=1), (xaxis - splitaxis).argsort(dim=1)]
#
#     image1 = image.clone().unsqueeze(dim=0).repeat(batch_size, 6, 1, 1, 1)
#     mask = torch.zeros(batch_size, 6, height, width).type(torch.bool)
#     crop_mode = torch.randint(low=0, high=2, size=(batch_size,))
#
#     for idx in range(batch_size):
#
#         s = splitaxis[idx]
#         t1 = xaxis[idx, 0]
#         t2 = xaxis[idx, 1]
#         col = (crop_mode[idx] == 0)
#         mask[idx, 0, :, :] = generate_mask((height, width), s, t1, col) # A
#         mask[idx, 1, :, :] = generate_mask((height, width), t1, t2, col) # B
#         mask[idx, 2, :, :] = generate_mask((height, width), t2, s, col) # C
#         mask[idx, 3, :, :] = generate_mask((height, width), s, t2, col) # A+B
#         mask[idx, 4, :, :] = generate_mask((height, width), t2, t1, col) # A+C
#         mask[idx, 5, :, :] = generate_mask((height, width), t1, s, col) # B+C
#
#     for idx in range(batch_size):
#         for idx2 in range(6):
#             image1[idx, idx2, :, ~mask[idx, idx2]] = 0
#
#     image1 = image1.reshape(-1, channel, height, width)
#     outputs1 = model(image1)[:, class_idx]
#     outputs1 = outputs1.reshape(batch_size, 6)
#
#     sv1 = outputs1[:, 3] - outputs1[:, 2]  # A+B
#     sv2 = outputs1[:, 4] - outputs1[:, 1]  # A+C
#     sv3 = outputs1[:, 5] - outputs1[:, 0]  # B+C
#
#     v_pos = torch.zeros(height, width)
#     for idx in range(batch_size):
#         v_pos[mask[idx, 0]] += (sv1[idx] + sv2[idx])/2
#         v_pos[mask[idx, 1]] += (sv1[idx] + sv3[idx])/2
#         v_pos[mask[idx, 2]] += (sv2[idx] + sv3[idx])/2
#
#     heatmap = v_pos/batch_size
#     heatmap_normal = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min()) # * 255
#
#     return heatmap_normal






# def logit(y, idx):

#     y_prob = torch.softmax(y, dim=0)[idx]

#     return torch.log(y_prob / (1-y_prob+1e-8))

def logit(y, idx):

    y_prob = torch.gather(torch.softmax(y, dim=1), 1, idx)

    return y_prob

    # return torch.log(y_prob / (1-y_prob+1e-8))


@torch.no_grad()
def fidelity_eval_2d(model, x, heatmap, reference, test_ratio=1, block=32, neg=False, rand_rank=False, device=torch.device("cpu")):
    default_block_size = 16

    heatmap_pooling = torch.nn.functional.avg_pool2d(heatmap.unsqueeze(dim=1),
                        kernel_size=block, stride=block, padding=0).squeeze(dim=1)

    batch_size, height, width = heatmap_pooling.shape
    _, x_channel, x_height, x_width = x.shape
    # patch_num = height * width
    x_reference = x[0] * 0 + reference  # x_channel, x_height, x_width

    patch_num = int(height * width * test_ratio)
    patch_ranking = heatmap_pooling.reshape(batch_size, -1)[:, 0:patch_num].argsort(dim=1, descending=neg)  # .reshape(heatmap_pooling.shape)
    if rand_rank:
        # patch_ranking_topk = patch_ranking[:, 0:patch_num * 3//4]
        # rand_perm_index = torch.randn((batch_size, patch_ranking_topk.shape[1])).argsort(dim=1)
        # patch_ranking_rand = patch_ranking_topk[torch.arange(batch_size).unsqueeze(dim=1), rand_perm_index]
        # patch_ranking = torch.cat([patch_ranking_rand, patch_ranking[:, (patch_num * 3//4):]], dim=1)
        patch_ranking = torch.randn((batch_size, height * width))[:, 0:patch_num].argsort(dim=1)


    # print(patch_ranking)
    with torch.no_grad():
        y1 = model(x)

    class_idx = y1.argmax(dim=1).unsqueeze(dim=1)
    # print(y1.shape, class_idx.shape)
    logit_y1 = logit(y1, class_idx)

    with torch.no_grad():
        y0 = model(x_reference.unsqueeze(dim=0)).repeat(batch_size, 1)

    # fidelity_neg_0 = logit_y1 - logit(y0, class_idx)
    # batch_index = torch.arange(batch_size, device=device).unsqueeze(dim=1)
    x_perturb = x_reference.clone().unsqueeze(dim=0).unsqueeze(dim=0).repeat((batch_size, patch_num, 1, 1, 1))
    # print(x_enhance.shape, x_remove.shape)

    for batch_index in range(batch_size):
        for index in range(patch_num):
            row, col = patch_ranking[batch_index, index] // height, patch_ranking[batch_index, index] % width
            print(index, row, col, patch_num)

            if index >= 1:
                x_perturb[batch_index, index, :, :, :] = x_perturb[batch_index, index - 1, :, :, :].clone()

            x_perturb[batch_index, index, :, row * block:(row + 1) * block, col * block:(col + 1) * block] = \
                x[batch_index, :, row * block:(row + 1) * block, col * block:(col + 1) * block]

    # print(x_perturb.shape)
    x_perturb = x_perturb.reshape(-1, x_channel, x_height, x_width)

    # print(x_perturb.shape)
    with torch.no_grad():
        y_perturb = model(x_perturb)

    class_idx_perturb = class_idx.reshape(batch_size, 1, 1).repeat(1, patch_num, 1).reshape(-1, 1)
    logit_y_perturb = logit(y_perturb, class_idx_perturb)
    logit_y_perturb = logit_y_perturb.reshape((batch_size, patch_num))

    # delt_fidelity = logit_y_perturb[:batch_size] - logit_y_perturb[batch_size:]
    fidelity = logit_y_perturb  # logit_y1 - logit_y_perturb[batch_size:] # f(x_remove)

    # ipdb.set_trace()

    return fidelity

# @torch.no_grad()
# def fidelity_eval_2d(model, x, heatmap, reference, block=16, neg=True, device=torch.device("cpu")):


#     heatmap_pooling = torch.nn.functional.avg_pool2d(heatmap.unsqueeze(dim=1),
#                         kernel_size=block, stride=block, padding=0).squeeze(dim=1)

#     batch_size, height, width = heatmap_pooling.shape
#     _, x_channel, x_height, x_width = x.shape
#     patch_num = height * width
#     x_reference = x[0] * 0 + reference # x_channel, x_height, x_width

#     patch_ranking = heatmap_pooling.reshape(batch_size, -1).argsort(dim=1, descending=True)  # .reshape(heatmap_pooling.shape)

#     # print(patch_ranking)
#     with torch.no_grad():
#         y1 = model(x)

#     class_idx = y1.argmax(dim=1).unsqueeze(dim=1)
#     # print(y1.shape, class_idx.shape)
#     logit_y1 = logit(y1, class_idx)

#     with torch.no_grad():
#         y0 = model(x_reference.unsqueeze(dim=0)).repeat(batch_size, 1)

#     fidelity_neg_0 = logit_y1 - logit(y0, class_idx)
#     # batch_index = torch.arange(batch_size, device=device).unsqueeze(dim=1)
#     x_enhance = x_reference.clone().unsqueeze(dim=0).unsqueeze(dim=0).repeat((batch_size, patch_num, 1, 1, 1))
#     x_remove = x.clone().unsqueeze(dim=1).repeat((1, patch_num, 1, 1, 1))
#     #
#     # print(x_enhance.shape, x_remove.shape)

#     for batch_index in range(batch_size):
#         for index in range(patch_num):
#             print(index, patch_num, batch_size)
#             row, col = patch_ranking[batch_index, index] // height, patch_ranking[batch_index, index] % width
#             # print(index, row, col, patch_num)

#             if index >= 1:
#                 x_enhance[batch_index, index, :, :, :] = x_enhance[batch_index, index - 1, :, :, :].clone()
#                 x_remove[batch_index, index, :, :, :] = x_remove[batch_index, index - 1, :, :, :].clone()

#             x_enhance[batch_index, index, :, row * block:(row + 1) * block, col * block:(col + 1) * block] = \
#                 x[batch_index, :, row * block:(row + 1) * block, col * block:(col + 1) * block]

#             x_remove[batch_index, index, :, row * block:(row + 1) * block, col * block:(col + 1) * block] = \
#                 x_reference[:, row * block:(row + 1) * block, col * block:(col + 1) * block]

#     # print(x_perturb.shape)
#     x_enhance = x_enhance.reshape(-1, x_channel, x_height, x_width)
#     x_remove = x_remove.reshape(-1, x_channel, x_height, x_width)
#     x_perturb = torch.cat([x_enhance, x_remove], dim=0)
#     del x_enhance, x_remove

#     # print(x_perturb.shape)
#     with torch.no_grad():
#         y_perturb = model(x_perturb)

#     class_idx_perturb = class_idx.reshape(batch_size,1,1).repeat(1,patch_num,1).reshape(-1,1).repeat(2,1)
#     logit_y_perturb = logit(y_perturb, class_idx_perturb)
#     logit_y_perturb = logit_y_perturb.reshape((2 * batch_size, patch_num))

#     # delt_fidelity = logit_y_perturb[:batch_size] - logit_y_perturb[batch_size:]
#     fidelity_pos = logit_y1 - logit_y_perturb[batch_size:] # f(x_remove)
#     fidelity_neg = logit_y1 - logit_y_perturb[0:batch_size] # f(x_enhance)

#     # fidelity_pos: f difference with least p% patch. p: 0 ~ 1
#     fidelity_pos = torch.cat([torch.flip(fidelity_pos, dims=[-1]), torch.zeros(batch_size, 1, device=fidelity_pos.device)], dim=1)
#     # fidelity_pos: f difference with most p% patch. p: 0 ~ 1
#     fidelity_neg = torch.cat([fidelity_neg_0, fidelity_neg], dim=1)

#     # logit_y_perturb = torch.cat([-logit_0, delt_fidelity], dim=1)
#     # fidelity_vs_instance = logit_y_perturb.mean(dim=1)
#     # fidelity_vs_perturb = logit_y_perturb.mean(dim=0).unsqueeze(dim=0)

#     # print(fidelity_vs_instance, fidelity_vs_perturb)

#     return fidelity_pos, fidelity_neg # , torch.arange(patch_num + 1) / patch_num


# @torch.no_grad()
# def exclude_logit(model, x, heatmap, block=8):

#     heatmap_pooling = torch.nn.functional.avg_pool2d(heatmap.unsqueeze(dim=0).unsqueeze(dim=0),
#                             kernel_size=block, stride=block, padding=0).squeeze(dim=0).squeeze(dim=0)
#     height, weight = heatmap_pooling.shape

#     patch_num = height * weight

#     # Exclusion
#     # patch_ranking = heatmap_pooling.reshape(-1).argsort(descending=True) # .reshape(heatmap_pooling.shape)
#     # print(patch_ranking)
#     #
#     # x_perturb = x.clone()
#     # y0 = model(x.unsqueeze(dim=0)).squeeze(dim=0)
#     # class_idx = y0.argmax(dim=0)
#     #
#     # logit_buf = torch.zeros(patch_num+1)
#     # logit_buf[0] = logit(y0, class_idx)
#     # # logit.append()
#     #
#     # for index in range(patch_num):
#     #     row, col = patch_ranking[index]//height, patch_ranking[index]%weight
#     #     # print(index, row, col, patch_num)
#     #     x_perturb[:, row*block:(row+1)*block, col*block:(col+1)*block] = 0
#     #
#     #     y_perturb = model(x_perturb.unsqueeze(dim=0)).squeeze(dim=0)
#     #     logit_perturb = logit(y_perturb, class_idx)
#     #     logit_buf[index+1] = logit_perturb

#     # Inclusion
#     patch_ranking = heatmap_pooling.reshape(-1).argsort()  # .reshape(heatmap_pooling.shape)
#     print(patch_ranking)

#     x_perturb = torch.zeros_like(x)
#     class_idx = model(x.unsqueeze(dim=0)).squeeze(dim=0).argmax(dim=0)
#     y0 = model(x_perturb.unsqueeze(dim=0)).squeeze(dim=0)

#     logit_buf = torch.zeros(patch_num + 1)
#     logit_buf[0] = logit(y0, class_idx)
#     # logit.append()

#     for index in range(patch_num):
#         row, col = patch_ranking[index] // height, patch_ranking[index] % weight
#         # print(index, row, col, patch_num)
#         x_perturb[:, row * block:(row + 1) * block, col * block:(col + 1) * block] = x[:, row * block:(row + 1) * block, col * block:(col + 1) * block]

#         y_perturb = model(x_perturb.unsqueeze(dim=0)).squeeze(dim=0)
#         logit_perturb = logit(y_perturb, class_idx)
#         logit_buf[index + 1] = logit_perturb

#         # print(index/patch_num, row, col, logit_perturb)

#     print(logit_buf)
#     print(torch.arange(patch_num+1)/patch_num)

#     return logit_buf, torch.arange(patch_num+1)/patch_num


# def fidelity(model, x, heatmap, block=8, neg=True):

#     heatmap_pooling = torch.nn.functional.avg_pool2d(heatmap.unsqueeze(dim=0).unsqueeze(dim=0),
#                                                      kernel_size=block, stride=block, padding=0).squeeze(dim=0).squeeze(dim=0)
#     height, weight = heatmap_pooling.shape

#     patch_num = height * weight

#     if neg == False:
#         patch_ranking = heatmap_pooling.reshape(-1).argsort()  # .reshape(heatmap_pooling.shape)

#     else:
#         patch_ranking = heatmap_pooling.reshape(-1).argsort(descending=True)  # .reshape(heatmap_pooling.shape)

#     # print(patch_ranking)
#     x_perturb = torch.zeros_like(x)
#     y1 = model(x.unsqueeze(dim=0)).squeeze(dim=0)
#     class_idx = y1.argmax(dim=0)
#     logit_y1 = logit(y1, class_idx)
#     y0 = model(x_perturb.unsqueeze(dim=0)).squeeze(dim=0)

#     logit_buf = torch.zeros(patch_num + 1)
#     logit_buf[0] = logit_y1 - logit(y0, class_idx)
#     # logit.append()

#     for index in range(patch_num):
#         row, col = patch_ranking[index] // height, patch_ranking[index] % weight
#         # print(index, row, col, patch_num)
#         x_perturb[:, row * block:(row + 1) * block, col * block:(col + 1) * block] = x[:, row * block:(row + 1) * block,
#                                                                                      col * block:(col + 1) * block]
#         y_perturb = model(x_perturb.unsqueeze(dim=0)).squeeze(dim=0)
#         logit_buf[index + 1] = logit_y1 - logit(y_perturb, class_idx)

#         # print(index/patch_num, row, col, logit_perturb)

#     # print(logit_buf)
#     # print(torch.arange(patch_num + 1) / patch_num)

#     return logit_buf, torch.arange(patch_num + 1) / patch_num, logit_buf.mean()


# @torch.no_grad()
# def faithful_eval(model, x, heatmap, block=8):
#     heatmap_pooling = torch.nn.functional.avg_pool2d(heatmap.unsqueeze(dim=0).unsqueeze(dim=0),
#                                                      kernel_size=block, stride=block, padding=0).squeeze(dim=0).squeeze(dim=0)
#     height, weight = heatmap_pooling.shape

#     patch_num = height * weight
#     patch_ranking = heatmap_pooling.reshape(-1).argsort(descending=True)  # .reshape(heatmap_pooling.shape)
#     # patch_ranking = torch.randperm(patch_num)

#     x_perturb = torch.zeros_like(x)
#     class_idx = model(x.unsqueeze(dim=0)).squeeze(dim=0).argmax(dim=0)

#     deltas = torch.zeros(patch_num)
#     baseline_value = model(x_perturb.unsqueeze(dim=0)).squeeze(dim=0)[class_idx]

#     for index in range(patch_num):
#         row, col = patch_ranking[index] // height, patch_ranking[index] % weight
#         # print(index, row, col, patch_num)
#         x_perturb[:, row * block:(row + 1) * block, col * block:(col + 1) * block] = x[:, row * block:(row + 1) * block,
#                                                                                      col * block:(col + 1) * block]
#         y_perturb = model(x_perturb.unsqueeze(dim=0)).squeeze(dim=0)[class_idx]
#         cur_value = y_perturb
#         deltas[patch_ranking[index]] = cur_value - baseline_value # torch.abs(cur_value - baseline_value)
#         baseline_value = cur_value.clone()

#             # print(index/patch_num, row, col, logit_perturb)

#     # print(heatmap_pooling.reshape(-1))
#     # print(deltas)
#     faithful = pearsonr_corr(heatmap_pooling.reshape(-1), deltas)

#     # print(faithful)

#     return faithful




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
N = 32 # 128 # 512 # 1024 #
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

            # heatmap = attribution(model, image, class_idx, batch_size=64)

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

            # faithful = faithful_eval(model, image.squeeze(dim=0), heatmap_raw, block=32)
            # print("Faithfulness UNEX:", faithful)

            heatmap_3d = heatmap.unsqueeze(0)
            fidelity_pos_buf = []
            fidelity_pos = fidelity_eval_2d(model, image, heatmap_3d, reference=0, block=16)
            fidelity_pos_buf.append(fidelity_pos)
            fidelity_pos_buf = torch.cat(fidelity_pos_buf, dim=0)

            import matplotlib.pyplot as plt
            plt.plot(fidelity_pos_buf.mean(0))
            plt.savefig("fidelity.png")
            plt.close()
            # # plt.show()

            # hegsns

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
plt.show()


# plt.plot(ratios, logit_buf)
# plt.show()


# img = np.zeros((224, 224))  # 把channel那一维放到最后
# plt.imshow(img)
# plt.show()

