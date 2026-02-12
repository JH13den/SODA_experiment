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
from old.evaluation import pearsonr_corr
import math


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


def dilate(img, kernel=np.ones((3, 3), dtype=np.uint8), iterations=1):
    dilate = cv2.dilate(img, kernel, iterations=iterations)
    return dilate


def rand_crop(image, perturb_num=256, k=2, clocationmap=None):

    _, channel, height, width = image.shape

    patch_height_half = int(height//(k + k))
    patch_width_half = int(width//(k + k))
    # print(patch_height_half, patch_width_half)

    if clocationmap is not None and clocationmap.sum() > 0:

        # no expanding
        # locationmap_len = int(np.sqrt(clocationmap.sum()).round() // 4)
        # dilate_kernel = np.array([[1, 1, 1], [1, 1, 1], [1, 1, 1]]).astype(np.uint8)
        # clocationmap_np = clocationmap.numpy().astype(np.uint8)
        # clocationmap = dilate(clocationmap_np, dilate_kernel, locationmap_len)
        # clocationmap = torch.from_numpy(clocationmap).type(torch.int)
        #
        # plt.imshow(clocationmap)
        # plt.show()

        # patch_height = locationmap_len
        # patch_width = locationmap_len
        rowmap, colmap = torch.where(clocationmap > 0)
        selected_index = torch.randint(low=0, high=len(rowmap), size=(perturb_num // 2,)) # , device=self.device)
        xaxis, yaxis = colmap[selected_index], rowmap[selected_index]

    else:

        # xaxis = torch.randint(-patch_width_half, width+patch_width_half, size=(perturb_num,))
        # yaxis = torch.randint(-patch_height_half, height+patch_height_half, size=(perturb_num,))
        # xaxis = torch.randint(0, width, size=(perturb_num,))
        # yaxis = torch.randint(0, height, size=(perturb_num,))

        grid_num = torch.ceil(torch.sqrt(torch.tensor(perturb_num // 2))).type(torch.int)
        perturb_num = grid_num.square() * 2
        xaxis = torch.linspace(patch_width_half, width-patch_width_half, grid_num).type(torch.int)
        yaxis = torch.linspace(patch_height_half, height-patch_height_half, grid_num).type(torch.int)
        xaxis, yaxis = torch.meshgrid(xaxis, yaxis)
        xaxis, yaxis = xaxis.reshape(-1), yaxis.reshape(-1)

        # no random sample
        # xaxis += torch.randint(-patch_width_half, patch_width_half, size=(grid_num * grid_num, ))
        # yaxis += torch.randint(-patch_height_half, patch_height_half, size=(grid_num * grid_num, ))


        # print(xaxis)
        # print(yaxis)


    image1 = image.clone().repeat(perturb_num,1,1,1)
    mask = torch.zeros(perturb_num, height, width).type(torch.bool)

    for idx in range(perturb_num//2):

        # print(max(0, xaxis[idx]-patch_width_half), min(width, xaxis[idx]+patch_width_half))
        # print(max(0, yaxis[idx]-patch_height_half), min(height, yaxis[idx]+patch_height_half))

        mask[idx, max(0, yaxis[idx]-patch_height_half):min(height, yaxis[idx]+patch_height_half),
                    max(0, xaxis[idx]-patch_width_half):min(width, xaxis[idx]+patch_width_half)] = True

        image1[idx, :, ~mask[idx]] = 0
        mask[idx + perturb_num // 2] = ~mask[idx]
        image1[idx + perturb_num // 2, :, ~mask[idx + perturb_num // 2]] = 0

    # for idx in range(perturb_num):
    #
    #     mask[idx, max(0, yaxis[idx]-patch_height):min(height, yaxis[idx]+patch_height),
    #                 max(0, xaxis[idx]-patch_width):min(width, xaxis[idx]+patch_width)] = True
    #
    #     image1[idx, :, ~mask[idx]] = 0

    #     plt.imshow(mask[idx])
    #     plt.show()
    #
    # hegsns

    return image1, mask # , image0


def update_attribution(model, image, class_idx, perturb_num=16, k=2, locationmap=None):

    image_pertrub, mask = rand_crop(image, perturb_num=perturb_num, k=k, clocationmap=locationmap)
    perturb_output = model(image_pertrub)[:, class_idx]
    # outputs = model(image)[0, class_idx]
    # outputs0 = model(torch.zeros_like(image))[0, class_idx]

    perturb_num, height, width = mask.shape
    v_pos = torch.zeros(height, width)
    # v_neg = torch.zeros(height, width)

    for idx in range(perturb_num // 2):
        v_pos[mask[idx]] += perturb_output[idx] - perturb_output[idx + perturb_num // 2]

    sample_map = mask[0:perturb_num // 2].sum(dim=0)
    heatmap = v_pos / sample_map
    # heatmap = v_pos/mask.sum(dim=0) - v_neg/(~mask).sum(dim=0)
    # heatmap = v_pos/perturb_num

    heatmap[torch.isnan(heatmap)] = heatmap[~torch.isnan(heatmap)].min()
    # print(heatmap.max(), heatmap.min())

    heatmap_normal = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min())  # * 255

    heatmap_pooling = torch.nn.functional.avg_pool2d(heatmap_normal.unsqueeze(dim=0).unsqueeze(dim=0),
                                                     kernel_size=32, stride=32, padding=0).squeeze(dim=0).squeeze(dim=0)
    return heatmap_normal, heatmap, sample_map


def attribution(model, image, class_idx, perturb_num=16, k_init=2):
    
    _, channel, height, width = image.shape
    k = k_init
    locationmap = None
    attr_ = torch.zeros(height, width)
    sample_map_ = torch.zeros(height, width)
    stage = 3 # int(math.log2(perturb_num) - 1)

    for stage_idx in range(stage):

        perturb_n = perturb_num

        # if stage_idx == stage - 1:
        #     perturb_n = perturb_num // (2 ** stage_idx)
        #
        # else:
        #     perturb_n = perturb_num // (2 ** (stage_idx+1))

        attr_normal, attr, sample_map = update_attribution(model, image, class_idx, perturb_num=perturb_n, k=k, locationmap=locationmap)

        # attr_pooling = torch.nn.functional.avg_pool2d(attr.unsqueeze(dim=0).unsqueeze(dim=0),
        #                                              kernel_size=height//k, stride=1, padding=0).squeeze(dim=0).squeeze(dim=0)

        # mask = (sample_map > 0)
        attr_normal = (attr - attr.min()) / (attr.max() - attr.min())
        # print(attr_normal[sample_map > 0].reshape(-1).sort(descending=True).values)
        ratio = sample_map / (sample_map_ + sample_map)
        ratio[torch.isnan(ratio)] = 0
        # attr_ = (1 - ratio) * attr_ + ratio * attr_normal
        attr_ = (1 - ratio) * attr_ + ratio * attr # not attr_normal

        # if stage_idx == 0:
        #     attr_ = attr_normal
        # else:
        #     ratio = sample_map/(sample_map_ + sample_map)
        #     # ratio[~mask] = 0
        #     # attr_ = (1-ratio) * attr_ + ratio * attr_normal
        #     attr_[mask] = (1-ratio[mask]) * attr_[mask] + ratio[mask] * attr_normal[mask]

        sample_map_ += sample_map

        thd = attr_.reshape(-1).sort(descending=True).values[(sample_map_ > 0).sum() // 4] # cannot be 2
        locationmap = (attr_ > thd).type(torch.int8)
        # print(locationmap.sum())
        #
        # plt.imshow(attr_)
        # plt.show()
        # plt.imshow(attr_normal)
        # plt.show()



        # break

    pp_ks = int(width // (k+k))
    if pp_ks % 2 == 0:
        pp_ks += 1

    pad_op = torch.nn.ReplicationPad2d(padding=(pp_ks // 2, pp_ks // 2, pp_ks // 2, pp_ks // 2))
    attr_pp = torch.nn.functional.avg_pool2d(pad_op(attr_.unsqueeze(dim=0).unsqueeze(dim=0)),
                                             kernel_size=pp_ks, stride=1, padding=0).squeeze(dim=0).squeeze(dim=0)
    attr_normal = (attr_pp - attr_pp.min()) / (attr_pp.max() - attr_pp.min())

    plt.imshow(attr_)
    plt.show()
    plt.imshow(attr_normal)
    plt.show()

    return attr_normal, attr_






# def attribution(model, image, class_idx, perturb_num=256):
#
#     _, channel, height, width = image.shape
#
#     splitaxis = torch.randint(0, width, size=(perturb_num, 1))
#     xaxis = torch.randint(0, width, size=(perturb_num, 2))
#     xaxis = xaxis[torch.arange(perturb_num).unsqueeze(dim=1), (xaxis - splitaxis).argsort(dim=1)]
#
#     image1 = image.clone().unsqueeze(dim=0).repeat(perturb_num, 6, 1, 1, 1)
#     mask = torch.zeros(perturb_num, 6, height, width).type(torch.bool)
#     crop_mode = torch.randint(low=0, high=2, size=(perturb_num,))
#
#     for idx in range(perturb_num):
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
#     for idx in range(perturb_num):
#         for idx2 in range(6):
#             image1[idx, idx2, :, ~mask[idx, idx2]] = 0
#
#     image1 = image1.reshape(-1, channel, height, width)
#     outputs1 = model(image1)[:, class_idx]
#     outputs1 = outputs1.reshape(perturb_num, 6)
#
#     sv1 = outputs1[:, 3] - outputs1[:, 2]  # A+B
#     sv2 = outputs1[:, 4] - outputs1[:, 1]  # A+C
#     sv3 = outputs1[:, 5] - outputs1[:, 0]  # B+C
#
#     v_pos = torch.zeros(height, width)
#     for idx in range(perturb_num):
#         v_pos[mask[idx, 0]] += (sv1[idx] + sv2[idx])/2
#         v_pos[mask[idx, 1]] += (sv1[idx] + sv3[idx])/2
#         v_pos[mask[idx, 2]] += (sv2[idx] + sv3[idx])/2
#
#     heatmap = v_pos/perturb_num
#     heatmap_normal = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min()) # * 255
#
#     return heatmap_normal



def logit(y, idx):

    y_prob = torch.softmax(y, dim=0)[idx]

    return torch.log(y_prob / (1-y_prob+1e-8))

@torch.no_grad()
def exclude_logit(model, x, heatmap, block=8):

    heatmap_pooling = torch.nn.functional.avg_pool2d(heatmap.unsqueeze(dim=0).unsqueeze(dim=0),
                            kernel_size=block, stride=block, padding=0).squeeze(dim=0).squeeze(dim=0)
    height, width = heatmap_pooling.shape

    patch_num = height * width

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
    #     row, col = patch_ranking[index]//height, patch_ranking[index]%width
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
        row, col = patch_ranking[index] // height, patch_ranking[index] % width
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
                                                     kernel_size=block, stride=block, padding=0).squeeze(dim=0).squeeze(dim=0)
    height, width = heatmap_pooling.shape

    patch_num = height * width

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
        row, col = patch_ranking[index] // height, patch_ranking[index] % width
        # print(index, row, col, patch_num)
        x_perturb[:, row * block:(row + 1) * block, col * block:(col + 1) * block] = x[:, row * block:(row + 1) * block,
                                                                                     col * block:(col + 1) * block]
        y_perturb = model(x_perturb.unsqueeze(dim=0)).squeeze(dim=0)
        logit_buf[index + 1] = logit_y1 - logit(y_perturb, class_idx)

        # print(index/patch_num, row, col, logit_perturb)

    # print(logit_buf)
    # print(torch.arange(patch_num + 1) / patch_num)

    return logit_buf, torch.arange(patch_num + 1) / patch_num, logit_buf.mean()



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
N = 512 # 128 # 512 # 1024 #
with torch.no_grad():
    for index, (image, image_path) in enumerate(test_loader):

        if index == 10:
            # print(outputs)
            outputs = model(image)
            class_idx = outputs.argmax(dim=1)

            print("Predicted Class:", class_idx)
            # print(image1.shape)
            # print(image2.shape)

            heatmap_normal, heatmap = attribution(model, image, class_idx)

            # heatmap = generate_heatmap(mask, outputs, outputs1, outputs2, outputs0)
            # heatmap = generate_heatmap2(mask, outputs1, outputs3)
            # heatmap, heatmap_raw = generate_heatmap3(mask, outputs, outputs1, outputs0)

            # logits, ratios = exclude_logit(model, image.squeeze(dim=0), heatmap_raw, block=16)
            # logit_buf, ratios, ave_logit_fidelity = fidelity(model, image.squeeze(dim=0), heatmap_raw, block=16)
            # print("Avg Fidelity UNEX:", ave_logit_fidelity)
            # print(heatmap)

            # faithful = faithful_eval(model, image.squeeze(dim=0), heatmap_raw, block=32)
            # print("Faithfulness UNEX:", faithful)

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

heatmap = (heatmap_normal*255).type(torch.uint8)  # FloatTensor转为ndarray
# print(heatmap[75:150, 75:150])

heatmap = 1-heatmap.unsqueeze(dim=2).repeat(1,1,3).numpy()  # FloatTensor转为ndarray
heatmap[:, :, 0] = 0 # GBR channel
# print(type(img), img.dtype, img.shape)
# print(type(heatmap), heatmap.dtype, heatmap.shape)
heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
# print(heatmap[75:150, 75:150, 0])
# print(heatmap[75:150, 75:150, 1])
# print(heatmap[75:150, 75:150, 2])

result = cv2.addwidthed(img, 0.6, heatmap, 0.4, 0)

# img = transforms.ToPILImage(img) # 自动转换为0-255
# heatmap = transforms.ToPILImage(heatmap) # 自动转换为0-255


# result = (img * 0.6 + heatmap * 0.4).astype(np.int8)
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

