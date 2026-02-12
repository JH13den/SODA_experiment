from torch.utils.data import Dataset
import os
import cv2
# import xml.etree.ElementTree as ET
import torch
import torchvision.transforms as transforms
import torchvision.models as models
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
from base import SODA_base
from dataset import ImageNetDataSet
from evaluation import faithful_eval_2d, fidelity_eval_2d
import torchvision.transforms.functional as F

from utils import get_memory_usage, empty_cache, compute_tensor_bytes

class SODA_image(SODA_base):

    def __init__(self, sample_num=256, device=torch.device("cpu"), split=2):

        super().__init__(sample_num=sample_num, device=device)

        self.half_split = 2*split

    def set_up(self, input_shape, label):

        self.batch_size, self.channel, self.height, self.width = input_shape
        self.half_sample_num = self.sample_num//2
        self.label_perturb = label.repeat(self.sample_num, 1)

    def boundary_generation(self):

        # print(self.sample_num * batch_size)
        patch_height = self.height // self.half_split
        patch_weight = self.width // self.half_split

        xaxis = torch.randint(-patch_weight, self.width + patch_weight, size=(self.sample_num//2, self.batch_size,), device=self.device)
        yaxis = torch.randint(-patch_height, self.height + patch_height, size=(self.sample_num//2, self.batch_size,), device=self.device)

        left_boundary = xaxis - patch_weight
        up_boundary = yaxis + patch_height
        right_boundary = xaxis + patch_weight
        down_boundary = yaxis - patch_height

        left_boundary[left_boundary <= 0] = 0
        up_boundary[up_boundary >= self.height] = self.height
        right_boundary[right_boundary >= self.width] = self.width
        down_boundary[down_boundary <= 0] = 0

        grid_x, grid_y = torch.meshgrid(torch.arange(0, self.width, device=self.device), torch.arange(0, self.width, device=self.device))
        grid_x, grid_y = grid_x.reshape((1,1,self.height,self.width)), grid_y.reshape((1,1,self.height,self.width))
        grid_x, grid_y = grid_x.repeat((self.half_sample_num,self.batch_size,1,1)), grid_y.repeat((self.half_sample_num,self.batch_size,1,1))
        # self.mask = torch.zeros(self.sample_num, batch_size, height, width, device=self.device).type(torch.bool)
        # print(down_boundary.reshape(self.sample_num, batch_size, 1, 1))

        # print(xaxis.shape, yaxis.shape)
        # print(left_boundary.shape)
        # print(right_boundary)
        # print(up_boundary)
        # print(down_boundary)

        # self.half_mask = ~((grid_x >= left_boundary.reshape(self.half_sample_num, self.batch_size, 1, 1)) & (grid_x <= right_boundary.reshape(self.half_sample_num, self.batch_size, 1, 1)) &
        #                 (grid_y >= down_boundary.reshape(self.half_sample_num, self.batch_size, 1, 1)) & (grid_y <= up_boundary.reshape(self.half_sample_num, self.batch_size, 1, 1)))

        self.half_mask = ((grid_x >= left_boundary.reshape(self.half_sample_num, self.batch_size, 1, 1)) & (grid_x <= right_boundary.reshape(self.half_sample_num, self.batch_size, 1, 1)) &
                        (grid_y >= down_boundary.reshape(self.half_sample_num, self.batch_size, 1, 1)) & (grid_y <= up_boundary.reshape(self.half_sample_num, self.batch_size, 1, 1)))

        self.half_mask = self.half_mask.type(torch.int8)

        del left_boundary, up_boundary, right_boundary, down_boundary, grid_x, grid_y
        # get_memory_usage(True, self.device)
        # empty_cache(1., self.device)

        # self.mask[self.sample_num * batch_size//2:] = ~self.mask[:self.sample_num * batch_size//2]
        # print(left_boundary.reshape(-1, 1, 1).shape)
        # print(left_boundary[0])
        # print(self.mask.shape)
        # hegsns

    def mask_generation(self, image, reference):


        self.boundary_generation()
        origin_input = image.unsqueeze(dim=0).repeat(self.sample_num, 1, 1, 1, 1).reshape(-1, self.channel, self.height, self.width) # .unsqueeze(dim=0).repeat(self.bucket_num,1,1,1).reshape(-1, self.feature_num)

        # print(origin_input.reshape(self.sample_num, self.batch_size, -1).sum(dim=2))
        # print(self.mask.shape)

        # print(compute_tensor_bytes(origin_input) / (1024**2))
        # print(compute_tensor_bytes(self.half_mask) / (1024**2))
        # print(compute_tensor_bytes(self.mask) / (1024**2))

        mask = torch.cat([self.half_mask, 1-self.half_mask], dim=0).reshape(-1, self.height, self.width)
        self.perturb_input = origin_input * mask.unsqueeze(dim=1).repeat(1, self.channel, 1, 1)

        del origin_input, mask

        # self.perturb_input = F.erase(origin_input, up_boundary, left_boundary, self.erase_height, self.erase_width, 0)

        # for idx in range(self.sample_num // 2):
        #
        #     self.mask[:, :, self.]
        #     self.mask[idx, max(0, yaxis[idx] - patch_height):min(height, yaxis[idx] + patch_height),
        #     max(0, xaxis[idx] - patch_weight):min(weight, xaxis[idx] + patch_weight)] = True
        #
        #     self.perturb_input[idx, :, ~self.mask[idx]] = reference[:, ~self.mask[idx]] # 0
        #     self.mask[idx + self.sample_num // 2] = ~self.mask[idx]
        #     self.perturb_input[idx + self.sample_num // 2, :, ~self.mask[idx + self.sample_num // 2]] = 0

    def attribution(self):

        group_sv = self.perturb_output[:self.half_sample_num * self.batch_size] - self.perturb_output[self.half_sample_num * self.batch_size:] # sample_num//2, batch_size, 1
        group_sv = group_sv.reshape((self.half_sample_num, self.batch_size, 1, 1))

        # print(self.perturb_output)
        # print(self.mask.shape)

        self.attr = (self.half_mask * group_sv).sum(dim=0) / self.half_mask.sum(dim=0)
        self.attr[torch.isnan(self.attr)] = 0

        # mask_output = self.mask * self.perturb_output
        # self.attr = (mask_output[:self.half_sample_num, :, :, :] - mask_output[self.half_sample_num:, :, :, :]).sum(dim=0) / self.mask[:self.half_sample_num, :, :, :].sum(dim=0)
        # self.attr = (self.mask * self.perturb_output).sum(dim=0) / self.mask[:self.half_sample_num, :, :, :].sum(dim=0)
        attr_min = self.attr.min(dim=2)[0].min(dim=1)[0].reshape(-1, 1, 1)
        attr_max = self.attr.max(dim=2)[0].max(dim=1)[0].reshape(-1, 1, 1)
        self.attr_norm = (self.attr - attr_min) / (attr_max - attr_min)

        # print(self.half_mask)
        # print(self.attr)
        # print(self.attr_norm)

        # for idx in range(batch_size):
        #
        #     heatmap = (self.mask[:, idx, :, :] * self.perturb_output[:, idx, :, :]).sum(dim=0)/self.mask[0:self.half_sample_num, idx, :, :].sum(dim=0)
        #     self.attr[idx, :, :] = heatmap
        #     self.attr_norm[idx, :, :] = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min())


    def explain(self, model, image, reference=None, label=None):

        with torch.no_grad():

            if reference == None:
                reference = torch.zeros_like(image, device=self.device)[0:1]
            else:
                reference = reference.unsqueeze(dim=0)

            model.eval()
            self.origin_output = model(image)

            if label == None:
                label = self.origin_output.argmax(dim=1).unsqueeze(dim=1)

            self.set_up(image.shape, label)
            self.origin_output = torch.gather(self.origin_output, 1, label) # self.origin_output[:, label]
            self.mask_generation(image, reference)
            self.zero_output = torch.gather(model(reference).repeat((self.batch_size, 1)), 1, label)
            self.perturb_output = torch.gather(model(self.perturb_input), 1, self.label_perturb)
            self.attribution()

        return self.attr, self.attr_norm, label



class SODA_tabular(SODA_base):

    def __init__(self, sample_num=256, device=torch.device("cpu")):

        super().__init__(sample_num=sample_num, device=device)

        self.location_map = None


    def set_up(self, input_shape, label):

        self.batch_size, self.feature_num = input_shape
        self.bucket_num = self.sample_num // self.feature_num # // 2
        self.bucket_index = torch.arange(self.bucket_num, device=self.device).reshape(-1, 1, 1).repeat(1, self.batch_size, 1)
        self.batch_index = torch.arange(self.batch_size, device=self.device).repeat(self.bucket_num).reshape(self.bucket_num, self.batch_size, 1)
        # label_perturb_half = label.repeat(1, self.feature_num).reshape(-1, 1).repeat(self.bucket_num, 1)
        self.antithetical = self.feature_num * 2

        if self.sample_num >= self.antithetical:
            self.label_perturb = label.repeat(1, self.feature_num).reshape(-1, 1).repeat(self.bucket_num, 1)

        else:
            self.label_perturb = label.repeat(1, self.sample_num//2).reshape(-1, 1).repeat(2, 1)

    def mask_generation(self, x, reference):

        if self.sample_num >= self.antithetical:

            queue_half = torch.randn((self.bucket_num // 2, self.batch_size, self.feature_num), device=self.device).argsort(dim=2)
            queue = torch.cat([queue_half, torch.flip(queue_half, dims=(0,2))], dim=0)  # bucket_num, batch_size, feature_num
            self.mask = torch.zeros((self.bucket_num, self.batch_size, self.feature_num, self.feature_num), device=self.device).type(torch.int)
            for index in range(self.feature_num):
                self.mask[self.bucket_index, self.batch_index, index, queue[:, :, torch.arange(index + 1)]] = 1

            self.mask = self.mask.reshape((-1, self.feature_num))
            self.location_map = queue.argsort(dim=2)  # + torch.arange(bucket_num, device=self.device).reshape(-1, 1, 1) * feature_num # .permute(dims=(0, 2, 1)) #  + torch.arange(bucket_num).unsqueeze(dim=1) * feature_num).T
            origin_input = x.unsqueeze(dim=1).repeat(1,self.feature_num, 1).repeat(self.bucket_num,1,1).reshape(-1, self.feature_num)
            self.perturb_input = origin_input * self.mask + reference * (1 - self.mask)

        else:
            self.mask = torch.randint(low=0, high=2, size=(self.batch_size, self.sample_num//2, self.feature_num), device=self.device).reshape(-1, self.feature_num)
            self.location_map = None
            origin_input = x.unsqueeze(dim=1).repeat(1,self.sample_num//2, 1).reshape(-1, self.feature_num)
            perturb_input_pos = origin_input * self.mask + reference * (1 - self.mask)
            perturb_input_neg = origin_input * (1 - self.mask) + reference * self.mask
            self.perturb_input = torch.cat([perturb_input_pos, perturb_input_neg], dim=0) # 2 * bucket_num * batch_size * feature_num, feature_num

        # print(self.mask[0:10].sum(dim=1))
        # print(origin_input.shape, self.mask.shape, reference.shape)
        # print(origin_input.device, self.mask.device, reference.device)

        # perturb_input_pos = origin_input * self.mask + reference * (1 - self.mask)
        # perturb_input_neg = origin_input * (1 - self.mask) + reference * self.mask
        # self.perturb_input = torch.cat([perturb_input_pos, perturb_input_neg], dim=0) # 2 * bucket_num * batch_size * feature_num, feature_num

    # for bucket_index in range(bucket_num):
    #     for batch_index in range(batch_size):
    #         for index in range(feature_num):
    #             self.mask[bucket_index, batch_index, index, queue[bucket_index, batch_index, torch.arange(index + 1)]] = 1


    def attribution(self):

        # 1, 2, 3, 4, 5
        # 5, 4, 3, 2, 1
        # f(1,2) - f(3,4,5)
        # f(2,3,4,5) - f(1)
        # f(1,2) - f(1) + f(2,3,4,5) - f(3,4,5)

        # group_sv = self.perturb_output[:self.sample_num * self.batch_size//2] - self.perturb_output[self.sample_num * self.batch_size//2:] # sample_num//2, batch_size, 1
        # group_sv = self.perturb_output_pos - self.perturb_output_neg # sample_num//2, batch_size, 1
        # print(group_sv.shape)

        if self.sample_num >= self.antithetical:

            self.perturb_output = self.perturb_output.reshape(-1, self.batch_size, self.feature_num)
            zero_output_bucket = self.zero_output.unsqueeze(dim=0).repeat((self.bucket_num, 1, 1))
            perturb_output_neg = torch.cat([torch.flip(self.perturb_output, dims=(0, 2))[:, :, 1:], zero_output_bucket], dim=2)
            group_sv = self.perturb_output - perturb_output_neg

            self.attr = torch.zeros((self.batch_size, self.feature_num), device=self.device)
            for feature_idx in range(self.feature_num):
                self.attr[:, [feature_idx]] = group_sv[self.bucket_index, self.batch_index, self.location_map[:, :, [feature_idx]]].mean(dim=0)

        else:
            group_sv = self.perturb_output[:self.sample_num * self.batch_size//2] - self.perturb_output[self.sample_num * self.batch_size//2:] # sample_num//2, batch_size, 1
            group_sv = group_sv.reshape(self.batch_size, self.sample_num//2).unsqueeze(dim=2)
            self.mask = self.mask.reshape((self.batch_size, self.sample_num//2, self.feature_num))
            self.attr = (group_sv * self.mask).sum(dim=1)/self.mask.sum(dim=1)
            self.attr -= (self.attr.sum(dim=1).unsqueeze(dim=1) - (self.origin_output - self.zero_output))/self.feature_num


    # for index in range(batch_size):
    #     for feature_idx in range(feature_num):
    #         bucket_index = torch.arange(bucket_num, device=self.device)
    #         self.attr[index, feature_idx] = group_sv[bucket_index, index, self.location_map[bucket_index, index, [feature_idx]]].mean(dim=0)

    def explain(self, model, x, reference, label=None):

        if reference == None:
            reference = torch.zeros_like(x, device=self.device)[0:1]
        else:
            reference = reference.unsqueeze(dim=0)

        model.eval()
        self.origin_output = model(x)

        if label == None:
            label = self.origin_output.argmax(dim=1).unsqueeze(dim=1)

        self.set_up(x.shape, label)
        self.origin_output = torch.gather(self.origin_output, 1, label)
        self.mask_generation(x, reference)
        self.zero_output = torch.gather(model(reference).repeat((self.batch_size, 1)), 1, label)
        self.perturb_output = torch.gather(model(self.perturb_input), 1, self.label_perturb)
        self.attribution()

        return self.attr, self.attr_norm, label



class SODA:

    def __init__(self, data_type="image", sample_num=256, device=torch.device("cpu"), split=2):

        # super().__init__(batch_size=1, sample_num=256, split=2)

        if data_type == "image":
            self.explainer = SODA_image(sample_num=sample_num, device=device, split=split)

        elif data_type == "table":
            self.explainer = SODA_tabular(sample_num=sample_num, device=device)

    def explain(self, model, image, reference, label=None):

        return self.explainer.explain(model, image, reference, label=label)



if __name__ == "__main__":

    # heatmap = np.transpose(heatmap, (1, 2, 0))  # 把channel那一维放到最后
    # img = image.squeeze(0)  # plt.imshow()只能接受3-D Tensor，所以也要用image[0]消去batch那一维
    # img = (img*255).type(torch.uint8)  # plt.imshow()只能接受3-D Tensor，所以也要用image[0]消去batch那一维
    # img = img.numpy()  # FloatTensor转为ndarray
    # img = np.transpose(img, (1, 2, 0))  # 把channel那一维放到最后

    dataset = ImageNetDataSet(imgs_dir="../n02104029")
    test_sampler = torch.utils.data.RandomSampler(dataset)
    test_loader = DataLoader(dataset,
                             batch_size=1,
                             shuffle=False,
                             pin_memory=False,
                             num_workers=0)
    # sampler=test_sampler)

    model = models.resnet18(pretrained=True)
    sample_num = 1024
    explainer = SODA(sample_num=sample_num) # 1024

    print(explainer)
    print(len(test_loader))

    with torch.no_grad():
        for index, (image, image_path) in enumerate(test_loader):

            if index == 10:

                reference = torch.zeros_like(image)[0]

                heatmap, heatmap_norm, _ = explainer.explain(model, image, reference)

                # print(heatmap.max(dim=1)[0].max(dim=1)[0], heatmap.min(dim=1)[0].min(dim=1)[0])
                # logit_buf, ratios, ave_logit_fidelity = fidelity_eval_2d(model, image, heatmap, reference, block=16) # 16
                # print("Avg Fidelity UNEX:", ave_logit_fidelity)
                # # print(heatmap)
                #
                # faithful = faithful_eval_2d(model, image.squeeze(dim=0), heatmap, block=32)
                # print("Faithfulness UNEX:", faithful)

                # plt.plot(logit_buf)
                # plt.show()

                break

    transfrom = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize(256),
        transforms.CenterCrop(224),
    ])

    for img_index, img_path in enumerate(image_path):

        img = cv2.imread(img_path)
        img = transfrom(img)
        img = np.asarray(img)
        # img = cv2.resize(img, heatmap.shape, interpolation=cv2.INTER_AREA)

        # print(heatmap_norm[75:150, 75:150])
        heatmap_norm_ = heatmap_norm[img_index]
        heatmap_norm_ = 1-heatmap_norm_.unsqueeze(dim=2).repeat(1,1,3).numpy()  # FloatTensor转为ndarray
        heatmap_norm_ = (heatmap_norm_ * 255).astype(np.uint8)  # FloatTensor转为ndarray

        print(heatmap_norm_[:, :, 1])
        heatmap_norm_[:, :, 0] = 0 # GBR channel
        # print(type(img), img.dtype, img.shape)
        # print(type(heatmap_norm_), heatmap_norm_.dtype, heatmap_norm_.shape)
        heatmap_norm_ = cv2.applyColorMap(heatmap_norm_, cv2.COLORMAP_JET)
        # print(heatmap_norm_[75:150, 75:150, 0])
        # print(heatmap_norm_[75:150, 75:150, 1])
        # print(heatmap_norm_[75:150, 75:150, 2])

        result = cv2.addWeighted(img, 0.6, heatmap_norm_, 0.4, 0)

        print(type(result))
        # img = transforms.ToPILImage(img) # 自动转换为0-255
        # heatmap_norm_ = transforms.ToPILImage(heatmap_norm_) # 自动转换为0-255

        plt.imshow(result, cmap=plt.get_cmap('jet'))
        plt.savefig("../exp_imageNet/figure/case_study_s" + str(sample_num) + ".png")

        plt.colorbar()
        plt.show()





        # elif self.sample_num == 256:
        #
        #     queue = torch.randn((self.batch_size, self.sample_num//2, self.feature_num), device=self.device).argsort(dim=2)
        #     self.mask = torch.zeros((self.batch_size, self.sample_num//2, self.feature_num), device=self.device).type(torch.int)
        #     for index in range(self.sample_num//2):
        #         self.mask[self.batch_index, index, queue[:, index, 0:index+1]] = 1
        #     self.mask = self.mask.reshape((-1, self.feature_num))
        #     self.location_map = None
        #     origin_input = x.unsqueeze(dim=1).repeat(1,self.sample_num//2, 1).reshape(-1, self.feature_num)

    # def explain(self, model, image, reference=None, label=None):
    #     #
    #     #     if reference == None:
    #     #         reference = torch.zeros_like(image)
    #     #
    #     #     model.eval()
    #     #     self.set_up(image.shape)
    #     #     self.origin_output = model(image)
    #     #
    #     #     if label == None:
    #     #         label = self.origin_output.argmax(dim=1).unsqueeze(dim=1)
    #     #     label_perturb = label.repeat(self.sample_num, 1)
    #     #
    #     #     self.origin_output = torch.gather(self.origin_output, 1, label) # self.origin_output[:, label]
    #     #     self.mask_generation(image, reference)
    #     #     self.zero_output = torch.gather(model(reference), 1, label)
    #     #     self.perturb_output = torch.gather(model(self.perturb_input), 1, label_perturb)
    #     #     self.attribution()
    #     #
    #     #     return self.attr, self.attr_norm


# print(label)
        # print(label_perturb[0:128])
        # print(label_perturb[128:256])
        # print(label_perturb[256:384])
        # print(label_perturb[384:512])
        # hegsns

        # print(self.origin_output.shape, reference.shape)
        # print(self.perturb_input.shape, label.shape)
# batch_size, feature_num = x.shape
# bucket_num = self.sample_num // feature_num // 2
# bucket_range = torch.arange(bucket_num).unsqueeze(dim=1)
# print(index)
# print(queue[:, :, torch.arange(index+1)])
# print(bucket_index)
# print(batch_index)
# print(queue[torch.arange(bucket_num), torch.arange(batch_size), torch.arange(index+1)])
# print(self.mask[bucket_index, batch_index, index, queue[:, :, torch.arange(index+1)]])
    # hegsns
        # print(self.attr)

        # # print(self.perturb_output.shape)
        # # print(group_sv.shape)
        # # print(self.origin_output.shape, self.zero_output.shape)
        # self.attr = torch.zeros((feature_num,))
        #
        # for feature_idx in range(feature_num):
        #     self.attr[feature_idx] = group_sv[self.location_map[feature_idx]].mean()
        #
        # self.attr = self.attr.unsqueeze(dim=0)
        # # print(group_sv[location_map[feature_idx]])
        # # hegsns
        #
        # # Nnormalize
        # self.attr -= (self.origin_output - self.zero_output)

# a = group_sv[, :, :].mean(dim=0)

# print(group_sv[:, 0].shape)
# print(self.location_map[:, :, [feature_idx]])
# a = group_sv[self.location_map[:, :, feature_idx], input_arange].mean(dim=0)
# print(a)

# print(group_sv[self.location_map[:, :, feature_idx], input_arange])
# print(group_sv[self.location_map[:, :, feature_idx], input_arange].mean(dim=1))
# bucket_index = torch.arange(bucket_num, device=self.device).reshape(-1, 1, 1).repeat(1, batch_size, 1)
# batch_index = torch.arange(batch_size, device=self.device).repeat(bucket_num).reshape(bucket_num, batch_size, 1)
# print(group_sv[bucket_index, batch_index, self.location_map[:, :, [feature_idx]]])


# print(group_sv.shape)
# print(self.location_map.shape) # bucket_num, batch_size, feature_num

# self.perturb_output = self.perturb_output.reshape((self.sample_num, batch_size))
# print(self.perturb_output.shape)

# group_sv = (self.origin_output - self.perturb_output[self.sample_num//2:] +
#             self.perturb_output[:self.sample_num//2] - self.zero_output).squeeze(dim=1)
# group_sv = self.perturb_output[:self.sample_num//2] - self.perturb_output[self.sample_num//2:] # sample_num//2, batch_size, 1
# group_sv = group_sv.reshape(batch_size, -1, feature_num)


        # batch_size, feature_num = input_shape
        # bucket_num = self.sample_num // feature_num // 2

        # label_perturb_half = label.repeat(1, feature_num).reshape(-1,1).repeat(bucket_num,1)
        # label_perturb = torch.cat([label_perturb_half, label_perturb_half], dim=0)
        # print(label_perturb.shape)
        # print(self.perturb_input.shape)
        # print(self.perturb_input_pos.shape)
        # print(self.perturb_input_neg.shape)


        # self.perturb_output_pos = torch.gather(model(self.perturb_input_pos), 1, label_perturb_half)
        # self.perturb_output_neg = torch.gather(model(self.perturb_input_neg), 1, label_perturb_half)
        # self.perturb_output = torch.gather(model(self.perturb_input), 1, label_perturb)


        # print(self.perturb_output[0:10])
        # print(self.perturb_output_pos[0:10])
        # print(self.perturb_output[256:266])
        # print(self.perturb_output_neg[0:10])
        # print(self.origin_output.shape, self.zero_output.shape)
        # print(self.perturb_output.shape)
        # print(self.perturb_output[:self.sample_num//2].shape)
        # print(self.perturb_output[self.sample_num//2:].shape)

        # print(self.mask.shape)
        # print(self.mask.sum(dim=1))
        # print(self.perturb_output.shape)
        # print(self.sample_num * batch_size)

       # print(bucket_num)
        # print(batch_size)
        # print(feature_num)
        # print(self.perturb_input.shape)
        # print(self.location_map.shape)
        # hegsns

# def attribution(self, image_shape):
    #
    #     batch_size, height, weight = self.mask.shape
    #     v_pos = torch.zeros(height, weight)
    #
    #     for idx in range(batch_size // 2):
    #         v_pos[self.mask[idx]] += self.perturb_output[idx] - self.perturb_output[idx + batch_size // 2]
    #
    #     self.attr = v_pos / self.mask[0:batch_size // 2].sum(dim=0)
    #     self.attr[torch.isnan(self.attr)] = 0
    #
    #     # print(self.attr.max(), self.attr.min())
    #
    #     self.attr -= (self.attr.sum() - (self.origin_output - self.zero_output)) / (height * weight)
    #     self.attr_norm = (self.attr - self.attr.min()) / (self.attr.max() - self.attr.min())  # * 255
    #
    #     # self.attr_pooling = torch.nn.functional.avg_pool2d(self.attr_normal.unsqueeze(dim=0).unsqueeze(dim=0),
    #     #                                                  kernel_size=32, stride=32, padding=0).squeeze(dim=0).squeeze(dim=0)
    #     # print(self.attr_pooling)

# print(self.mask[:, :, index, :].sum(dim=2))

            # print(self.mask[:, index, :].sum(dim=1))

            # hegsns

# print(origin_input[0:2, 0:5])
        # print(origin_input[126:130, 0:5])
        # print(origin_input[128*3-2:128*3+2, 0:5])
        # print(origin_input[128*4-2:128*4, 0:5])
        # hegsns
        # print(self.mask.shape)
        # print(origin_input.shape)
        # print(reference.shape)
        # self.location_map # bucket_num, batch_size, feature_num


# class Algorithm_graph(SODA_base):

    # TBD.













# def generate_heatmap3(self):
#
#
#     self.sample_num, height, weight = self.mask.shape
#     v_pos = torch.zeros(height, weight)
#
#     for idx in range(self.sample_num // 2):
#         v_pos[self.mask[idx]] += outputs1[idx] - outputs1[idx + self.sample_num // 2]
#
#     heatmap = v_pos / self.mask[0:self.sample_num // 2].sum(dim=0)
#     heatmap[torch.isnan(heatmap)] = 0
#
#     # print(heatmap.max(), heatmap.min())
#
#     heatmap -= (heatmap.sum() - (outputs - outputs0)) / (height * weight)
#     # heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min())
#     heatmap_normal = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min())  # * 255
#
#     heatmap_pooling = torch.nn.functional.avg_pool2d(heatmap_normal.unsqueeze(dim=0).unsqueeze(dim=0),
#                                                      kernel_size=32, stride=32, padding=0).squeeze(dim=0).squeeze(dim=0)
#     # print(heatmap_pooling)
#
#     return heatmap_normal, heatmap
#
#
# def rand_crop1(image, batch_size=256, k=4):
#
#     _, channel, height, weight = image.shape
#
#     patch_height = height//k
#     patch_weight = weight//k
#
#     # xaxis = torch.randint(patch_weight, weight-patch_weight, size=(batch_size,))
#     # yaxis = torch.randint(patch_height, height-patch_height, size=(batch_size,))
#     # xaxis = torch.randint(0, weight, size=(batch_size,))
#     # yaxis = torch.randint(0, height, size=(batch_size,))
#     xaxis = torch.randint(-patch_weight, weight+patch_weight, size=(batch_size,))
#     yaxis = torch.randint(-patch_height, height+patch_height, size=(batch_size,))
#
#     image1, image2 = image.clone().repeat(batch_size,1,1,1), image.clone().repeat(batch_size,1,1,1)
#     mask = torch.zeros(batch_size, height, weight).type(torch.bool)
#
#     # xaxis3 = torch.randint(-patch_weight, weight + patch_weight, size=(batch_size,))
#     # yaxis3 = torch.randint(-patch_height, height + patch_height, size=(batch_size,))
#     # mask3 = torch.zeros(batch_size, height, weight).type(torch.bool)
#     # image3 = image.clone().repeat(batch_size, 1, 1, 1)
#
#     for idx in range(batch_size):
#         mask[idx, max(0, yaxis[idx]-patch_height):min(height, yaxis[idx]+patch_height),
#                     max(0, xaxis[idx]-patch_weight):min(weight, xaxis[idx]+patch_weight)] = True
#         image1[idx, :, ~mask[idx]] = 0 # image1.mean() # 0 #
#         image2[idx, :, mask[idx]] = 0 # image1.mean() # 0 #
#
#         # mask3[idx, max(0, yaxis3[idx] - patch_height):min(height, yaxis3[idx] + patch_height),
#         # max(0, xaxis3[idx] - patch_weight):min(weight, xaxis3[idx] + patch_weight)] = True
#         # image3[idx, :, ~mask3[idx]] = 0
#
#     return image1, image2, mask # , image3, mask3
#
#
# def rand_crop3(image, batch_size=256, k=4):
#
#     _, channel, height, weight = image.shape
#
#     patch_height = height//k
#     patch_weight = weight//k
#
#     # xaxis = torch.randint(-patch_weight, weight + patch_weight, size=(batch_size,))
#     # yaxis = torch.randint(-patch_height, height + patch_height, size=(batch_size,))
#     #
#     # image0 = image.clone().repeat(batch_size, 1, 1, 1)
#     # mask0 = torch.zeros(batch_size, height, weight).type(torch.bool)
#     # for idx in range(batch_size):
#     #     mask0[idx, max(0, yaxis[idx] - patch_height):min(height, yaxis[idx] + patch_height),
#     #             max(0, xaxis[idx] - patch_weight):min(weight, xaxis[idx] + patch_weight)] = True
#     #     image0[idx, :, mask0[idx]] = 0
#     # image1 = image0.clone()
#
#     # xaxis = torch.randint(patch_weight, weight-patch_weight, size=(batch_size,))
#     # yaxis = torch.randint(patch_height, height-patch_height, size=(batch_size,))
#     # xaxis = torch.randint(0, weight, size=(batch_size,))
#     # yaxis = torch.randint(0, height, size=(batch_size,))
#     xaxis = torch.randint(-patch_weight, weight+patch_weight, size=(batch_size,))
#     yaxis = torch.randint(-patch_height, height+patch_height, size=(batch_size,))
#
#     image1 = image.clone().repeat(batch_size,1,1,1)
#     mask = torch.zeros(batch_size, height, weight).type(torch.bool)
#
#     for idx in range(batch_size//2):
#
#         mask[idx, max(0, yaxis[idx]-patch_height):min(height, yaxis[idx]+patch_height),
#                     max(0, xaxis[idx]-patch_weight):min(weight, xaxis[idx]+patch_weight)] = True
#
#         image1[idx, :, ~mask[idx]] = 0
#         mask[idx + batch_size // 2] = ~mask[idx]
#         image1[idx + batch_size // 2, :, ~mask[idx + batch_size // 2]] = 0
#
#     # for idx in range(batch_size):
#     #
#     #     mask[idx, max(0, yaxis[idx]-patch_height):min(height, yaxis[idx]+patch_height),
#     #                 max(0, xaxis[idx]-patch_weight):min(weight, xaxis[idx]+patch_weight)] = True
#     #
#     #     image1[idx, :, ~mask[idx]] = 0
#
#     return image1, mask # , image0


# def generate_heatmap(mask, outputs, outputs1, outputs2, outputs0):
#     batch_size, height, weight = mask.shape
#     heatmap = torch.zeros(height, weight)
#     v1 = 1 / 2 * (outputs - outputs2 + outputs1 - outputs0)
#     # v2 = 1 / 2 * (outputs - outputs1 + outputs2 - outputs0)
#
#     # v1 = outputs1 - outputs2
#
#     for idx in range(batch_size):
#
#         heatmap[mask[idx]] += v1[idx]
#         # heatmap[~mask[idx]] += v2[idx]
#
#     mask_freq = mask.sum(dim=0)
#     heatmap /= mask_freq
#
#     # heatmap /= batch_size
#     heatmap_normal = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min()) # * 255
#
#     heatmap_pooling = torch.nn.functional.avg_pool2d(heatmap_normal.unsqueeze(dim=0).unsqueeze(dim=0),
#                                                      kernel_size=32, stride=32, padding=0).squeeze(dim=0).squeeze(dim=0)
#     print(heatmap_pooling)
#
#     return heatmap_normal, heatmap





# plt.plot(ratios, logit_buf)
# plt.show()


# img = np.zeros((224, 224))  # 把channel那一维放到最后
# plt.imshow(img)
# plt.show()

