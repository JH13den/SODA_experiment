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


class Permuation_Sampling:

    def __init__(self, sample_num=256, device=torch.device("cpu")):

        self.sample_num = sample_num
        self.origin_output = None
        self.zero_output = None
        self.perturb_input = None
        self.perturb_output = None
        self.mask = None

        self.attr = None
        self.attr_norm = None
        self.location_map = None
        self.device = device


    def set_up(self, input_shape, label):

        self.batch_size, self.feature_num = input_shape
        self.bucket_num = self.sample_num // self.feature_num #
        self.bucket_index = torch.arange(self.bucket_num, device=self.device).reshape(-1, 1, 1).repeat(1, self.batch_size, 1)
        self.batch_index = torch.arange(self.batch_size, device=self.device).repeat(self.bucket_num).reshape(self.bucket_num, self.batch_size, 1)
        # label_perturb_half = label.repeat(1, self.feature_num).reshape(-1, 1).repeat(self.bucket_num, 1)
        self.label_perturb = label.repeat(1, self.feature_num).reshape(-1, 1).repeat(self.bucket_num, 1)
        # print(self.bucket_num)


    def mask_generation(self, x, reference):

        queue = torch.randn((self.bucket_num, self.batch_size, self.feature_num), device=self.device).argsort(dim=2)
        self.mask = torch.zeros((self.bucket_num, self.batch_size, self.feature_num, self.feature_num), device=self.device).type(torch.int)
        for index in range(self.feature_num):
            self.mask[self.bucket_index, self.batch_index, index, queue[:, :, torch.arange(index + 1)]] = 1

        self.mask = self.mask.reshape((-1, self.feature_num))
        self.location_map = queue.argsort(dim=2)  # + torch.arange(bucket_num, device=self.device).reshape(-1, 1, 1) * feature_num # .permute(dims=(0, 2, 1)) #  + torch.arange(bucket_num).unsqueeze(dim=1) * feature_num).T
        origin_input = x.unsqueeze(dim=1).repeat(1,self.feature_num, 1).repeat(self.bucket_num,1,1).reshape(-1, self.feature_num)
        self.perturb_input = origin_input * self.mask + reference * (1 - self.mask)


    def attribution(self):

        # 1, 2, 3, 4, 5
        # 5, 4, 3, 2, 1
        # f(1,2) - f(3,4,5)
        # f(2,3,4,5) - f(1)
        # f(1,2) - f(1) + f(2,3,4,5) - f(3,4,5)

        # group_sv = self.perturb_output[:self.sample_num * self.batch_size//2] - self.perturb_output[self.sample_num * self.batch_size//2:] # sample_num//2, batch_size, 1
        # group_sv = self.perturb_output_pos - self.perturb_output_neg # sample_num//2, batch_size, 1
        # print(group_sv.shape)


        self.perturb_output = self.perturb_output.reshape(-1, self.batch_size, self.feature_num)
        zero_output_bucket = self.zero_output.unsqueeze(dim=0).repeat((self.bucket_num, 1, 1))
        self.perturb_output = torch.cat([zero_output_bucket, self.perturb_output], dim=2)
        group_sv = self.perturb_output[:, :, 1:] - self.perturb_output[:, :, :-1]

        self.attr = torch.zeros((self.batch_size, self.feature_num), device=self.device)
        for feature_idx in range(self.feature_num):
            self.attr[:, [feature_idx]] = group_sv[self.bucket_index, self.batch_index, self.location_map[:, :, [feature_idx]]].mean(dim=0)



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
