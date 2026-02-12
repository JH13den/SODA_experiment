from torch.utils.data import Dataset
import os
import cv2
import torchvision.transforms as transforms
import torch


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

        # print(self.img_path)
        # print(len(self.img_path))

    def __getitem__(self, item):
        # height * width * channel
        img_data = cv2.imread(self.img_path[item])
        img_data = cv2.cvtColor(img_data, cv2.COLOR_BGR2RGB)
        # print(img_data)
        img_data = self.transfrom(img_data)
        return img_data, self.img_path[item]

    def __len__(self):
        return len(self.img_path)



class ExplanationDataSet(Dataset):

    def __init__(self, dir, suffix=".pth.tar"): # 图片路径、注解文件路径、图片尺寸、每个grid cell预测的box数量、类别文件
        fnames = os.listdir(dir)
        fnames.sort()
        self.transfrom = None
        self.items_path = []
        for fname in fnames:
            if fname.endswith(suffix) and fname.startswith("ILSVR"):
                self.items_path.append(os.path.join(dir, fname))

        # print(self.items_path)
        # print(len(self.items_path))

    def __getitem__(self, index):

        item = torch.load(self.items_path[index])
        attr = item["attr"]
        image = item["instance"]
        exp_time = item["total_time"]
        return image, attr, exp_time

    def __len__(self):
        return len(self.items_path)


