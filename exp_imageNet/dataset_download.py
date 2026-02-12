
import os
import numpy as np
from shutil import copyfile, rmtree

# dataset_dir = "/data/guanchu/ILSVRC2012/val" # tamu datalab3
dataset_dir = "../../../data/ImageNet/val/" # Rice datalab1
target_dir = "./dataset"

print("Scanning the Original Dataset ...")

data_fname_buf = []
dir_buf = []

for index, (dir, subdir, fname_list) in enumerate(os.walk(dataset_dir)):
    dir_buf.extend([dir] * len(fname_list))
    data_fname_buf.extend(fname_list)
    # print(dir, subdir, fname_list)


data_fname_buf = np.array(data_fname_buf)
subset_size = 10000
subset_index = np.random.choice(len(data_fname_buf), subset_size, replace=False)

print("Creating Data Subset ...")
rmtree(target_dir)
os.makedirs(target_dir)
for index in subset_index:
    fname = data_fname_buf[index]
    dir = dir_buf[index]
    source_path = os.path.join(dir, fname)
    target_path = os.path.join(target_dir, fname)

    copyfile(source_path, target_path)

print("Finish Creating a Subset of {} Images in {}".format(subset_size, target_dir))



# import torch
# import torchvision
# import torchvision.transforms as transforms
#
# import time
#
# def load_data(valdir):
#     # Data loading code
#     print("Loading data")
#
#     # auto_augment_policy = getattr(args, "auto_augment", None)
#     # random_erase_prob = getattr(args, "random_erase", 0.0)
#     # dataset = torchvision.datasets.ImageFolder(
#     #     traindir,
#     #     presets.ClassificationPresetTrain(
#     #         crop_size=train_crop_size,
#     #         interpolation=interpolation,
#     #         auto_augment_policy=auto_augment_policy,
#     #         random_erase_prob=random_erase_prob,
#     #     ),
#     # )
#
#     transfrom = transforms.Compose([
#         # transforms.ToPILImage(),
#         transforms.Resize(256),
#         transforms.CenterCrop(224),
#         transforms.ToTensor(),
#         # transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
#     ])
#
#     st = time.time()
#
#     dataset = torchvision.datasets.ImageFolder(
#         valdir,
#         transfrom,
#     )
#
#     print("Took", time.time() - st)
#     print("Creating data loaders")
#
#     # sampler = torch.utils.data.SequentialSampler(dataset)
#     sampler = torch.utils.data.RandomSampler(dataset)
#
#     return dataset, sampler
#
# dataset_dir = "/data/guanchu/ILSVRC2012/val"
# dataset, sampler = load_data(dataset_dir)
#
#
# data_loader = torch.utils.data.DataLoader(
#     dataset, batch_size=256, sampler=sampler, num_workers=4, pin_memory=True
#     )
#
# for i, (image, target) in enumerate(data_loader):
#     # start_time = time.time()
#
#     # print(image.shape, target.shape)
#
#     # print(target)
#     print(image.max(), image.min(), image.dtype)