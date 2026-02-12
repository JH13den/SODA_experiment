
import torch
import matplotlib.pyplot as plt


import sys, time
sys.path.append("../src")


import argparse




@torch.no_grad()
def main():
    # checkpoint = torch.load("../results/imageNet_resnet50_s_512/eval_result.pth.tar")
    # checkpoint = torch.load("../results/imageNet_resnet50_soda_s_128/eval_result.pth.tar")
    # checkpoint = torch.load("../results/imageNet_resnet50_ig_s_64/eval_result.pth.tar")
    # checkpoint = torch.load("../results/imageNet_resnet50_ig_s_128/eval_result.pth.tar")
    checkpoint = torch.load("../results/imageNet_resnet50_gradcam_s_512/eval_result.pth.tar")
    fidelity_vs_perturb = checkpoint["fidelity_vs_perturb"]
    mask_ratio = checkpoint["mask_ratio"]
    print(fidelity_vs_perturb.shape)
    print(mask_ratio.shape)

    plt.plot(mask_ratio, fidelity_vs_perturb)
    plt.show()



if __name__ == "__main__":

    with torch.no_grad():
        main()


