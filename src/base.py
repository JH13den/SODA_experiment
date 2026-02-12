
from abc import ABC, abstractmethod
import torch

class SODA_base(ABC):

    def __init__(self, sample_num=256, device=torch.device("cpu")):

        self.sample_num = sample_num
        self.origin_output = None
        self.zero_output = None
        self.perturb_input = None
        self.perturb_output = None
        self.mask = None

        self.attr = None
        self.attr_norm = None
        self.device = device

    @abstractmethod
    @torch.no_grad()
    def mask_generation(self, image):

        pass

    @abstractmethod
    @torch.no_grad()
    def attribution(self):

        pass

    @abstractmethod
    @torch.no_grad()
    def explain(self, model, image, reference, label=None):

        pass
