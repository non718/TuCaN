import os
import glob
import torch
import numpy as np

from torch.utils.data import Dataset

class TensorVideoDataset(Dataset):
    def __init__(self, root, split="train"):
        self.root = root
        self.split = split
        self.file_list = glob.glob(os.path.join(self.root, self.split, "*.mp4"))
        self.sort_file_list()
    
    def __len__(self):
        return len(self.file_list)

    def sort_file_list(self):
        self.file_list.sort(key=lambda x: int(x.split("sample_")[-1].split(".")[0]))

    def __getitem__(self, idx):
        return self.file_list[idx]


class TuckerVideoDataset(Dataset):
    def __init__(self, root, split="train"):
        self.root = root
        self.split = split
        self.file_list = glob.glob(os.path.join(self.root, self.split, "*.pth"))
        self.sort_file_list()
    
    def __len__(self):
        return len(self.file_list)

    def sort_file_list(self):
        self.file_list.sort(key=lambda x: int(x.split("sample_")[-1].split(".")[0]))

    def __getitem__(self, idx):
        pre_processed = torch.load(self.file_list[idx], map_location="cpu")

        frame1 = pre_processed[0]
        frame2 = pre_processed[1]
        frames = torch.cat([frame1, frame2], dim=0)
        condition_core = pre_processed[2]
        gt_core = pre_processed[3]
        factor0 = pre_processed[4]
        factor1 = pre_processed[5]
        factor2 = pre_processed[6]
        factor3 = pre_processed[7]
        data_path = pre_processed[8]
        return frames, condition_core, gt_core, factor0, factor1, factor2, factor3, data_path