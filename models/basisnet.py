import torch
import torch.nn as nn
import torch.nn.functional as F

class BasisNet(nn.Module):
    def __init__(self, tucker_rank, img_shape):
        super(BasisNet, self).__init__()
        self.img_shape = img_shape
        self.tucker_rank = tucker_rank
        c, h, w = img_shape
        rank_h, rank_w, rank_c = tucker_rank
        self.encoder = nn.Sequential(
            nn.Conv2d(2 * c, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.Conv2d(64, 96, 3, padding=1),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
            nn.Conv2d(96, 96, 3, padding=1),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
            nn.Conv2d(96, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        self.uh_branch = nn.Sequential(
            nn.Conv1d(256, 256, 3, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Conv1d(256, 128, 1),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, rank_h, 1),
        )
        self.uw_branch = nn.Sequential(
            nn.Conv1d(256, 256, 3, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Conv1d(256, 128, 1),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, rank_w, 1),
        )
        self.uc_branch = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, c * rank_c),
        )

    def forward(self, frames):
        c, h, w = self.img_shape
        rank_c = self.tucker_rank[2]

        x = frames
        feat = self.encoder(x)
        uh_feat = feat.mean(dim=3)
        uh = self.uh_branch(uh_feat)
        uh = uh.permute(0, 2, 1)
        uw_feat = feat.mean(dim=2)
        uw = self.uw_branch(uw_feat)
        uw = uw.permute(0, 2, 1)
        uc_feat = feat.mean(dim=[2, 3])
        uc = self.uc_branch(uc_feat)
        uc = uc.view(-1, c, rank_c)

        return uh, uw, uc