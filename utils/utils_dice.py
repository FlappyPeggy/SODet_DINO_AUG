import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    def __init__(self, dice_mode='loss', eps=1e-6, th=0.):
        super(DiceLoss, self).__init__()
        self.dice_mode = dice_mode
        self.normalization = nn.Sigmoid()
        self.eps = eps
        self.th = th

    def dice(self, input, target, w=None):
        # here we can use standard dice (input + target).sum(-1) or extension (see V-Net) (input^2 + target^2).sum(-1)
        if w is None:
            intersect = (input * target).sum(dim=(-2, -1))
            # if self.dice_mode == 'loss':
            denominator = (input * input + target * target).sum(dim=(-2, -1))
            # elif self.dice_mode == 'metric':
            # denominator = (input + target).sum(dim=(-2, -1))
        else:
            intersect = (input * target * w).sum(dim=(-2, -1))
            denominator = ((input * input + target * target) * w).sum(dim=(-2, -1))
        return (2 * intersect + self.eps) / (denominator + self.eps)

    def bce(self, x, y, w=None):
        bce = -(0.5 * y * torch.log(x + self.eps) * (1 - x) ** 2 + 0.5 * (1 - y) * torch.log(1. + self.eps - x) * x ** 2)
        return (bce * w).sum(dim=(-2, -1)) / w.sum(dim=(-2, -1))

    def forward(self, input, target, schedule=None, return_detail=False):
        # schedule 是一个0~1的值 代表训练进度
        input = self.normalization(input.squeeze(1).float())
        # input 经过sigmoid
        if self.dice_mode == 'metric':
            input = torch.where(input < self.th, torch.zeros_like(input), input)
        target = target.float()

        # dice = self.dice(input, target)
        if self.dice_mode == 'loss':
            # alpha 从 0.5 -> 0.8 线性变化
            alpha = 0.5 if schedule is None else (0.5 + schedule * 0.3)
            w = 4 * torch.abs(F.avg_pool2d(target, kernel_size=15, stride=1, padding=7) - target)
            # return (1-self.dice(input, target, w) + self.bce(input, target, w)).mean()
            # todo dice loss 已经加权重了，bce loss还需要权重吗
            dice_loss = self.dice(input, target, 1 + w * (schedule + 2) / 8)
            assert dice_loss.min() >= 0
            assert dice_loss.max() <= 1
            dice_loss = 1 - dice_loss.mean()
            bce_loss = self.bce(input, target, 1 + w).mean()
            total_loss = bce_loss + alpha * dice_loss
            # print(alpha)
            if return_detail:
                return total_loss, dice_loss, bce_loss
            else:
                return total_loss

        elif self.dice_mode == 'metric':
            return self.dice(input, target).mean()
