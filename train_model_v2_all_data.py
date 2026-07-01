import os
import random

os.environ['ALBUMENTATIONS_DISABLE_VERSION_CHECK'] = '1'
os.environ['NO_ALBUMENTATIONS_UPDATE'] = '1'

import cv2
import torch
import numpy as np
import torch.nn.functional as F
from torch import multiprocessing as mp
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data.distributed import DistributedSampler
from torch.utils.data import DataLoader, ConcatDataset
from torch.utils.tensorboard import SummaryWriter
from torchvision.utils import make_grid
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import argparse
from dataset.dataset import ForeignObjectDataset

from model import PMFSNetWithDinov3V2
from utils import DiceLoss, CosineLRScheduler
import glob

cv2.ocl.setUseOpenCL(False)
cv2.setNumThreads(0)


class TrainConfig:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, choices=["sam2", "dino", "dpta"], default="dpta",
                        help="dpta表示depth_anything 2")
    parser.add_argument("--train_batch_size", type=int, default=16)
    parser.add_argument("--epoch", type=int, default=32)
    parser.add_argument("--warmup_epoch", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--min_lr_ratio", type=float, default=0.002)
    parser.add_argument("--warmup_lr_ratio", type=float, default=0.01)
    parser.add_argument("--aux_backbone_lr_ratio", type=float, default=1.0)
    parser.add_argument("--ckpt_save_interval", type=int, default=1, help="多少个epoch保存一次checkpoint")
    parser.add_argument("--log_interval_loss", type=int, default=20, help="多少step记录一次loss日志")
    parser.add_argument("--log_interval_visualize", type=int, default=100, help="多少step记录一次可视化日志")
    parser.add_argument("--repeat_ratio", type=int, default=1,
                        help="训练过程中数据被重复多少次；量少且困难的数据应该被重复更多次数,只有USE_VAL_DATA_DURING_TRAINING为True时才有意义")

    parser.add_argument("--train_path", type=str,
                        default="/data/yangjing/projects/CRRC/objectDect/PantographSegmentation_foreign_3d/dataset_for_test/")
    parser.add_argument("--val_path", type=str,
                        default="/data/yangjing/projects/CRRC/objectDect/PantographSegmentation_foreign_3d/dataset_for_test/valid/")
    parser.add_argument("--train_ratio", type=float, default=0.6)

    parser.add_argument("--use_val_data_during_training", action="store_true", help="是否在训练中使用验证集数据")
    parser.add_argument("--skip_spatial_attention", action="store_true")

    # DINOv3 参数
    parser.add_argument("--dinov3_arch", choices=["convnext_tiny", "convnext_small"],
                        type=str, default="convnext_tiny")
    parser.add_argument("--dinov3_ckpt", type=str,
                        default="/data/yangjing/models/DINOv3/DINOv3_ConvNeXT_LVD-1689M/dinov3_convnext_small_pretrain_lvd1689m-296db49d.pth")

    # DepthAnything 参数
    parser.add_argument("--distributed_port", type=str, default="8086")

    # parser.add_argument("--save_result", type=str, default="./results/01_05_bird")
    parser.add_argument("--save_results", type=str, default="./results/all_data/")

    args = parser.parse_args()
    MODEL_TYPE = PMFSNetWithDinov3V2
    SAVE_RESULT = args.save_results + 'results_stage_dinov3_v2/'
    SAVE_CKPT_DIR = args.save_results + 'checkpoints_stage_dinov3_v2'
    LOG_DIR = args.save_results + 'train_log_dinov3_v2'

    NUM_CLASSES = 1
    INPUT_SIZE = (672, 896)

    TRAIN_BATCH_SIZE = args.train_batch_size
    EPOCH = args.epoch
    WARMUP_EPOCH = args.warmup_epoch

    # 训练集划分比例
    TRAIN_RATIO = args.train_ratio
    size_rate = [[0.75, 1, 1.25], [0.25, 0.5, 0.25]]

    LEARNING_RATE = args.lr
    # min_lr = LEARNING_RATE * MIN_LR_RATIO
    MIN_LR_RATIO = args.min_lr_ratio
    # MAX_DATA = 32000
    # warmup_lr初始值为 LEARNING_RATE * WARMUP_LR_RATIO
    WARMUP_LR_RATIO = args.warmup_lr_ratio
    AUX_BACKBONE_LR_RATIO = args.aux_backbone_lr_ratio

    # 多少个epoch存一次ckpt
    CKPT_SAVE_INTERVAL = args.ckpt_save_interval
    # 多少个step写一次loss日志
    LOG_INTERVAL_LOSS = args.log_interval_loss
    # 多少个step写一次可视化日志
    LOG_INTERVAL_VISUALIZE = args.log_interval_visualize

    DISTRIBUTED_ADDR = 'localhost'
    DISTRIBUTED_PORT = args.distributed_port

    # 是否在训练中使用验证集数据
    USE_VAL_DATA_DURING_TRAINING = args.use_val_data_during_training

    VAL_DATASET_CONFIG = [
        {
            # 数据集路径 要求目录下 图像jpg 标注png 一一对应
            'PATH': os.path.join(args.val_path),
            # 'PATH': os.path.join('/data/yangjing/dataset/CRRC/valid/'),
            # 训练过程中数据被重复多少次 数据量少且困难的数据应该被重复更多次数
            # 只有USE_VAL_DATA_DURING_TRAINING为True时 VAL_DATASET_CONFIG中的REPEAT_RATIO才有意义
            'REPEAT_RATIO': args.repeat_ratio
            # 'SAMPLE_NUM': 3 # 选取多少真实异物进行训练
        },
    ]

    train_data_dir = args.train_path
    TRAIN_DATASET_CONFIG = [
        {
            # 数据集路径 要求目录下 图像jpg 标注png 一一对应
            'PATH': os.path.join(train_data_dir, 'train/'),
            # 训练过程中数据被重复多少次 数据量少且困难的数据应该被重复更多次数
            'REPEAT_RATIO': 1,
            'AUG_PROB': 0.8,
            # 共计5970个
            'SAMPLE_NUM': 32 * 16 * 8  # 选取多少合成异物训练
        },
    ]
    N_FRAMES = 8
    H_POS_PATH = "image/"


class Trainer(object):
    def __init__(self, rank, world_size):
        self.config = TrainConfig()
        self.init_distributed(rank, world_size)

        torch.backends.cudnn.benchmark = True

        self.init_datasets()
        self.init_model()
        self.init_writer()
        self.train()
        # self.validate(1)
        self.cleanup()


    def init_distributed(self, rank, world_size):
        self.rank = rank
        self.world_size = world_size
        self.log('Initializing distributed')
        os.environ['MASTER_ADDR'] = self.config.DISTRIBUTED_ADDR
        os.environ['MASTER_PORT'] = self.config.DISTRIBUTED_PORT
        dist.init_process_group("nccl", rank=rank, world_size=world_size)

    def init_datasets(self):
        self.log('Initializing dataset')
        random.seed(3)
        # ===============  自定义dataset加载数据集  =============== #
        # 初始化验证集
        val_dataset_list = []
        train_dirs = []
        for each_dict in self.config.VAL_DATASET_CONFIG:
            img_items = glob.glob(os.path.join(each_dict['PATH'], 'image/*'))
            img_dirs = [item for item in img_items if os.path.isdir(item)]
            img_dirs.sort()

            valid_dirs = img_dirs
            train_dirs.extend(valid_dirs)
            # train_dirs.extend([folder for folder in img_dirs if folder not in valid_dirs])
            # print("Valid dataset len:", len(train_dirs))
            print("Valid dataset used in tarin:", [item.split('/')[-1] for item in train_dirs])

            # 随机选取all_len - each_dict['SAMPLE_NUM'] 个文件夹
            val_dataset_list.append(
                ForeignObjectDataset(image_dirs=valid_dirs,
                                        gt_root=os.path.join(each_dict['PATH'], 'gt/'),
                                        image_size=TrainConfig.INPUT_SIZE,
                                        mode=ForeignObjectDataset.VALID, n_frames=TrainConfig.N_FRAMES,
                                        valid_all=True,
                                        repeat_ratio=each_dict['REPEAT_RATIO'])
            )

        self.valid_dataset = ConcatDataset(val_dataset_list)

        # 初始化训练集
        train_dataset_list = []
        if self.config.USE_VAL_DATA_DURING_TRAINING:
            self.config.TRAIN_DATASET_CONFIG.extend(self.config.VAL_DATASET_CONFIG)

        # todo 目前重复真实数据30倍
        # 合成数据用1000段 真实用3段 1000:90
        train_dirs = train_dirs * (16 * 2)

        for each_dict in self.config.TRAIN_DATASET_CONFIG:
            img_items = glob.glob(os.path.join(each_dict['PATH'], 'image/*'))
            img_dirs = [item for item in img_items if os.path.isdir(item) and item != 'bird']
            img_dirs = sorted(img_dirs)[:-3]

            num_to_sample = each_dict['SAMPLE_NUM']
            if num_to_sample > 0:
                train_dirs.extend(random.sample(img_dirs, num_to_sample))
            else:
                train_dirs.extend(img_dirs)

            train_dataset_list.append(
                # ForeignObjectDataset(image_root, gt_root, json_root, image_size, mode, n_frames, sample_rate,preproc_mode=preproc_mode)
                ForeignObjectDataset(image_dirs=train_dirs,
                                        gt_root=os.path.join(each_dict['PATH'], 'gt/'),
                                        image_size=TrainConfig.INPUT_SIZE,
                                        mode=ForeignObjectDataset.TRAIN, n_frames=TrainConfig.N_FRAMES,
                                        aug_prob=each_dict['AUG_PROB'],
                                        use_real_data=True,  # 是否使用原图像
                                        repeat_ratio=each_dict['REPEAT_RATIO'])
            )
 
        self.train_dataset = ConcatDataset(train_dataset_list)

        # ===============  设置随机seed，加载dataloader  =============== #
        self.datasampler_valid = DistributedSampler(
            dataset=self.valid_dataset,
            rank=self.rank,
            num_replicas=self.world_size,
            shuffle=True)

        self.dataloader_valid = DataLoader(
            dataset=self.valid_dataset,
            batch_size=self.config.TRAIN_BATCH_SIZE,
            # shuffle=False,
            sampler=self.datasampler_valid,
            # prefetch_factor=2,
            num_workers=2,
            pin_memory=True)

        self.datasampler_train = DistributedSampler(
            dataset=self.train_dataset,
            rank=self.rank,
            num_replicas=self.world_size,
            shuffle=True)

        self.dataloader_train = DataLoader(
            dataset=self.train_dataset,
            batch_size=self.config.TRAIN_BATCH_SIZE,
            # shuffle=True,
            sampler=self.datasampler_train,
            persistent_workers=True,
            prefetch_factor=2,
            num_workers=4,
            pin_memory=True,
            worker_init_fn=self.worker_init_fn)

        self.log('Initializing dataset finish')

    def init_model(self):
        # 不同的模型加载
        self.log('Initializing model')
        self.model = PMFSNetWithDinov3V2(
            num_classes=1,
            dinov3_arch=TrainConfig.args.dinov3_arch,
            dinov3_ckpt=TrainConfig.args.dinov3_ckpt,
            skip_spatial_attention=TrainConfig.args.skip_spatial_attention
        ).to(self.rank)

        print(self.model)

        # 修改
        self.model.decoder.apply(self.kaiming_init_3d)
        self.model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(self.model)
        self.model_ddp = DistributedDataParallel(self.model, device_ids=[self.rank], broadcast_buffers=False,
                                                 find_unused_parameters=False)

        self.optimizer = optim.AdamW([
            {'params': self.model.decoder.parameters(), 'lr': self.config.LEARNING_RATE},
        ])
        self.lr_scheduler = CosineLRScheduler(
            self.optimizer,
            t_initial=self.config.EPOCH,
            lr_min=self.config.LEARNING_RATE * self.config.MIN_LR_RATIO,
            t_mul=1.,
            decay_rate=0.1,
            warmup_lr_init=self.config.LEARNING_RATE * self.config.WARMUP_LR_RATIO,
            warmup_t=self.config.WARMUP_EPOCH,
            cycle_limit=1,
            t_in_epochs=True,
            noise_range_t=None,
            noise_pct=0.67,
            noise_std=1.,
            noise_seed=42,
        )
        self.loss_function = DiceLoss()
        self.metric = DiceLoss(dice_mode='metric')

        # 用于可视化过程中的反正则化
        self.imagenet_default_mean = torch.Tensor([0.485, 0.456, 0.406]).view(-1, 1, 1).to(self.rank).unsqueeze(0)
        self.imagenet_default_std = torch.Tensor([0.229, 0.224, 0.225]).view(-1, 1, 1).to(self.rank).unsqueeze(0)

    def init_writer(self):
        self.statistics_dict = None
        self.best_dice = 0.3

        self.set_statistics()

        if self.rank == 0:
            self.log('Initializing writer')
            self.writer = SummaryWriter(self.config.LOG_DIR)

    def set_statistics(self):
        self.statistics_dict = {
            "train": {},
            "valid": {}
        }
        self.statistics_dict["train"]["loss"] = 0.0
        self.statistics_dict["train"]["dice_loss"] = 0.0
        self.statistics_dict["train"]["bce_loss"] = 0.0
        self.statistics_dict["train"]["metric"] = 0.0
        self.statistics_dict["valid"]["metric"] = 0.0
        self.statistics_dict["train"]["count"] = 1
        self.statistics_dict["valid"]["count"] = 1

    @torch.no_grad()
    def update_statistcs(self, x, y, loss=None, mode="train"):
        bs = len(y)
        dice = self.metric(x, y)
        self.statistics_dict[mode]['count'] += bs
        self.statistics_dict[mode]['metric'] += dice * bs
        if mode == "train":
            if isinstance(loss, tuple):
                self.statistics_dict["train"]["loss"] += loss[0].item() * bs
                self.statistics_dict["train"]["dice_loss"] += loss[1].item() * bs
                self.statistics_dict["train"]["bce_loss"] += loss[2].item() * bs
            else:
                self.statistics_dict["train"]["loss"] += loss.item() * bs

        return dice

    @staticmethod
    def denorm(x, mean, std):
        x = x * std + mean
        return x

    @staticmethod
    def worker_init_fn(worker_id):
        worker_seed = torch.initial_seed() % 2 ** 32
        np.random.seed(worker_seed)
        random.seed(worker_seed)

    def kaiming_init_3d(self, m):
        if isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
            if m.bias is not None:
                nn.init.constant_(m.bias.data, 0)
        elif isinstance(m, nn.Conv3d):
            nn.init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
            if m.bias is not None:
                nn.init.constant_(m.bias.data, 0)
        elif isinstance(m, (nn.BatchNorm3d, nn.GroupNorm, nn.InstanceNorm3d)):
            if m.weight is not None:
                nn.init.normal_(m.weight.data, 1.0, 0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias.data, 0.0)

    def train(self):
        self.step = 0
        for epoch in range(1, self.config.EPOCH + 1):
            self.set_statistics()
            if self.rank == 0:
                self.log(f'Training epoch: {epoch}, LR: %s' % self.lr_scheduler._get_lr(epoch)[0])
            self.datasampler_train.set_epoch(epoch)
            self.model.train()
            dist.barrier()
            # train_epoch(epoch)
            for batch_idx, (input_tensor, target, bbox) in enumerate(tqdm(self.dataloader_train)):
                # if batch_idx == self.config.MAX_DATA // self.config.TRAIN_BATCH_SIZE:
                #     break  #删

                # input_tensor, target = input_tensor.cuda(), target.cuda()
                input_tensor = input_tensor.to(self.rank, dtype=torch.float, non_blocking=True)
                target = target.to(self.rank, dtype=torch.long if TrainConfig.NUM_CLASSES > 1 else torch.float,
                                   non_blocking=True)
                bbox = bbox.to(self.rank, dtype=torch.float, non_blocking=True)

                output, roi_gt_3d, roi_x_3d = self.model_ddp(input_tensor, bbox, training=True,
                                                                gt=target.unsqueeze(1))

                # 使用双线性插值（bilinear）放大到输出尺寸
                b, t, c, h, w = output.shape
                output = F.interpolate(
                    output.reshape(b * t, c, h, w),
                    size=(512, 512),
                    mode="bilinear",  # 或 "bicubic"（双三次插值）
                    align_corners=False  # 根据需求调整
                )

                # 恢复原始维度
                output = output.reshape(b, t, c, 512, 512)

                raw_loss = self.loss_function(
                    output,
                    roi_gt_3d.squeeze(1),
                    (epoch / self.config.EPOCH),
                    # (epoch * self.config.MAX_DATA + batch_idx * self.config.TRAIN_BATCH_SIZE) / (self.config.MAX_DATA * self.config.EPOCH),
                    return_detail=self.config.SHOW_LOSS_DETAIL
                )
                dice_loss, sub_loss_dice, sub_loss_bce = raw_loss
        
                # dice_loss /= self.config.UPDATE_WEIGHT_FREQ
                dice_loss.backward()

                # if (batch_idx + 1) % self.config.UPDATE_WEIGHT_FREQ == 0:
                torch.nn.utils.clip_grad_norm_(parameters=self.model.parameters(), max_norm=20., norm_type=2)
                self.optimizer.step()
                self.optimizer.zero_grad()

                # 更新统计信息
                self.update_statistcs(output, roi_gt_3d.squeeze(1), (dice_loss, sub_loss_dice, sub_loss_bce),
                                          mode="train")
 
                # 写日志
                if self.rank == 0 and self.step % self.config.LOG_INTERVAL_LOSS == 0:
                    self.writer.add_scalar('train_total_loss',
                                           self.statistics_dict["train"]["loss"] / self.statistics_dict["train"][
                                               "count"], self.step)
                    print(
                        "epoch:[{:03d}/{:03d}]  total_loss:{:.6f}  dice_loss:{:.6f}  bce_loss:{:.6f}  train_metric:{:.6f}"
                        .format(epoch, self.config.EPOCH - 1,
                                self.statistics_dict["train"]["loss"] / self.statistics_dict["train"]["count"],
                                self.statistics_dict["train"]["dice_loss"] / self.statistics_dict["train"]["count"],
                                self.statistics_dict["train"]["bce_loss"] / self.statistics_dict["train"]["count"],
                                self.statistics_dict["train"]["metric"] / self.statistics_dict["train"]["count"]))
                    self.set_statistics()
                if self.step % self.config.LOG_INTERVAL_VISUALIZE == 0:
                    with torch.no_grad():
                        if self.rank == 0:
                            # 只可视化前四个
                            vis_pred_mask = torch.sigmoid(output).permute(2, 0, 1, 3, 4)
                            # vis_pred_mask = (torch.argmax(output, dim=1, keepdim=True) / (TrainConfig.NUM_CLASSES)).permute(2, 0, 1, 3, 4)
                            vis_gt_mask = (roi_gt_3d / TrainConfig.NUM_CLASSES).permute(2, 0, 1, 3, 4)

                            vis_pred_mask_grids = []
                            vis_gt_mask_grids = []
                            image_grids = []
                            vis_gt_image = roi_x_3d.permute(2, 0, 1, 3, 4)

                            for t in range(TrainConfig.N_FRAMES):  # 遍历每一帧
                                # 当前时间步的所有批次图像 [B, C, H, W]
                                vis_pred_mask_at_t = vis_pred_mask[t]
                                vis_gt_mask_at_t = vis_gt_mask[t]
                                vis_gt_image_at_t = vis_gt_image[t]
                                image_at_t = self.denorm(
                                    vis_gt_image_at_t,
                                    self.imagenet_default_mean,
                                    self.imagenet_default_std
                                )

                                # 垂直堆叠: 将batch_size张图像排成一列
                                vis_pred_mask_vertical_grid = make_grid(vis_pred_mask_at_t[:4], nrow=1)
                                vis_gt_mask_vertical_grid = make_grid(vis_gt_mask_at_t[:4], nrow=1)
                                image_vertical_grid = make_grid(image_at_t[:4], nrow=1)

                                vis_pred_mask_grids.append(vis_pred_mask_vertical_grid)
                                vis_gt_mask_grids.append(vis_gt_mask_vertical_grid)
                                image_grids.append(image_vertical_grid)

                            # 将时间步网格重新排列为多列形式
                            def arrange_in_grid(grid_list, n_columns=8):
                                rows = []
                                # 按列数分块
                                for i in range(0, len(grid_list), n_columns):
                                    row = torch.cat(grid_list[i:i + n_columns], dim=2)  # 水平拼接
                                    rows.append(row)
                                return torch.cat(rows, dim=1)  # 垂直拼接

                            # 创建多列网格
                            vis_pred_mask_grid = arrange_in_grid(vis_pred_mask_grids)
                            vis_gt_mask_grid = arrange_in_grid(vis_gt_mask_grids)
                            image_grid = arrange_in_grid(image_grids)

                            self.writer.add_image('train_mask_pred',
                                                  vis_pred_mask_grid,
                                                  self.step)
                            self.writer.add_image('train_mask_gt',
                                                  vis_gt_mask_grid,
                                                  self.step)
                            self.writer.add_image('train_image',
                                                  image_grid,
                                                  self.step)
                            del vis_pred_mask_grids, vis_gt_mask_grids, image_grids
                            del vis_pred_mask, vis_gt_mask, image_at_t, image_grid, vis_pred_mask_grid, vis_gt_mask_grid
                    dist.barrier()
                self.step += 1
            dist.barrier()

            self.lr_scheduler.step(epoch)
            # 最后两个epoch都要存
            if epoch % self.config.CKPT_SAVE_INTERVAL == 0 or epoch >= self.config.EPOCH - 1:
                self.validate(epoch)
                self.save(epoch)

            print(
                "epoch:[{:03d}/{:03d}]  train_loss:{:.6f}  train_metric:{:.6f}  valid_metric:{:.6f}  best_metric:{:.6f}"
                .format(epoch, self.config.EPOCH - 1,
                        self.statistics_dict["train"]["loss"] / self.statistics_dict["train"]["count"],
                        self.statistics_dict["train"]["metric"] / self.statistics_dict["train"]["count"],
                        self.statistics_dict["valid"]["metric"] / self.statistics_dict["valid"]["count"],
                        self.best_dice))
        self.save(epoch)

    def validate(self, epoch):
        if self.rank == 0:
            self.log(f'Validating at the start of epoch: {epoch}')
            self.datasampler_valid.set_epoch(epoch)
            self.model_ddp.eval()
            val_step = 0
            self.set_statistics()
            with torch.no_grad():
                for input_tensor, target, bbox in tqdm(self.dataloader_valid):
                    input_tensor = input_tensor.to(self.rank, dtype=torch.float, non_blocking=True)
                    target = target.to(self.rank, dtype=torch.float, non_blocking=True)
                    bbox = bbox.to(self.rank, dtype=torch.float, non_blocking=True)
                    output, roi_gt_3d, roi_x_3d = self.model(input_tensor, bbox=bbox, training=True, gt=target.unsqueeze(1))

                    # 使用双线性插值（bilinear）放大到输出尺寸
                    b, t, c, h, w = output.shape
                    output = F.interpolate(
                        output.reshape(b * t, c, h, w),
                        size=(512, 512),
                        mode="bilinear",  # 或 "bicubic"（双三次插值）
                        align_corners=False  # 根据需求调整
                    )

                    # 恢复原始维度
                    output = output.reshape(b, t, c, 512, 512)
                    self.update_statistcs(output, roi_gt_3d.squeeze(1), mode="valid")

                    if val_step != 0:
                        val_step += 1
                        continue

                    # 写日志
                    vis_pred_mask = torch.sigmoid(output).permute(2, 0, 1, 3, 4)
                    vis_gt_mask = (roi_gt_3d / (TrainConfig.NUM_CLASSES)).permute(2, 0, 1, 3, 4)

                    vis_gt_image = roi_x_3d.permute(2, 0, 1, 3, 4)

                    vis_pred_mask_grids = []
                    vis_gt_mask_grids = []
                    image_grids = []
                    for t in range(TrainConfig.N_FRAMES):  # 遍历每一帧
                        # 当前时间步的所有批次图像 [B, C, H, W]
                        vis_pred_mask_at_t = vis_pred_mask[t]
                        vis_gt_mask_at_t = vis_gt_mask[t]
                        image_at_t = self.denorm(vis_gt_image[t],
                                                 self.imagenet_default_mean,
                                                 self.imagenet_default_std)

                        # 垂直堆叠: 将batch_size张图像排成一列
                        vis_pred_mask_vertical_grid = make_grid(vis_pred_mask_at_t[:4], nrow=1)
                        vis_gt_mask_vertical_grid = make_grid(vis_gt_mask_at_t[:4], nrow=1)
                        image_vertical_grid = make_grid(image_at_t[:4], nrow=1)

                        vis_pred_mask_grids.append(vis_pred_mask_vertical_grid)
                        vis_gt_mask_grids.append(vis_gt_mask_vertical_grid)
                        image_grids.append(image_vertical_grid)

                    # 将时间步网格重新排列为多列形式
                    def arrange_in_grid(grid_list, n_columns=8):
                        rows = []
                        # 按列数分块
                        for i in range(0, len(grid_list), n_columns):
                            row = torch.cat(grid_list[i:i + n_columns], dim=2)  # 水平拼接
                            rows.append(row)
                        return torch.cat(rows, dim=1)  # 垂直拼接

                    # 创建多列网格
                    vis_pred_mask_grid = arrange_in_grid(vis_pred_mask_grids)
                    vis_gt_mask_grid = arrange_in_grid(vis_gt_mask_grids)
                    image_grid = arrange_in_grid(image_grids)

                    self.writer.add_image('valid_mask_pred',
                                          vis_pred_mask_grid,
                                          epoch * 100 + val_step)
                    self.writer.add_image('valid_mask_gt',
                                          vis_gt_mask_grid,
                                          epoch * 100 + val_step)
                    self.writer.add_image('valid_image',
                                          image_grid,
                                          epoch * 100 + val_step)
                    del vis_pred_mask_grids, vis_gt_mask_grids, image_grids
                    del vis_pred_mask, vis_gt_mask
                    del vis_pred_mask_grid, vis_gt_mask_grid, image_grid
                    val_step += 1

                metric = self.statistics_dict["valid"]["metric"] / self.statistics_dict["valid"]["count"]
                if epoch is None:
                    print("DICE: ", metric)
                elif metric > self.best_dice:
                    self.best_dice = metric
                    self.save(epoch, metric)
                self.log(f'Validation metric: {metric}')
                self.writer.add_scalar('valid_metric', metric, self.step)
                self.model_ddp.train()
        dist.barrier()

    def save(self, epoch, metric=None):
        if metric is None:
            if self.rank == 0:
                os.makedirs(self.config.SAVE_CKPT_DIR, exist_ok=True)
                torch.save(self.model.state_dict(), os.path.join(self.config.SAVE_CKPT_DIR, f'epoch-{epoch}.pth'))
                self.log('Model saved')
        else:
            if self.rank == 0:
                os.makedirs(self.config.SAVE_CKPT_DIR, exist_ok=True)
                torch.save(self.model.state_dict(),
                           os.path.join(self.config.SAVE_CKPT_DIR, f'{int(self.best_dice.item() * 100)}_{epoch}.pth'))
                self.log(f'Model saved with metric: {metric}')
        # dist.barrier()

    @staticmethod
    def cleanup():
        dist.destroy_process_group()

    def log(self, msg):
        print(f'[GPU{self.rank}] {msg}')


if __name__ == "__main__":
    gpu_num = torch.cuda.device_count()
    mp.spawn(
        Trainer,
        nprocs=gpu_num,
        args=(gpu_num,),
        join=True
    )
