import os
import time

import cv2
from PIL import Image
import torch
import torchvision.transforms.v2 as transforms_v2
from torchvision import tv_tensors
import json
import glob
import numpy as np
import random
from pathlib import Path
from torch.utils.data import DataLoader, Dataset

from .foreign_object_data_synthesizer import ForeignObjectDataSynthesizer

IMAGENET_DEFAULT_MEAN = (0.485, 0.456, 0.406)
IMAGENET_DEFAULT_STD = (0.229, 0.224, 0.225)


class ForeignObjectDataset(Dataset):
    CROP_BY_BBOX = 'CROP_BY_BBOX'
    RESIZE_KEEP_RATIO = 'RESIZE_KEEP_RATIO'
    RESIZE_WITH_DISTORTION = 'RESIZE_WITH_DISTORTION'

    TRAIN = 'TRAIN'
    VALID = 'VALID'

    def __init__(self, image_dirs, gt_root, image_size, mode=TRAIN, n_frames=8, aug_prob=0.5,
                 drop_rate=0.1, static_prob=0.2, repeat_ratio=1,
                 valid_all=False, use_real_data=False, max_seq_num_per_video_for_valid=16):

        self.image_size = image_size
        self.mode = mode
        self.n_frame = n_frames
        self.image_list_path = []
        self.gt_list_path = dict()
        self.panto_bbox = []
        self.repeat_ratio = repeat_ratio
        self.valid_all = valid_all
        self.use_real_data = use_real_data

        assert isinstance(self.repeat_ratio, int) and self.repeat_ratio >= 1
        # assert sample_rate == 1, 'sample_rate is no use any more, it must be 1, but get: %s' % sample_rate
        # skip_frame = int(n_frames * sample_rate)

        for imdir in image_dirs:
            frames_one_video = glob.glob(os.path.join(imdir, '*.*'))
            if len(frames_one_video) < n_frames:
                continue
            frames_one_video.sort(key=lambda x: int(x.split('/')[-1].split('.')[0].split('_')[-1]))
            im_video_path = frames_one_video[0].split('/')[-2]

            # (x1, y1, x2, y2)
            bbox = self.load_bboxes('/'.join(imdir.split('/')[:-1]) + '/%s.json' % im_video_path)
            if bbox is None:
                continue

            if self.valid_all:
                print('Valid All!')
                # 50% overlap
                all_seq = []
                all_seq_index = []
                for i, start_idx in enumerate(range(0, len(frames_one_video) - n_frames + 1, n_frames // 2)):
                    all_seq.append([frames_one_video[start_idx + clip_idx] for clip_idx in range(n_frames)])
                    all_seq_index.append(i)
                if len(all_seq) > max_seq_num_per_video_for_valid:
                    all_seq_index = np.random.choice(all_seq_index, size=max_seq_num_per_video_for_valid, replace=False)
                for index in all_seq_index:
                    self.image_list_path.append(all_seq[index])
                    self.panto_bbox.append(bbox)
            else:
                self.image_list_path.append(frames_one_video)
                self.panto_bbox.append(bbox)

        if mode == self.TRAIN:
            self.synthesizer = ForeignObjectDataSynthesizer(
                image_size=image_size, ano_save_path='./ano_src.data',
                frame_len=n_frames, flip_prob=0.5, drop_prob=drop_rate,
                aug_prob=aug_prob, static_prob=static_prob
            )

            # todo 能不能对序列一起做
            self.img_transform = transforms_v2.Compose([
                # 以 0.8 概率启用“在三者中任选其一”的光照/模糊增强
                transforms_v2.RandomApply([
                    transforms_v2.RandomChoice([
                        transforms_v2.RandomGrayscale(p=0.2),
                        transforms_v2.RandomPosterize(bits=4, p=0.33),
                        transforms_v2.GaussianBlur(kernel_size=3)
                    ])
                ], p=0.8),
                transforms_v2.ToDtype(torch.float32, scale=True),  # -> float32, [0,1], CHW
                transforms_v2.Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD),
            ])

            self.gt_transform = transforms_v2.Compose([
                transforms_v2.ToDtype(torch.float32, scale=True),  # -> (1,H,W) float，与你原来行为一致
            ])

            if self.use_real_data:
                assert gt_root is not None
                for index, each_image_list_path in enumerate(self.image_list_path):
                    each_gt_list_path = [
                        path.replace(path.split('/')[-3], 'gt').replace(".jpg", ".png")
                        for path in each_image_list_path
                    ]
                    valid_paths = [str(path) for path in each_gt_list_path if Path(path).exists()]
                    if len(each_gt_list_path) == len(valid_paths):
                        self.gt_list_path[index] = each_gt_list_path
                    else:
                        assert len(valid_paths) == 0, each_gt_list_path
        else:
            assert self.mode == self.VALID, mode
            self.img_transform = transforms_v2.Compose([
                transforms_v2.ToDtype(torch.float32, scale=True),
                transforms_v2.Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD)
            ])
            self.gt_transform = transforms_v2.Compose([
                transforms_v2.ToDtype(torch.float32, scale=True)
            ])

            if gt_root is not None:
                for index, each_image_list_path in enumerate(self.image_list_path):
                    each_gt_list_path = [
                        path.replace(path.split('/')[-3], 'gt').replace(".jpg", ".png")
                        for path in each_image_list_path
                    ]
                    valid_paths = [str(path) for path in each_gt_list_path if Path(path).exists()]
                    if len(each_gt_list_path) == len(valid_paths):
                        self.gt_list_path[index] = each_gt_list_path
                    else:
                        assert len(each_gt_list_path) == 0, each_gt_list_path

        self.real_length = len(self.image_list_path)

    def __getitem__(self, index):
        index = index % self.real_length
        impath = self.image_list_path[index]
        if not self.valid_all:
            start = int(torch.randint(0, len(impath) - self.n_frame + 1, size=(1,)).item())
            impath = impath[start: start + self.n_frame]
        bbox = self.panto_bbox[index]  # x1, y1, x2, y2
        # start_time = time.time()
        if self.mode == self.TRAIN:

            images, bbox = self.loader(impath, bbox=bbox)

            gts = None
            if self.use_real_data and index in self.gt_list_path:
                gt_path = self.gt_list_path[index]
                if not self.valid_all:
                    gt_path = gt_path[start: start + self.n_frame]
                gts, _ = self.loader(gt_path, binary=True, bbox=None)
            # print(images.shape, gts.shape if gts is not None else None)
            if torch.rand(1) < 0.5:
                images = images[:, :, ::-1, :]
                x1, y1, x2, y2 = bbox
                bbox = (self.image_size[1] - x2, y1, self.image_size[1] - x1, y2)
                if gts is not None:
                    gts = gts[:, :, ::-1]

            # 若self.use_mask且存在对应gt图像，gts为load的掩码图像，否则为None
            # 若无加载的真实异常掩码，则进行异物增广
            if gts is None:
                images, gts = self.synthesizer.feed(images, bbox)
        else:
            images, bbox = self.loader(impath, bbox=bbox)
            gt_path = self.gt_list_path[index]
            if not self.valid_all:
                gt_path = gt_path[start: start + self.n_frame]

            gts, _ = self.loader(gt_path, binary=True, bbox=None)

        # end_time = time.time()
        # print('load time cost:', end_time - start_time)

        if bbox is not None:
            x1, y1, x2, y2 = bbox
            w = x2 - x1 + 1
            h = y2 - y1 + 1

            left = max(0, int(x1 - 0.2 * w))
            right = min(self.image_size[1], int(x2 + 0.2 * w))

            up = max(0, int(y1 - 4 * h))
            down = min(int(y2 + 2 * h), self.image_size[0])
            large_bbox = [left, up, right, down]

        # t h w c -> t c h w
        # BGR -> RGB
        images = torch.from_numpy(np.ascontiguousarray(images[:, :, :, [2, 1, 0]])).permute(0, 3, 1, 2).contiguous()
        images = tv_tensors.Video(images)  # tv_tensors.Video
        # t h w c
        gts = torch.from_numpy(np.ascontiguousarray(gts))
        gts = tv_tensors.Mask(gts)

        images = self.img_transform(images)
        gts = self.gt_transform(gts)

        images = images.permute(1, 0, 2, 3).contiguous()
        gts = gts / 255.

        # print(images.shape, gts.shape)
        # 3 t h w 和 t h w
        return images, gts, torch.tensor(large_bbox, dtype=torch.int64)

    @staticmethod
    def load_bboxes(json_path):
        bbox = None
        with open(json_path, 'r', encoding='utf-8') as f:
            panto_count = 0
            data = json.load(f)
            for shape in data['shapes']:
                if shape['label'] == 'Panto' and shape['shape_type'] == 'rectangle':
                    [[x1, y1], [x2, y2]] = shape['points']
                    x1, x2 = sorted([x1, x2])
                    y1, y2 = sorted([y1, y2])
                    if x1 >= x2 or y1 >= y2:
                        print('error label file: %s' % json_path)
                        return None
                    w = x2 - x1 + 1
                    if w < 0.33 * data['imageWidth']:
                        print('too small panto label file: %s' % json_path)
                        return None
                    bbox = (x1, y1, x2, y2)
                    panto_count += 1
            if panto_count != 1:
                print('too many panto label file: %s' % json_path)
                return None
        assert bbox is not None, f"No panto bbox found in {json_path} file"
        return bbox

    def loader(self, path_list, binary=False, bbox=None):
        if binary:
            all_img = np.empty((self.n_frame, self.image_size[0], self.image_size[1]), dtype=np.uint8)
        else:
            all_img = np.empty((self.n_frame, self.image_size[0], self.image_size[1], 3), dtype=np.uint8)
        history_image_shape = None
        for i, path in enumerate(path_list):
            # h w c
            img = cv2.imread(path, 0) if binary else cv2.imread(path)
            # 序列图像 大小必须一致
            assert history_image_shape is None or img.shape == history_image_shape
            history_image_shape = img.shape
            # 只需要算一次size就行了

            if bbox is not None and i == 0:
                scale_h = self.image_size[0] / img.shape[0]
                scale_w = self.image_size[1] / img.shape[1]
                bbox = [int(bbox[0] * scale_w), int(bbox[1] * scale_h),
                        int(bbox[2] * scale_w), int(bbox[3] * scale_h)]

            img = cv2.resize(img, (self.image_size[1], self.image_size[0]), interpolation=cv2.INTER_LINEAR)

            all_img[i] = img
        return all_img, bbox

    def __len__(self):
        assert self.real_length == len(self.image_list_path)
        return len(self.image_list_path) * self.repeat_ratio


if __name__ == "__main__":
    pass
    # if len(glob("./test/image/*/*.*")) == 0:
    #     os.makedirs("./test/image/0/", exist_ok=True)
    #     cap = cv2.VideoCapture('./20200528_03_08_0726_G8888_p1_286_570_205_1726.mp4')
    #     cnt = 0
    #     while True:
    #         ret, frame = cap.read()
    #         if not ret:
    #             break
    #         name = str("%05d" % cnt)+".jpg"
    #         cv2.imwrite("./test/image/0/"+name, cv2.resize(frame[:1520,205:1726], (256,256)))
    #         cnt += 1
    # print("video processed")

    # loader = get_vclip_loader("./test/", 1, 256, 'train', 8)
    # for i, (image, gt, _) in enumerate(loader):
    #     image = (image+1)/2
    #     images, gts = image[0].numpy().transpose((1, 2, 3, 0)), gt[0].numpy()[:, :, :, None]
    #     for j, (im, mask) in enumerate(zip(images, gts)):
    #         cv2.imwrite("./vis/"+str(i)+"_"+str(j)+".jpg", cv2.cvtColor((im*255).astype(np.uint8), cv2.COLOR_BGR2RGB))
    #         cv2.imwrite("./vis/" + str(i) + "_" + str(j) + ".png", (mask*255).astype(np.uint8))

    #     print(image.size(), gt.size())
    # INPUT_SIZE = (672, 896)
    #
    # loader = get_vclip_loader(
    #     "/data/yangjing/projects/CRRC/objectDect/PantographSegmentation_foreign_3d/dataset_for_test/", 1, INPUT_SIZE,
    #     'train', n_frames=8, valid_all=True)
    # for i, (image, gt, _) in enumerate(loader):
    #     image = (image + 1) / 2
    #     images, gts = image[0].numpy().transpose((1, 2, 3, 0)), gt[0].numpy()[:, :, :, None]
    #     for j, (im, mask) in enumerate(zip(images, gts)):
    #         cv2.imwrite(
    #             "/data/yangjing/projects/CRRC/objectDect/PantographSegmentation_foreign_3d/dataset_for_test/vis/" + str(
    #                 i) + "_" + str(j) + ".jpg",
    #             cv2.cvtColor((im * 255), cv2.COLOR_BGR2RGB))
    #         cv2.imwrite(
    #             "/data/yangjing/projects/CRRC/objectDect/PantographSegmentation_foreign_3d/dataset_for_test/vis/" + str(
    #                 i) + "_" + str(j) + ".png", (mask * 255).astype(np.uint8))
    #
    #     print(image.size(), gt.size())
