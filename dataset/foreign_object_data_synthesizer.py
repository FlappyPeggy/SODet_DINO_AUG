import math
import os

import cv2
import pickle
import numpy as np


class ForeignObjectDataSynthesizer(object):
    DYNAMIC = 'DYNAMIC'
    STATIC = 'STATIC'
    ANO_PATCH_SIZE = (256, 256)

    def __init__(
            self, image_size=(224, 224), frame_len=8, ano_save_path='./ano.data',
            aug_prob=0.5, flip_prob=0.5, drop_prob=0.15, static_prob=0.2,
    ):
        self.ano = [[], []]  # 火花、鸟等非悬挂物;  悬挂物
        # ano中每个list由三元组组成 img mask 和 roi 前两者尺寸为256*256*3（0-255 int） 256*256（0-1 float）
        # img似乎是bgr的
        # roi是上述img和mask中贴块目标的bbox 形式为  y1 y2 x1 x2
        self.image_size = image_size
        self.aug_prob = aug_prob
        self.flip_prob = flip_prob
        self.drop_prob = drop_prob
        self.static_prob = static_prob
        self.frame_len = frame_len
        self.cut_remain_ratio = [0.6, 0.7, 0.8, 0.9, 1.]
        self.non_hanging_patch_sample_list = [0] * 3 + [1] * 5 + [2, 3]  # 火花、鸟等非悬挂物的最大数量 每帧出现概率权重
        self.non_hanging_patch_sample_list_length = len(self.non_hanging_patch_sample_list)

        self.ano_save_name = os.path.abspath(ano_save_path)
        assert os.path.isfile(self.ano_save_name), "ano file not exist! %s" % self.ano_save_name

        self.load_ano()

        self.mask_acc = np.zeros((frame_len, image_size[0], image_size[1], 1), dtype=np.float32)
        self.img_acc = np.zeros((frame_len, image_size[0], image_size[1], 3), dtype=np.float32)


    def load_ano(self):
        with open(self.ano_save_name, 'rb') as f:
            raw_ano = pickle.load(f)
        for cls, ano in enumerate(raw_ano):
            for i in range(len(ano)):
                y1, y2, x1, x2 = ano[i][2]
                assert y2 > y1 and x2 > x1

                assert ano[i][0].shape[:2] == ano[i][1].shape == self.ANO_PATCH_SIZE
                self.ano[cls].append(
                    (ano[i][0][max(0, y1 - 7):y2 + 7, x1:x2, :],
                     ano[i][1][max(0, y1 - 7):y2 + 7, x1:x2].astype(np.float32))
                )
                # self.ano[cls].append(
                #     (ano[i][0],
                #      ano[i][1].astype(np.float32))
                # )

    def trans_ano(self, ano, deform_type, flip=False):
        if deform_type == self.DYNAMIC:
            # momentum_roll对原始数据安全 color_affine不安全
            ano = self.adjust_scale(
                self.adjust_color(
                    self.cut_anomaly(
                        self.momentum_roll(ano)),
                )
            )
        elif deform_type == self.STATIC:
            ano = self.affine((ano[0][None].copy(), ano[1][None].copy()))

        if flip:
            return ano[0][:, :, ::-1, :], ano[1][:, :, ::-1]
        return ano

    @staticmethod
    def update_roi_by_affine(roi, rotation_matrix, img_shape=None, dx=0, dy=0):
        """
        用 4 个角点经过仿射矩阵 rotation_matrix 计算仿射后的 ROI（再叠加 dx,dy 平移）。
        约定:
          - roi = (y1, y2, x1, x2)  （全图坐标）
          - rotation_matrix   = cv2.getRotationMatrix2D(center=(w*0.5, h*0.5), angle, scale)  # 以 ROI 局部坐标为基准
          - warp dsize = (w, h) 与 ROI 尺寸一致
          - dx, dy 是你后续“贴回整图”的小幅平移（水平/垂直），这里一并计入 bbox
          - img_shape = (H, W)（可选，用于最后做全图裁剪）
        返回:
          (new_y1, new_y2, new_x1, new_x2)  # 仍是全图坐标
        """
        y1, y2, x1, x2 = map(float, roi)
        h = y2 - y1
        w = x2 - x1
        if h <= 0 or w <= 0:
            return roi

        # ROI 局部四个角点（连续坐标，取 0..w-1 / 0..h-1 更贴近像素中心）
        corners = np.array([
            [0.0, 0.0, 1.0],  # (x1,y1) 相对 ROI
            [w - 1, h - 1, 1.0],  # (x2,y2)
            [0.0, h - 1, 1.0],  # (x1,y2)
            [w - 1, 0.0, 1.0],  # (x2,y1)
        ], dtype=np.float32)  # 4×3

        # 仿射到 ROI 局部坐标系的目标位置（形状 4×2）
        dst = corners @ rotation_matrix.T  # -> (4,2)
        xs_local = dst[:, 0]
        ys_local = dst[:, 1]

        # 截断到 ROI 输出平面的有效范围 [0, w) × [0, h)（warpAffine 的 dsize）
        xs_local = np.clip(xs_local, 0.0, max(0.0, w - 1.0))
        ys_local = np.clip(ys_local, 0.0, max(0.0, h - 1.0))

        # 转回“全图坐标”，并叠加贴回的位移 dx,dy
        xs = xs_local + x1 + dx
        ys = ys_local + y1 + dy

        new_x1 = math.ceil(xs.min())
        new_x2 = math.ceil(xs.max()) + 1  # 右/下边界按半开区间处理，可与切片一致
        new_y1 = math.ceil(ys.min())
        new_y2 = math.ceil(ys.max()) + 1

        # 最后（可选）按全图 H×W 做裁剪
        if img_shape is not None:
            img_h, img_w = img_shape
            new_y1 = max(0, min(new_y1, img_h))
            new_y2 = max(0, min(new_y2, img_h))
            new_x1 = max(0, min(new_x1, img_w))
            new_x2 = max(0, min(new_x2, img_w))

        return new_y1, new_y2, new_x1, new_x2

    @staticmethod
    def warp_affine_keep_all(patch_img, patch_mask, rotation_matrix,
                             inter_img=cv2.INTER_LINEAR, inter_mask=cv2.INTER_LINEAR,
                             border_value_img=(0, 0, 0), border_value_mask=(0,)):
        """
        对裁切好的补丁做任意仿射，自动扩大画布并加入平移补偿，保证不裁剪。
        输入:
          patch_img : (H,W,3) uint8 (BGR)
          patch_mask: (H,W) / (H,W,1) 任意类型，自动归一化到[0,1]
          rotation_matrix         : 2x3 仿射矩阵（以补丁坐标(0,0)左上为原点）
        返回:
          out_img : (H',W',3) uint8
          out_mask: (H',W')   float32[0,1]
          M_adj   : 2x3       加了平移补偿后的矩阵（可直接重用）
          offset  : (min_y, min_x) 旋转后外接框相对原补丁左上角的连续偏移
                   若原补丁在整图放在 (Y0,X0)，则新左上角 = (Y0 + floor(min_y), X0 + floor(min_x))
        """
        path_h, patch_w = patch_img.shape[:2]

        # 1) 计算四角经过 rotation_matrix 的位置
        corners = np.array([
            [0, 0, 1],
            [patch_w - 1, 0, 1],
            [0, path_h - 1, 1],
            [patch_w - 1, path_h - 1, 1],
        ], dtype=np.float32)  # (4,3)
        dst = corners @ rotation_matrix.T  # (4,2)
        xs, ys = dst[:, 0], dst[:, 1]
        min_x, max_x = float(xs.min()), float(xs.max())
        min_y, max_y = float(ys.min()), float(ys.max())

        # 2) 平移补偿: 把最小坐标平到 >=0
        tx = -min_x
        ty = -min_y
        adjusted_matrix = rotation_matrix.copy()
        adjusted_matrix[0, 2] += tx
        adjusted_matrix[1, 2] += ty

        # 3) 新画布尺寸
        new_w = max(1, int(math.ceil(max_x - min_x)))
        new_h = max(1, int(math.ceil(max_y - min_y)))

        # 4) 仿射变换（图像 & 掩码）
        out_img = cv2.warpAffine(
            patch_img, adjusted_matrix, (new_w, new_h),
            flags=inter_img,
            borderMode=cv2.BORDER_CONSTANT, borderValue=border_value_img
        )
        out_mask = cv2.warpAffine(
            patch_mask, adjusted_matrix, (new_w, new_h),
            flags=inter_mask,
            borderMode=cv2.BORDER_CONSTANT, borderValue=border_value_mask
        )
        out_mask = np.clip(out_mask, 0.0, 1.0)

        # 偏移量（用于回贴全局坐标）
        offset = (min_y, min_x)
        return out_img, out_mask, adjusted_matrix, offset

    @staticmethod
    def adjust_color(ano, color=(0.5, 0.5, 0.5)):
        # 这里不copy 外面得注意！
        img, mask = ano

        seq_length, img_h, img_w = img.shape[:3]

        # ---------------- 颜色扰动（整 clip 复用同一组随机量） ----------------
        dh = int(np.random.randint(-180 * color[0], 180 * color[0]))
        ds = int(np.random.randint(-255 * color[1], 255 * color[1] * 0.5))
        dv = int(np.random.randint(-255 * color[2], 255 * color[2] * 0.5))

        # 预生成 S/V 的 256 长度 LUT（饱和加法）
        if ds != 0:
            lut_s = np.clip(np.arange(256, dtype=np.int32) + ds, 0, 255).astype(np.uint8)
        else:
            lut_s = None
        if dv != 0:
            lut_v = np.clip(np.arange(256, dtype=np.int32) + dv, 0, 255).astype(np.uint8)
        else:
            lut_v = None

        for i in range(seq_length):
            # BGR->HSV（uint8）
            hsv = cv2.cvtColor(img[i], cv2.COLOR_BGR2HSV)
            # H: (H+dh)%180 —— 用 int32 避免溢出，再回写 uint8
            if dh != 0:
                h = hsv[..., 0].astype(np.int32)
                h = (h + dh) % 180
                hsv[..., 0] = h.astype(np.uint8)
            # S/V：LUT 饱和加法，更快更省拷贝
            if lut_s is not None:
                hsv[..., 1] = cv2.LUT(hsv[..., 1], lut_s)
            if lut_v is not None:
                hsv[..., 2] = cv2.LUT(hsv[..., 2], lut_v)
            # 回到 BGR
            img[i] = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        return img, mask

    @staticmethod
    def adjust_scale(ano, min_scale=1, max_scale=3):
        """
        对“整图”(不含 ROI)进行等比缩放，输出分辨率随 scale 改变。
        输入:
          ano  : (img, mask)
                 img  -> (H,W,3) 或 (T,H,W,3)，dtype=uint8（BGR）
                 mask -> (H,W)   或 (T,H,W)    ，推荐 float32(0..1)
        参数:
          min_scale, max_scale: 随机缩放倍数范围（闭区间，支持 <1 的缩小与 >1 的放大）
        返回:
          (img_scaled, mask_scaled)
            - 若输入是单帧，返回 (H',W',3)/(H',W')
            - 若输入是序列，返回 (T,H',W',3)/(T,H',W')
        """
        img, mask = ano

        seq_length, img_h, img_w, _ = img.shape

        # 随机等比缩放倍数
        scale = float(np.random.uniform(min_scale, max_scale))
        new_h = max(1, int(round(img_h * scale)))
        new_w = max(1, int(round(img_w * scale)))

        # 预分配输出（OpenCV 无批处理，只能逐帧）
        out_img = np.empty((seq_length, new_h, new_w, 3), dtype=img.dtype)
        out_mask = np.empty((seq_length, new_h, new_w), dtype=np.float32)

        # 逐帧缩放：图像用双线性，掩码用近邻，保持 0/1 边界清晰
        for t in range(seq_length):
            cv2.resize(img[t], (new_w, new_h), dst=out_img[t], interpolation=cv2.INTER_LINEAR)
            cv2.resize(mask[t], (new_w, new_h), dst=out_mask[t], interpolation=cv2.INTER_LINEAR)

        return out_img, out_mask

    def affine(self, ano, degree=45, min_scale=0.8, max_scale=2.5):
        img, mask = ano
        seq_length, img_h, img_w = img.shape[:3]
        assert seq_length == 1
        # ---------------- 仿射（旋转 + 缩放）并更新 ROI ----------------
        # 注意：这里严格使用 img[i, y1:y2, x1:x2]
        cur_img = img[0]
        cur_mask = mask[0]

        scale = float(np.random.uniform(min_scale, max_scale))
        angle = int(np.random.randint(-degree, degree))
        center = (img_w * 0.5, img_h * 0.5)
        # print(scale)
        rotation_martix = cv2.getRotationMatrix2D(center, angle, scale)  # 正确的 (x,y) 顺序

        roi_img_aff, roi_msk_aff, _, _ = self.warp_affine_keep_all(cur_img, cur_mask, rotation_martix)

        return roi_img_aff[None], roi_msk_aff.clip(0., 1.)[None]

    def momentum_roll(self, ano, momentum=0.9):
        """
        用 remap 复刻原版“拖影/拉丝”的强变形效果：
          - 位移模型：逐列 dy，经前缀和（left2right=True）或后缀和（left2right=False）形成 shift_eff
          - 插值：INTER_NEAREST（贴近原地拷贝的锐利拖影）
          - 边界：BORDER_REPLICATE（贴近原逻辑的边缘“顶住”）
        返回：
          frames_out: (T,H,W,3) uint8
          masks_out : (T,H,W) float32  （若输入是 HxWx1 会自动 squeeze）
          rois_out  : (T,4) float32  [y1,y2,x1,x2] 为贴回后的 ROI
        """
        ano_patch, ano_patch_mask = ano
        ano_patch_h, ano_patch_w = ano_patch.shape[:2]

        frames_out = np.empty((self.frame_len, ano_patch_h, ano_patch_w, 3), dtype=np.uint8)
        masks_out = np.zeros((self.frame_len, ano_patch_h, ano_patch_w), dtype=np.float32)

        # 1) 常量网格（相对 ROI 左上角坐标系）
        x_grid, y_grid = np.meshgrid(
            np.arange(ano_patch_w, dtype=np.float32),
            np.arange(ano_patch_h, dtype=np.float32),
            indexing="xy"
        )

        left2right = bool(np.random.rand() > 0.5)

        for t in range(self.frame_len):
            # drop：不需要任何 copy 与 remap
            if np.random.rand() < self.drop_prob:
                frames_out[t] = ano_patch  # 一次整帧拷贝到输出
                continue

            # 1) 生成逐列 dy（带动量、幅度裁剪到 [-2,2]，与原版一致）
            v = 0.0
            noise = np.random.randint(-5, 5, size=ano_patch_w).astype(np.float32)
            dy_cols = np.empty(ano_patch_w, dtype=np.int32)
            for j in range(ano_patch_w):
                v = v * momentum + (1.0 - momentum) * noise[j]
                v = np.clip(v, -2, 2)
                dy_cols[j] = int(v)

            # 2) 形成“累计位移”以复刻拖影（前缀和 / 后缀和）
            if left2right:  # 左->右推进：前缀和
                shift_eff = np.cumsum(dy_cols, dtype=np.int32)
            else:  # 右->左推进：后缀和
                shift_eff = np.cumsum(dy_cols[::-1], dtype=np.int32)[::-1]

            map_x = x_grid
            map_y = (y_grid + shift_eff[None, :]).astype(np.float32)

            # 2) remap 直接写入复用缓冲（不分配新数组）
            cv2.remap(ano_patch, map_x, map_y,
                      interpolation=cv2.INTER_LINEAR,
                      dst=frames_out[t],
                      borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
            cv2.remap(ano_patch_mask, map_x, map_y,
                      interpolation=cv2.INTER_LINEAR,
                      dst=masks_out[t],
                      borderMode=cv2.BORDER_CONSTANT, borderValue=(0,))
        # 原本会在patch里roi左右移动 现在直接crop出来处理了，就不在这移动了，没意义
        return frames_out, masks_out

    def cut_anomaly(self, ano):
        # 通过随机截取异物的一部分来生成不同长度的异物变体
        img, mask = ano  # 重命名为rois (复数)
        remain_ratio = self.cut_remain_ratio[np.random.randint(0, len(self.cut_remain_ratio))]  # 随机异常长度

        # 计算每个 ROI 的宽度
        # print(img.shape)
        widths = img.shape[2]

        # 目标长度（至少 10 像素）
        remain_length = max(10, int(remain_ratio * widths))  # shape (T,)
        cur_direction = bool(np.random.rand() > 0.5)
        if cur_direction:
            img = img[:, :, :remain_length, :]
            mask = mask[:, :, :remain_length]
        else:
            img = img[:, :, -remain_length:, :]
            mask = mask[:, :, -remain_length:]

        return img, mask

    @staticmethod
    def resize_image_mask_and_roi(image, mask, roi, target_h, target_w):
        frame_num, img_h, img_w = image.shape[0], image.shape[1], image.shape[2]

        # 缩放比（float32 足够且对 OpenCV 友好）
        scale_h = np.float32(target_h / img_h)
        scale_w = np.float32(target_w / img_w)

        # 预分配输出，避免 append + array(...)
        resized_images = np.empty((frame_num, target_h, target_w, 3), dtype=np.uint8)
        resized_masks = np.empty((frame_num, target_h, target_w), dtype=np.float32)

        # 图像与掩码：仍需 N 次 resize（OpenCV 无批处理），但少了 Python 对象创建的开销
        for i in range(frame_num):
            # 注意：cv2.resize 的 size 是 (W, H)
            resized_images[i] = cv2.resize(image[i], (target_w, target_h), interpolation=cv2.INTER_LINEAR)
            resized_masks[i] = cv2.resize(mask[i], (target_w, target_h), interpolation=cv2.INTER_NEAREST)

        # ---------- ROI 向量化处理 ----------
        # 期望 roi 形为 [y0, y1, x0, x1]
        rois = roi.astype(np.float32, copy=False)

        # 按轴缩放并四舍五入到整数
        scales = np.array([scale_h, scale_h, scale_w, scale_w], dtype=np.float32)
        rois_scaled = np.rint(rois * scales).astype(np.int32)  # (N,4)

        # 确保坐标有序（y0<=y1, x0<=x1）
        y0 = np.minimum(rois_scaled[:, 0], rois_scaled[:, 1])
        y1 = np.maximum(rois_scaled[:, 0], rois_scaled[:, 1])
        x0 = np.minimum(rois_scaled[:, 2], rois_scaled[:, 3])
        x1 = np.maximum(rois_scaled[:, 2], rois_scaled[:, 3])

        # 边界裁剪到目标尺寸范围
        y0 = np.clip(y0, 0, target_h)
        y1 = np.clip(y1, 0, target_h)
        x0 = np.clip(x0, 0, target_w)
        x1 = np.clip(x1, 0, target_w)

        # 确保至少 1x1 像素（避免退化为零宽/零高）
        y1 = np.maximum(y1, y0 + 1)
        x1 = np.maximum(x1, x0 + 1)

        new_rois = np.stack([y0, y1, x0, x1], axis=1).astype(np.int32)

        return resized_images, resized_masks, new_rois

    def fuse(self, imgs, hanging=True, bbox=None, alpha_min=0.2, alpha_max=0.3, static=False,
             jitter_range_x=8, jitter_range_y=16):
        """
        将异常片段贴到序列 imgs 上。
        坐标系严格遵循 OpenCV：x→右，y→下；ROI 统一为 (y1, y2, x1, x2)。

        参数：
          imgs: (T,H,W,3) uint8
          hanging: True=悬挂类（返回叠加后的图和该类异常的mask），False=非悬挂类（只返回图）
          bbox: 目标区域的边界框 (y1, y2, x1, x2)
          non_hanging_object_num: 非悬挂物个数（每帧随机贴若干个）
          alpha_min, alpha_max: 混合系数下/上限，最终从 [alpha_min, alpha_max] 均匀抽样
          static: 悬挂类用静态片段（对所有帧复用同一帧）
          jitter_range: 抖动范围（像素）

        返回：
          hanging=True  -> (imgs_out[float32], mask_out[float32 T×H×W])
          hanging=False -> imgs_out[float32]
        """
        seq_length, img_h, img_w, _ = imgs.shape
        assert img_h == self.image_size[0] and img_w == self.image_size[1] and seq_length == self.frame_len
        imgs_f = imgs.astype(np.float32)

        alpha = float(np.random.rand() * (alpha_max - alpha_min) + alpha_min)

        if hanging:
            y1, y2, x1, x2 = bbox
            bbox_h = y2 - y1
            bbox_w = x2 - x1
            assert bbox_h > 0 and bbox_w > 0

            flip = bool(np.random.rand() > self.flip_prob)

            if static:
                cls = np.random.randint(0, 2)
                p_img, p_mask = self.trans_ano(
                    self.ano[cls][np.random.randint(0, len(self.ano[cls]))],
                    self.STATIC
                )
                # # STATIC 返回的是 1 帧，扩成 T 帧
                # p_img = np.repeat(p_img, self.frame_len, axis=0)
                # p_mask = np.repeat(p_mask, self.frame_len, axis=0)
            else:
                pesudo_ano = self.ano[1][np.random.randint(0, len(self.ano[1]))]
                p_img, p_mask = self.trans_ano(pesudo_ano, self.DYNAMIC, flip=flip)
                jitter_range_y = jitter_range_y // 2
                jitter_range_x = jitter_range_x // 2
            p_img = p_img.astype(np.float32)
            _, patch_h, patch_w, _ = p_img.shape

            # 基础位置（bbox内部或附近）
            base_y1 = int(np.random.randint(max(0, y1 - patch_h), min(img_h - patch_h, y2)))
            base_x1 = int(np.random.randint(max(0, x1 - patch_w), min(img_w - patch_w, x2)))

            # 生成每帧的抖动偏移（高效向量化）
            jitter_y = np.random.randint(-jitter_range_y, jitter_range_y + 1, size=seq_length)
            jitter_x = np.random.randint(-jitter_range_x, jitter_range_x + 1, size=seq_length)

            # 限制抖动范围不越界
            jitter_y = np.clip(jitter_y, -base_y1, img_h - base_y1 - patch_h)
            jitter_x = np.clip(jitter_x, -base_x1, img_w - base_x1 - patch_w)

            # 计算每帧的实际位置
            dest_y1_all = base_y1 + jitter_y
            dest_x1_all = base_x1 + jitter_x
            dest_y2_all = dest_y1_all + patch_h
            dest_x2_all = dest_x1_all + patch_w

            # 创建mask输出
            mask_out = np.zeros((seq_length, img_h, img_w), dtype=np.float32)

            # 扩展mask维度用于混合
            p_mask_expand = np.expand_dims(p_mask, axis=-1)  # (T,ph,pw,1)

            # 对每一帧进行处理（保持高效，避免大循环）
            for t in range(seq_length):
                dest_y1 = dest_y1_all[t]
                dest_y2 = dest_y2_all[t]
                dest_x1 = dest_x1_all[t]
                dest_x2 = dest_x2_all[t]

                # # 确保位置有效
                # if (dest_y1 >= 0 and dest_y2 <= img_h and dest_x1 >= 0 and
                #         dest_x2 <= img_w and dest_y2 - dest_y1 == patch_h and dest_x2 - dest_x1 == patch_w):

                # 获取当前帧的patch（静态异常复用第一帧）
                if static:
                    p_img_t = p_img[0]
                    p_mask_t = p_mask[0]
                    p_mask_expand_t = p_mask_expand[0]
                else:
                    p_img_t = p_img[t]
                    p_mask_t = p_mask[t]
                    p_mask_expand_t = p_mask_expand[t]
                # 目标区域
                base_patch = imgs_f[t, dest_y1:dest_y2, dest_x1:dest_x2, :]

                # 混合操作
                imgs_f[t, dest_y1:dest_y2, dest_x1:dest_x2, :] = (
                        base_patch * (1.0 - p_mask_expand_t) +
                        (alpha * base_patch + (1.0 - alpha) * p_img_t) * p_mask_expand_t
                )

                # 更新mask
                mask_out[t, dest_y1:dest_y2, dest_x1:dest_x2] = p_mask_t

            return imgs_f, mask_out
        # ------------------------- 非悬挂分支 -------------------------
        # 每帧独立随机贴若干静态小物体

        self.mask_acc.fill(0.)
        self.img_acc.fill(0.)

        for t in range(seq_length):
            non_hanging_object_num = self.non_hanging_patch_sample_list[
                np.random.randint(0, self.non_hanging_patch_sample_list_length)
            ]
            for _ in range(non_hanging_object_num):
                cls = np.random.randint(0, 2)
                p_img, p_mask = self.trans_ano(
                    self.ano[cls][np.random.randint(0, len(self.ano[cls]))],
                    self.STATIC
                )
                # 取单帧
                p_img = p_img[0].astype(np.float32)  # (H,W,3)
                p_mask = p_mask[0]

                patch_h, patch_w, _ = p_img.shape

                min_y = 64
                max_y = img_h - 64 - patch_h
                if max_y < min_y:
                    min_y, max_y = 0, img_h - patch_h
                dst_y = int(np.random.randint(min_y, max(1, max_y + 1)))

                # 水平(x)保留左右 64px 安全边距；空间不足时退化
                min_x = 64
                max_x = img_w - 64 - patch_w
                if max_x < min_x:
                    min_x, max_x = 0, img_w - patch_w
                dst_x = int(np.random.randint(min_x, max(1, max_x + 1)))

                p_mask_expand = np.expand_dims(p_mask, axis=-1)  # (ph,pw,1)

                # 叠加到累加缓冲
                base = self.img_acc[t, dst_y:dst_y + patch_h, dst_x:dst_x + patch_w, :]
                self.img_acc[t, dst_y:dst_y + patch_h, dst_x:dst_x + patch_w, :] = (
                        base * (1.0 - p_mask_expand) + p_img * p_mask_expand
                )
                self.mask_acc[t, dst_y:dst_y + patch_h, dst_x:dst_x + patch_w, :] += p_mask_expand
        mask_acc = np.clip(self.mask_acc, 0., 1.)
        # 对累加出的非悬挂贴图做一次整体 alpha 混合
        imgs_out = imgs_f * (1.0 - mask_acc) + (alpha * imgs_f + (1.0 - alpha) * self.img_acc) * mask_acc
        return imgs_out

    def feed(self, img, bbox):
        # 外部bbox是这个顺序
        x1, y1, x2, y2 = bbox
        # 根据概率增广悬挂异常
        if np.random.rand() < self.aug_prob:
            img, mask = self.fuse(img, hanging=True, bbox=(y1, y2, x1 ,x2), static=np.random.rand() < self.static_prob)
        else:
            mask = np.zeros_like(img[:, :, :, 0])
        # 增广负样本非悬挂异常
        img = self.fuse(img, hanging=False)
        # print(np.max(mask))
        return img.astype(np.uint8), (mask * 255).astype(np.uint8)


if __name__ == '__main__':

    # np.random.seed(211)
    aug_example = ForeignObjectDataSynthesizer(image_size=(672, 896), frame_len=8, aug_prob=0.5, flip_prob=0.5, ano_save_path='../ano_src.data')

    # result1 = aug_example.trans_ano(aug_example.ano[0][13], ForeignObjectDataSynthesizer.STATIC, flip=True)
    # # result1 = aug_example.momentum_roll(aug_example.ano[1][12])
    #
    #
    # print(len(result1))
    #
    # for index in range(1):
    #     # y1, y2, x1, x2 = result1[2][index]
    #     img = result1[0][index]
    #     mask = result1[1][index]
    #     # print(np.unique(mask))
    #     img = (img * np.expand_dims(mask, axis=2)).astype(np.uint8)
    #     # print(y1, y2, x1, x2)
    #     cv2.imwrite('patch_%s.png' % index, img)
    #     cv2.imwrite('mask_%s.png' % index, np.clip(mask * 255, 0., 255.).astype(np.uint8))
    #     # cv2.imwrite('example_%s.png' % index, cv2.rectangle(img, [x1, y1], [x2, y2], color=(128, 0, 0)))
    #
    # cv2.imwrite('example.png', aug_example.ano[0][12][0])
    # cv2.imwrite('example_mask.png', (aug_example.ano[0][12][1] * 255).astype(np.uint8))


    img = cv2.imread(r'D:\Develop\CRRC\Pantograph\RailWaySystem-ICT\tmp\1A_0_16-34-37_205.jpg')
    img = cv2.resize(img, (896, 672), interpolation=cv2.INTER_AREA)
    img = np.repeat(img[None], 8, axis=0)
    bbox = [100, 180, 180, 650]
    y1, y2, x1, x2 = bbox
    # result1 = aug_example.fuse(img, True, bbox, static=False)
    # result1 = aug_example.fuse(img, False, bbox, static=True)
    result1 = aug_example.feed(img, bbox)
    for index in range(8):
        # y1, y2, x1, x2 = result1[2][index]
        img = result1[0][index]
        mask = result1[1][index]
        # print(np.unique(mask))
        # img = (img * np.expand_dims(mask, axis=2)).astype(np.uint8)
        # print(y1, y2, x1, x2)
        img = cv2.rectangle(img, [x1, y1], [x2, y2], color=(128, 0, 0))
        cv2.imwrite('img_%s.png' % index, img)
        cv2.imwrite('mask_%s.png' % index, np.clip(mask * 255, 0., 255.).astype(np.uint8))
        # cv2.imwrite('example_%s.png' % index, cv2.rectangle(img, [x1, y1], [x2, y2], color=(128, 0, 0)))