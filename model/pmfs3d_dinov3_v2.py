import torch.nn as nn
import torch
from torchvision.ops import roi_align
from dinov3.hub import backbones as dinov3_backbones
from model.pmfs3d import ConvBlock, DownSampleWithLocalPMFSBlock, GlobalPMFSBlock_AP_Separate
import time


def crop_bbox_5d(
        features,  # (B, C, T, H, W)
        bboxes: torch.Tensor,  # (B, 4) - [x0, y0, x1, y1] 格式
        spatial_scale: float,  # 特征图与原始图像的比例 (e.g., 1/16)
        output_size: tuple  # 输出尺寸 (out_h, out_w)
):
    # todo 注意如果输入一组features 那么必须shape device均一致
    if not (isinstance(features, list) or isinstance(features, tuple)):
        features = [features, ]
    b, c, t, h, w = features[0].shape

    # 2. 为每个时间步复制 BBox: (B, 4) -> (B*T, 4)
    bboxes_rep = bboxes.repeat_interleave(t, dim=0)

    # 3. 缩放 BBox 坐标
    bboxes_scaled = bboxes_rep * spatial_scale

    # 4. 构建 ROI: [batch_idx, x0, y0, x1, y1]
    batch_idx = torch.arange(b * t, device=features[0].device).float().unsqueeze(1)
    rois = torch.cat([batch_idx, bboxes_scaled], dim=1)  # (B*T, 5)

    result = []
    for feature in features:
        # 1. 重组特征图: (B, C, T, H, W) -> (B*T, C, H, W)
        c = feature.shape[1]  # 保持原通道数不变（图像的通道数为3，掩码的通道数为1）
        feature_2d = feature.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)

        # 5. 执行 ROI Align
        cropped = roi_align(
            input=feature_2d,
            boxes=rois,
            output_size=output_size,
            spatial_scale=1.0,  # 坐标已预先缩放
            aligned=True  # 使用坐标对齐模式
        )

        # 6. 恢复维度: (B*T, C, out_h, out_w) -> (B, C, T, out_h, out_w)
        cropped = cropped.view(b, t, c, *output_size).permute(0, 2, 1, 3, 4)

        # import cv2
        # cv2.imwrite("111.jpg", feature_2d.permute(0,2,3,1)[0].cpu().numpy()*255)
        # cv2.imwrite("111.jpg", cropped.permute(0,2,3,4,1)[0][0].cpu().numpy()*255)
        # write_roi(feature_2d[0].permute(1,2,0).numpy()*255, bboxes_scaled[0])
        result.append(cropped)
    if len(result) == 1:
        return result[0]
    return result


def crop_bbox_4d(
        features,  # (B, C, H, W)
        bboxes: torch.Tensor,  # (B, 4) - [x0, y0, x1, y1] 格式
        spatial_scale: float,  # 特征图与原始图像的比例 (e.g., 1/16)
        output_size: tuple  # 输出尺寸 (out_h, out_w)
):
    # 处理单个或多个特征图输入
    if not isinstance(features, (list, tuple)):
        features = [features, ]

    b, c, h, w = features[0].shape

    # 缩放BBox坐标
    bboxes_scaled = bboxes * spatial_scale

    # 构建ROI: [batch_idx, x0, y0, x1, y1]
    batch_idx = torch.arange(b, device=features[0].device).float().unsqueeze(1)
    rois = torch.cat([batch_idx, bboxes_scaled], dim=1)  # (B, 5)
    # print(rois)
    result = []
    for feature in features:
        # 直接执行ROI Align (不需要重组维度)
        cropped = roi_align(
            input=feature,
            boxes=rois,
            output_size=output_size,
            spatial_scale=1.0,  # 坐标已预先缩放
            aligned=True  # 使用坐标对齐模式
        )
        result.append(cropped)  # 输出形状: (B, C, out_h, out_w)

    return result[0] if len(result) == 1 else result


class Decoder(nn.Module):
    def __init__(self, in_channels=1, out_channels=35, version="BASIC",
                 basic_module=DownSampleWithLocalPMFSBlock,
                 global_module=GlobalPMFSBlock_AP_Separate,
                 dinov3_dims=(768, 768),
                 skip_spatial_attention=False):
        super(Decoder, self).__init__()

        self.version = version
        self.skip_spatial_attention = skip_spatial_attention

        self.stem = nn.Sequential(
            nn.Conv2d(
                in_channels,
                12,
                kernel_size=3,
                stride=2,
                padding=1,
                groups=1,
                bias=False,
            ),
            nn.BatchNorm2d(12),
            nn.ReLU(),
            nn.Conv2d(
                12,
                36,
                kernel_size=3,
                stride=1,
                padding=1,
                groups=1,
                bias=False,
            )
        )

        if version == "BASIC":
            base_channels = [24, 48, 64]
            skip_channels = [24, 48, 64]
            units = [5, 10, 10]
            pmfs_ch = 64
        elif version == "SMALL":
            base_channels = [24, 24, 24]
            skip_channels = [12, 24, 24]
            units = [5, 10, 10]
            pmfs_ch = 48
        elif version == "TINY":
            base_channels = [24, 24, 24]
            skip_channels = [12, 24, 24]
            units = [3, 5, 5]
            pmfs_ch = 48
        else:
            raise RuntimeError(f"{version} scaling version is not available")

        kernel_sizes = [5, 3, 3]
        growth_rates = [4, 8, 16]
        downsample_channels = [base_channels[i] + units[i] * growth_rates[i] for i in range(len(base_channels))]

        self.down_convs = nn.ModuleList()
        self.skip_convs = nn.ModuleList()
        self.adapter = nn.ModuleList()

        self.compress_conv = nn.Sequential(
                nn.Conv2d(dinov3_dims[1], downsample_channels[2], kernel_size=1, bias=False),
                nn.BatchNorm2d(downsample_channels[2]),
                nn.ReLU(inplace=True),
                nn.Conv2d(downsample_channels[2], downsample_channels[2], kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(downsample_channels[2]),
                nn.ReLU(inplace=True),
            )

        self.merge_conv = nn.Sequential(
                nn.Conv2d(downsample_channels[2], downsample_channels[2], kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(downsample_channels[2]),
                nn.ReLU(inplace=True),
            )

        for i in range(3):
            self.skip_convs.append(
                ConvBlock(
                    in_channel=base_channels[i] + units[i] * growth_rates[i],
                    out_channel=skip_channels[i],
                    kernel_size=3,
                    stride=1,
                    batch_norm=True,
                    preactivation=True,
                ) if (i != 2 or version != "BASIC") else None
            )
            self.down_convs.append(
                basic_module(
                    in_channel=(36 if i == 0 else downsample_channels[i - 1]),
                    base_channel=base_channels[i],
                    kernel_size=kernel_sizes[i],
                    unit=units[i],
                    growth_rate=growth_rates[i],
                    downsample=True,
                )
            )
        self.Global = global_module(
            in_channels=downsample_channels,
            max_pool_kernels=[4, 2, 1],
            ch=pmfs_ch,
            ch_k=pmfs_ch,
            ch_v=pmfs_ch,
            br=3,
            skip_spatial_attention=self.skip_spatial_attention
        )

        if version == "BASIC":
            self.up2 = torch.nn.Upsample(scale_factor=2, mode='trilinear')
            self.up_conv2 = basic_module(in_channel=downsample_channels[2] + skip_channels[1],
                                         base_channel=base_channels[1],
                                         kernel_size=3,
                                         unit=units[1],
                                         growth_rate=growth_rates[1],
                                         downsample=False)

            self.up1 = torch.nn.Upsample(scale_factor=2, mode='trilinear')
            self.up_conv1 = basic_module(in_channel=downsample_channels[1] + skip_channels[0],
                                         base_channel=base_channels[0],
                                         kernel_size=3,
                                         unit=units[0],
                                         growth_rate=growth_rates[0],
                                         downsample=False)
        else:
            self.bottle_conv = ConvBlock(
                in_channel=downsample_channels[2] + skip_channels[2],
                out_channel=skip_channels[2],
                kernel_size=3,
                stride=1,
                batch_norm=True,
                preactivation=True
            )

            self.upsample_1 = torch.nn.Upsample(scale_factor=2, mode='trilinear')
            self.upsample_2 = torch.nn.Upsample(scale_factor=4, mode='trilinear')

        self.out_conv = ConvBlock(
            in_channel=(downsample_channels[0] if version == "BASIC" else sum(skip_channels)),
            out_channel=out_channels,
            kernel_size=3,
            stride=1,
            batch_norm=True,
            preactivation=True
        )
        self.upsample_out = torch.nn.Upsample(scale_factor=2, mode='trilinear')

    def forward(self, x, f_dino_1_16):
        b, c, t, h, w = x.shape
        # 不在t维度卷积，在hw维度卷积将shape降低到 1/2
        x = x.permute(0, 2, 1, 3, 4).flatten(start_dim=0, end_dim=1)
        x = self.stem(x).view(b, t, -1, h // 2, w // 2)
        x = x.permute(0, 2, 1, 3, 4).contiguous()
        # x = self.stem(x.permute(0, 2, 1, 3, 4).flatten(start_dim=0, end_dim=1)).view(b, t, -1, h // 2, w // 2).permute(0, 2, 1, 3, 4).contiguous()

        x1 = self.down_convs[0](x)

        x2 = self.down_convs[1](x1)

        x3 = self.down_convs[2](x2)
        # x3 b c 1 h w
        # dino b c h w
        # print(x3.shape, f_dino_1_16.shape)
        x3 = x3.squeeze(2) + self.compress_conv(
            f_dino_1_16
        )
        x3 = self.merge_conv(x3).unsqueeze(2)

        skip1 = self.skip_convs[0](x1)
        skip2 = self.skip_convs[1](x2)

        if self.version == "BASIC":
            d3 = self.Global([x1, x2, x3])

            d2 = self.up2(d3)
            d2 = torch.cat((skip2, d2), dim=1)
            d2 = self.up_conv2(d2)
            d1 = self.up1(d2)
            d1 = torch.cat((skip1, d1), dim=1)
            d1 = self.up_conv1(d1)

            out = self.out_conv(d1)
            out = self.upsample_out(out)
        else:
            skip3 = self.skip_convs[2](x3)

            x3 = self.Global([x1, x2, x3])
            skip3 = self.bottle_conv(torch.cat([x3, skip3], dim=1))

            skip2 = self.upsample_1(skip2)
            skip3 = self.upsample_2(skip3)

            out = self.out_conv(torch.cat([skip1, skip2, skip3], dim=1))
            out = self.upsample_out(out)

        return out


class PMFSNetWithDinov3(nn.Module):
    def __init__(
            self,
            num_classes=1,
            dinov3_arch="convnext_small",
            dinov3_ckpt=None,
            skip_spatial_attention=False,
            crop_before_dinov3=False
    ):
        super().__init__()
        self.crop_before_dinov3 = crop_before_dinov3
        self.dinov3_arch = dinov3_arch
        self.dinov3_type, self.dinov3_size = dinov3_arch.split("_")
        self.backbone_dinov3 = None
        if self.dinov3_type == 'convnext':
            if self.dinov3_size == 'tiny':
                self.backbone_dinov3 = dinov3_backbones.dinov3_convnext_tiny(pretrained=False)
            elif self.dinov3_size == 'small':
                self.backbone_dinov3 = dinov3_backbones.dinov3_convnext_small(pretrained=False)
            elif self.dinov3_size == 'base':
                self.backbone_dinov3 = dinov3_backbones.dinov3_convnext_base(pretrained=False)
            elif self.dinov3_size == 'large':
                self.backbone_dinov3 = dinov3_backbones.dinov3_convnext_large(pretrained=False)

            self.backbone_dims = self.backbone_dinov3.embed_dims
        elif self.dinov3_type == 'vit':
            if self.dinov3_size == 's':
                self.backbone_dinov3 = dinov3_backbones.dinov3_vits16(pretrained=False)
            elif self.dinov3_size == 's+':
                self.backbone_dinov3 = dinov3_backbones.dinov3_vits16plus(pretrained=False)
            elif self.dinov3_size == 'b':
                self.backbone_dinov3 = dinov3_backbones.dinov3_vitb16(pretrained=False)
            elif self.dinov3_size == 'l':
                self.backbone_dinov3 = dinov3_backbones.dinov3_vitl16(pretrained=False)
            elif self.dinov3_size == 'h+':
                self.backbone_dinov3 = dinov3_backbones.dinov3_vith16plus(pretrained=False)
            elif self.dinov3_size == '7b':
                self.backbone_dinov3 = dinov3_backbones.dinov3_vit7b16(pretrained=False)
            self.backbone_dims = [self.backbone_dinov3.embed_dim] * 4
        else:
            raise ValueError('Error dinov3_arch: %s' % dinov3_arch)

        if dinov3_ckpt is not None:
            weights = torch.load(dinov3_ckpt, map_location=torch.device("cpu"), weights_only=True)
            self.backbone_dinov3.load_state_dict(weights, strict=True)

        # self.layers_to_use = [m * self.backbone_dinov3.n_blocks // 4 - 1 for m in range(1, 5)]
        self.skip_spatial_attention = skip_spatial_attention
        self.backbone_dinov3.requires_grad_(False)

        self.decoder = Decoder(in_channels=3, out_channels=num_classes, version='TINY',
                               skip_spatial_attention=self.skip_spatial_attention,
                               dinov3_dims=(self.backbone_dims[-1], self.backbone_dims[-1]))

    def forward(self, x, bbox, training=False, gt=None):
        # todo 注意bbox不是弓头bbox 而是增广区域bbox(即上一版本中 crop下来的区域)
        # x
        # b 3 t h w
        # bbox (x0 y0 x1 y1)
        # b 4
        b, c, t, h, w = x.shape
        # 672 896
        assert c == 3

        if training:
            assert gt is not None
            # todo 512不写死
            roi_x_3d, roi_gt_3d = crop_bbox_5d([x, gt], bbox, 1.0, (512, 512))
        else:
            roi_x_3d = crop_bbox_5d(x, bbox, 1.0, (512, 512))

        # 提取第4帧
        if self.crop_before_dinov3:
            frame = roi_x_3d[:, :, 3, :, :]  # (1, 3, 512, 512)
        else:
            frame = x[:, :, 3, :, :]  # (b, c, h, w)

        with torch.inference_mode():
            # f_raw_1_8, f_raw_1_16, f_raw_1_32 = self.backbone_dinov3.get_intermediate_layers(frame, n=[1, 2, 3],
            #                                                                                  reshape=True, norm=True)
            f_raw_1_32 = self.backbone_dinov3.get_intermediate_layers(frame, n=1, reshape=True, norm=True)
        if self.crop_before_dinov3:
            raise NotImplementedError
            f_dinov3_1_4 = torch.nn.functional.interpolate(f_raw_1_8, size=(128, 128), mode='bilinear',
                                                           align_corners=False)
            f_dinov3_1_8 = torch.nn.functional.interpolate(f_raw_1_16, size=(64, 64), mode='bilinear',
                                                           align_corners=False)
            f_dinov3_1_16 = torch.nn.functional.interpolate(f_raw_1_32, size=(32, 32), mode='bilinear',
                                                            align_corners=False)
        else:
            # f_dinov3_1_4 = crop_bbox_4d(f_raw_1_32, bbox, 1 / 32, (128, 128))
            # f_dinov3_1_8 = crop_bbox_4d(f_raw_1_32, bbox, 1 / 32, (64, 64))
            f_dinov3_1_16 = crop_bbox_4d(f_raw_1_32, bbox, 1 / 32, (32, 32))

        # prediction = self.decoder.forward(roi_x_3d, f_dinov3_1_4, f_dinov3_1_8, f_dinov3_1_16)
        prediction = self.decoder.forward(roi_x_3d, f_dinov3_1_16)
        if training:
            return prediction, roi_gt_3d, roi_x_3d
        return prediction, roi_x_3d

    def train(self, mode: bool = True):
        if not isinstance(mode, bool):
            raise ValueError("training mode is expected to be boolean")
        self.training = mode
        for module in self.children():
            if (
                    module is self.backbone_dinov3
            ):
                module.train(False)
            else:
                module.train(mode)
        return self


def test_inference_time(device='cpu'):
    net = PMFSNetWithDinov3(dinov3_arch="convnext_tiny", dinov3_ckpt=None)
    net.eval().to(device)

    # net = PMFSNetWithDinov3(dinov3_arch="vit_s", dinov3_ckpt='/data/yangjing/models/DINOv3/DINOv3_ViT_LVD-1689M/dinov3_vits16_pretrain_lvd1689m-08c60483.pth')
    # net = PMFSNetWithDinov3(dinov3_arch="convnext_tiny", dinov3_ckpt='/data/yangjing/models/DINOv3/DINOv3_ConvNeXT_LVD-1689M/dinov3_convnext_tiny_pretrain_lvd1689m-21b726bb.pth')
    # net = PMFSNetWithDinov3(dinov3_arch="convnext_base", dinov3_ckpt='/data/yangjing/models/DINOv3/DINOv3_ConvNeXT_LVD-1689M/dinov3_convnext_base_pretrain_lvd1689m-801f2ba9.pth')
    # net = PMFSNetWithDinov3(dinov3_arch="convnext_large", dinov3_ckpt='/data/yangjing/models/DINOv3/DINOv3_ConvNeXT_LVD-1689M/dinov3_convnext_large_pretrain_lvd1689m-61fa432d.pth')
    for i in range(20):
        x = torch.randn((2, 3, 8, 672, 896)).float().to(device)
        bbox = torch.Tensor([[128, 128, 512, 512], [256, 256, 600, 700]]).float().to(device)
        net(x, bbox, training=False)
    start = time.time()
    for i in range(50):
        x = torch.randn((2, 3, 8, 672, 896)).float().to(device)
        bbox = torch.Tensor([[128, 128, 512, 512], [256, 256, 600, 700]]).float().to(device)
        net(x, bbox, training=False)

    end = time.time()
    return (end - start) / 50


if __name__ == "__main__":
    # x = torch.randn((2, 3, 8, 672, 896)).float()
    # bbox = torch.Tensor([[128, 128, 512, 512],[256, 256, 600, 700]]).float()

    # start = time.time()
    # net = PMFSNetWithDinov3(dinov3_arch="vit_s", dinov3_ckpt='/data/yangjing/models/DINOv3/DINOv3_ViT_LVD-1689M/dinov3_vits16_pretrain_lvd1689m-08c60483.pth') ## 0.254s
    # x = net(x, bbox, training=False).size()
    #     # net = PMFSNetWithDinov3(dinov3_arch="convnext_small", dinov3_ckpt='/data/yangjing/models/DINOv3/DINOv3_ConvNeXT_LVD-1689M/dinov3_convnext_small_pretrain_lvd1689m-296db49d.pth') ## 0.589s
    # # net = PMFSNetWithDinov3(dinov3_arch="convnext_base", dinov3_ckpt='/data/yangjing/models/DINOv3/DINOv3_ConvNeXT_LVD-1689M/dinov3_convnext_base_pretrain_lvd1689m-801f2ba9.pth')
    # # net = PMFSNetWithDinov3(dinov3_arch="convnext_large", dinov3_ckpt='/data/yangjing/models/DINOv3/DINOv3_ConvNeXT_LVD-1689M/dinov3_convnext_large_pretrain_lvd1689m-61fa432d.pth')

    # end = time.time()
    # print(net)
    # print(net(x, bbox, training=False).size())
    t = 0
    t += test_inference_time()

    # for _ in range(10):
    # t += test_inference_time()
    print(f"Avg inference time per forward: {t:.3f} sec")

    ## vits: 1.380s
    ## convnxt-tiny: 1.777s
    ## convnxt-small: 1.800s
    ## convnxt-base: 2.871s
