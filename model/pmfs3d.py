import torch
import torch.nn as nn


class ConvBlock(torch.nn.Module):
    def __init__(
            self,
            in_channel,
            out_channel,
            kernel_size,
            stride=1,
            batch_norm=True,
            preactivation=False,
    ):
        super().__init__()
        constant_pad = torch.nn.ConstantPad3d
        conv = torch.nn.Conv3d
        bn = torch.nn.BatchNorm3d

        if isinstance(stride, tuple):
            pad_list = []
            for i in range(len(stride)):
                padding = kernel_size - stride[i]
                if padding % 2 != 0:
                    pad_list.insert(0, padding - padding % 2)
                    pad_list.insert(0, padding % 2)
                else:
                    pad_list.insert(0, padding // 2)
                    pad_list.insert(0, padding // 2)
            pad = constant_pad(tuple(pad_list), 0)
        elif isinstance(stride, int):
            padding = kernel_size - stride
            if padding % 2 != 0:
                pad = constant_pad(
                    tuple([padding % 2, padding - padding % 2] * 3), 0
                )
            else:
                pad = constant_pad(padding // 2, 0)

        if preactivation:
            layers = [
                torch.nn.ReLU(),
                pad,
                conv(
                    in_channels=in_channel,
                    out_channels=out_channel,
                    kernel_size=kernel_size,
                    stride=stride,
                ),
            ]
            if batch_norm:
                layers = [bn(in_channel)] + layers
        else:
            layers = [
                pad,
                conv(
                    in_channels=in_channel,
                    out_channels=out_channel,
                    kernel_size=kernel_size,
                    stride=stride,
                ),
            ]
            if batch_norm:
                layers.append(bn(out_channel))
            layers.append(torch.nn.ReLU())

        self.conv = torch.nn.Sequential(*layers)

    def forward(self, x):
        return self.conv(x)


class DepthWiseSeparateConvBlock(nn.Module):
    def __init__(
            self,
            in_channel,
            out_channel,
            kernel_size,
            stride=1,
            batch_norm=True,
            preactivation=False,
    ):
        super(DepthWiseSeparateConvBlock, self).__init__()

        constant_pad = torch.nn.ConstantPad3d
        conv = torch.nn.Conv3d
        bn = torch.nn.BatchNorm3d

        padding = kernel_size - stride
        if padding % 2 != 0:
            pad = constant_pad(
                tuple([padding % 2, padding - padding % 2] * 3), 0
            )
        else:
            pad = constant_pad(padding // 2, 0)

        if preactivation:
            layers = [
                torch.nn.ReLU(),
                pad,
                conv(
                    in_channels=in_channel,
                    out_channels=in_channel,
                    kernel_size=kernel_size,
                    stride=stride,
                    groups=in_channel,
                    bias=False
                ),
                conv(
                    in_channels=in_channel,
                    out_channels=out_channel,
                    kernel_size=1,
                    stride=1,
                    bias=True
                )
            ]
            if batch_norm:
                layers = [bn(in_channel)] + layers
        else:
            layers = [
                pad,
                conv(
                    in_channels=in_channel,
                    out_channels=in_channel,
                    kernel_size=kernel_size,
                    stride=stride,
                    groups=in_channel,
                    bias=False
                ),
                conv(
                    in_channels=in_channel,
                    out_channels=out_channel,
                    kernel_size=1,
                    stride=1,
                    bias=False
                )
            ]
            if batch_norm:
                layers.append(bn(out_channel))
            layers.append(torch.nn.ReLU())

        self.conv = torch.nn.Sequential(*layers)

    def forward(self, x):
        return self.conv(x)


#######################################################################################################################
class GlobalPMFSBlock_AP_Separate(nn.Module):
    """
    Global polarized multi-scale feature self-attention module using global multi-scale features
    to expand the number of attention points and thus enhance features at each scale,
    replacing standard convolution with depth-wise separable convolution
    """

    def __init__(self, in_channels, max_pool_kernels, ch, ch_k, ch_v, br, skip_spatial_attention=False):
        """
        Initialize a global polarized multi-scale feature self-attention module that replaces standard convolution with depth-wise separable convolution

        :param in_channels: channels of each scale feature map
        :param max_pool_kernels: sizes of downsample kernels for feature maps at each scale
        :param ch: channel of global uniform feature
        :param ch_k: channel of K
        :param ch_v: channel of V
        :param br: number of branches
        :param dim: dimension
        """
        super(GlobalPMFSBlock_AP_Separate, self).__init__()
        self.skip_spatial_attention = skip_spatial_attention
        self.ch_bottle = in_channels[-1]
        self.ch = ch
        self.ch_k = ch_k
        self.ch_v = ch_v
        self.br = br
        self.ch_in = self.ch * self.br

        max_pool = nn.MaxPool3d
        conv = nn.Conv3d
        bn = nn.BatchNorm3d

        self.ch_convs = nn.ModuleList([
            DepthWiseSeparateConvBlock(
                in_channel=in_channel,
                out_channel=self.ch,
                kernel_size=3,
                stride=1,
                batch_norm=True,
                preactivation=True,
            )
            for in_channel in in_channels
        ])

        self.max_pool_layers = nn.ModuleList([
            max_pool(kernel_size=k, stride=k)
            for k in max_pool_kernels
        ])

        self.ch_Wq = DepthWiseSeparateConvBlock(in_channel=self.ch_in, out_channel=self.ch_in, kernel_size=1, stride=1,
                                                batch_norm=True, preactivation=True)
        self.ch_Wk = DepthWiseSeparateConvBlock(in_channel=self.ch_in, out_channel=1, kernel_size=1, stride=1,
                                                batch_norm=True, preactivation=True)
        self.ch_Wv = DepthWiseSeparateConvBlock(in_channel=self.ch_in, out_channel=self.ch_in, kernel_size=1, stride=1,
                                                batch_norm=True, preactivation=True)
        self.ch_softmax = nn.Softmax(dim=1)
        self.ch_score_conv = conv(self.ch_in, self.ch_in, 1)
        self.ch_layer_norm = (nn.LayerNorm((self.ch_in, 1, 1, 1)))
        self.sigmoid = nn.Sigmoid()

        if not self.skip_spatial_attention:
            self.sp_Wq = DepthWiseSeparateConvBlock(in_channel=self.ch_in, out_channel=self.br * self.ch_k, kernel_size=1,
                                                    stride=1, batch_norm=True, preactivation=True)
            self.sp_Wk = DepthWiseSeparateConvBlock(in_channel=self.ch_in, out_channel=self.br * self.ch_k, kernel_size=1,
                                                    stride=1, batch_norm=True, preactivation=True)
            self.sp_Wv = DepthWiseSeparateConvBlock(in_channel=self.ch_in, out_channel=self.br * self.ch_v, kernel_size=1,
                                                    stride=1, batch_norm=True, preactivation=True)
            self.sp_softmax = nn.Softmax(dim=-1)
            self.sp_output_conv = DepthWiseSeparateConvBlock(in_channel=self.br * self.ch_v, out_channel=self.ch_in,
                                                             kernel_size=1, stride=1, batch_norm=True, preactivation=True)

        self.output_conv = DepthWiseSeparateConvBlock(in_channel=self.ch_in, out_channel=self.ch_bottle, kernel_size=3,
                                                      stride=1, batch_norm=True, preactivation=True)

    def forward(self, feature_maps):
        max_pool_maps = [
            max_pool_layer(feature_maps[i])
            for i, max_pool_layer in enumerate(self.max_pool_layers)
        ]
        ch_outs = [
            ch_conv(max_pool_maps[i])
            for i, ch_conv in enumerate(self.ch_convs)
        ]
        x = torch.cat(ch_outs, dim=1)

        bs, c, d, h, w = x.size()

        ch_Q = self.ch_Wq(x)  # bs, self.ch_in, d, h, w
        ch_K = self.ch_Wk(x)  # bs, 1, d, h, w
        ch_V = self.ch_Wv(x)  # bs, self.ch_in, d, h, w
        ch_Q = ch_Q.reshape(bs, -1, d * h * w)  # bs, self.ch_in, d*h*w
        ch_K = ch_K.reshape(bs, -1, 1)  # bs, d*h*w, 1
        ch_K = self.ch_softmax(ch_K)  # bs, d*h*w, 1
        Z = torch.matmul(ch_Q, ch_K).unsqueeze(-1).unsqueeze(-1)  # bs, self.ch_in, 1, 1, 1
        ch_score = self.sigmoid(self.ch_layer_norm(self.ch_score_conv(Z)))  # bs, self.ch_in, 1, 1, 1
        ch_out = ch_V * ch_score  # bs, self.ch_in, d, h, w

        if self.skip_spatial_attention:
            sp_out = ch_out
        else:
            sp_Q = self.sp_Wq(ch_out)  # bs, self.br*self.ch_k, d, h, w
            sp_K = self.sp_Wk(ch_out)  # bs, self.br*self.ch_k, d, h, w
            sp_V = self.sp_Wv(ch_out)  # bs, self.br*self.ch_v, d, h, w
            sp_Q = sp_Q.reshape(bs, self.br, self.ch_k, d, h, w).permute(0, 2, 3, 4, 5, 1).reshape(bs, self.ch_k, -1)
            # bs, self.ch_k, d*h*w*self.br
            sp_K = sp_K.reshape(bs, self.br, self.ch_k, d, h, w).permute(0, 2, 3, 4, 5, 1).mean(-1).mean(-1).mean(-1).mean(-1).reshape(bs, 1, self.ch_k)
            # bs, 1, self.ch_k
            sp_V = sp_V.reshape(bs, self.br, self.ch_k, d, h, w).permute(0, 2, 3, 4, 5,
                                                                         1)  # bs, self.ch_v, d, h, w, self.br
            sp_K = self.sp_softmax(sp_K)  # bs, 1, self.ch_k
            Z = torch.matmul(sp_K, sp_Q).reshape(bs, 1, d, h, w, self.br)  # bs, 1, d, h, w, self.br
            sp_score = self.sigmoid(Z)  # bs, 1, d, h, w, self.br
            sp_out = sp_V * sp_score  # bs, self.ch_v, d, h, w, self.br
            sp_out = sp_out.permute(0, 5, 1, 2, 3, 4).reshape(bs, self.br * self.ch_v, d, h, w)
            # bs, self.br*self.ch_v, d, h, w
            sp_out = self.sp_output_conv(sp_out)  # bs, self.ch_in, d, h, w

        return self.output_conv(sp_out)


class DenseFeatureStackWithLocalPMFSBlock(nn.Module):

    def __init__(self, in_channel, kernel_size, unit, growth_rate):
        super(DenseFeatureStackWithLocalPMFSBlock, self).__init__()

        self.conv_units = torch.nn.ModuleList()
        for i in range(unit):
            self.conv_units.append(
                ConvBlock(
                    in_channel=in_channel,
                    out_channel=growth_rate,
                    kernel_size=kernel_size,
                    stride=1,
                    batch_norm=True,
                    preactivation=True,
                )
            )
            in_channel += growth_rate

    def forward(self, x):
        stack_feature = None

        for i, conv in enumerate(self.conv_units):
            if stack_feature is None:
                inputs = x
            else:
                inputs = torch.cat([x, stack_feature], dim=1)
            out = conv(inputs)
            if stack_feature is None:
                stack_feature = out
            else:
                stack_feature = torch.cat([stack_feature, out], dim=1)

        return torch.cat([x, stack_feature], dim=1)


class DownSampleWithLocalPMFSBlock(nn.Module):

    def __init__(self, in_channel, base_channel, kernel_size, unit, growth_rate, downsample=True):
        super(DownSampleWithLocalPMFSBlock, self).__init__()

        self.downsample = ConvBlock(
            in_channel=in_channel,
            out_channel=base_channel,
            kernel_size=kernel_size,
            stride=(2 if downsample else 1),
            batch_norm=True,
            preactivation=True,
        )

        self.dfs_with_pmfs = DenseFeatureStackWithLocalPMFSBlock(
            in_channel=base_channel,
            kernel_size=3,
            unit=unit,
            growth_rate=growth_rate,
        )

    def forward(self, x):
        x = self.downsample(x)
        x = self.dfs_with_pmfs(x)
        return x


#######################################################################################################################


class Backbone(nn.Module):
    def __init__(self, which_resnet=50, device='cuda:0'):
        super(Backbone, self).__init__()
        self.backbone = load_resnet(which_resnet)
        self.backbone.to(device)
        self.backbone.eval()

    @torch.no_grad()
    def forward(self, x):
        return self.backbone(x)


class Decoder(nn.Module):
    def __init__(self, in_channels=1, out_channels=35, version="BASIC",
                 basic_module=DownSampleWithLocalPMFSBlock,
                 global_module=GlobalPMFSBlock_AP_Separate,
                 pretrainedfea=False, pretrain_channels=None, skip_spatial_attention=False):
        super(Decoder, self).__init__()

        self.version = version
        self.pretrainedfea = pretrainedfea
        self.skip_spatial_attention = skip_spatial_attention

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
            if self.pretrainedfea:
                self.adapter.extend(
                    [ConvBlock(
                        in_channel=pretrain_channels[i] if j == 0 else downsample_channels[i],
                        out_channel=downsample_channels[i],
                        kernel_size=3,
                        stride=(2, 1, 1),
                        batch_norm=True,
                        preactivation=True,
                    ) for j in range(i + 1)]
                )
            else:
                self.down_convs.append(
                    basic_module(
                        in_channel=(in_channels if i == 0 else downsample_channels[i - 1]),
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

    def forward(self, x):
        if self.pretrainedfea:
            x1, x2, x3 = self.adapter[0](x[0]), self.adapter[2](self.adapter[1](x[1])), self.adapter[5](
                self.adapter[4](self.adapter[3](x[2])))
        else:
            x1 = self.down_convs[0](x)
            x2 = self.down_convs[1](x1)
            x3 = self.down_convs[2](x2)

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


class Net(nn.Module):
    def __init__(self, which_resnet=None, in_channels=3, out_channels=1, version="BASIC",
                 pretrain_channels=[64, 128, 256], device='cuda:0', skip_spatial_attention=False):
        super(Net, self).__init__()
        self.skip_spatial_attention = skip_spatial_attention
        self.pretrainedfea = which_resnet is not None
        if self.pretrainedfea:
            self.backbone = Backbone(which_resnet, device=device)

        self.decoder = Decoder(in_channels=in_channels, out_channels=out_channels, version=version,
                               pretrainedfea=self.pretrainedfea, pretrain_channels=pretrain_channels,
                               skip_spatial_attention=self.skip_spatial_attention)

    def forward(self, x):
        if self.pretrainedfea:
            b, c, d, h, w = x.size()
            x = self.backbone(x.permute((0, 2, 1, 3, 4)).contiguous().view(-1, c, h, w))
            x = [x[i].view(b, d, -1, h // (2 ** (i + 1)), w // (2 ** (i + 1))).permute((0, 2, 1, 3, 4)).contiguous() for
                 i in range(3)]

        return self.decoder(x)


if __name__ == "__main__":
    x = torch.randn((8, 3, 8, 224, 224)).float()
    net = Net(which_resnet=None, version="TINY", device='cpu')
    print(net(x).size())
