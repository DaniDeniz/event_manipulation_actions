import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class Gating3D(nn.Module):
    def __init__(self, in_channels):
        super(Gating3D, self).__init__()
        self.in_channels = in_channels
        self.conv = nn.Conv3d(self.in_channels, self.in_channels, kernel_size=(1, 1, 1), bias=False)

    def forward(self, x):
        w = F.avg_pool3d(x, kernel_size=(x.size(-3), x.size(-2), x.size(-1)), stride=(1, 1, 1))
        w = self.conv(w)
        tile_multiples = [1, 1, x.size(-3), x.size(-2), x.size(-1)]
        weights_g = torch.tile(w, tile_multiples)
        weights_g = torch.sigmoid(weights_g)
        x = torch.mul(weights_g, x)
        return x


class Conv3DBN(nn.Module):

    def __init__(self, in_channels, filters, kernel_size=(1, 1, 1), padding=(0, 0, 0),
                 strides=(1, 1, 1), scope=""):
        super(Conv3DBN, self).__init__()
        self.conv1 = nn.Conv3d(in_channels, filters,
                               kernel_size=kernel_size,
                               stride=strides, padding=padding, bias=False)

        self.bn = nn.BatchNorm3d(filters, affine=True)
        self.name = scope

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn(x)
        x = F.relu(x)
        return x


class Conv3DSpatioTemporal(nn.Module):
    def __init__(self, in_channels, out_channels,
                 kernel_size,
                 stride=(1, 1, 1),
                 padding=(0, 0, 0),
                 separable=True, scope=""):

        super(Conv3DSpatioTemporal, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.separable = separable
        self.name = scope

        assert len(kernel_size) == 3
        spatial_kernel_size = (1, kernel_size[1], kernel_size[2])
        temporal_kernel_size = (kernel_size[0], 1, 1)
        if isinstance(stride, tuple) and len(stride) == 3:
            spatial_stride = (1, stride[1], stride[2])
            temporal_stride = (stride[0], 1, 1)
        else:
            spatial_stride = (1, stride, stride)
            temporal_stride = (stride, 1, 1)
        if isinstance(stride, tuple) and len(padding) == 3:
            spatial_padding = (0, padding[1], padding[2])
            temporal_padding = (padding[0], 0, 0)
        else:
            spatial_padding = (1, padding, padding)
            temporal_padding = (padding, 0, 0)

        self.conv_spatial = nn.Conv3d(self.in_channels, self.out_channels,
                                      kernel_size=spatial_kernel_size,
                                      stride=spatial_stride,
                                      padding=spatial_padding,
                                      bias=False)
        self.bn_spatial = nn.BatchNorm3d(self.out_channels,
                                         momentum=0.999,
                                         affine=True)

        self.conv_temporal = nn.Conv3d(self.out_channels, self.out_channels,
                                       kernel_size=temporal_kernel_size,
                                       stride=temporal_stride,
                                       padding=temporal_padding,
                                       bias=True)

    def forward(self, x):
        x = self.conv_spatial(x)
        x = self.bn_spatial(x)
        x = F.relu(x)
        x = self.conv_temporal(x)
        x = F.relu(x)
        return x


class InceptionBlock3D(nn.Module):
    def __init__(self, in_channels, out_0_0a, out_1_0a, out_1_0b, out_2_0a, out_2_0b, out_3_0b,
                 temporal_kernel_size=3, use_gating=False, block=""):
        super(InceptionBlock3D, self).__init__()
        self.name = block
        self.in_channels = in_channels
        self.out_channels = out_0_0a + out_1_0b + out_2_0b + out_3_0b
        self.branch_0 = Conv3DSpatioTemporal(in_channels, out_0_0a, kernel_size=(1, 1, 1),
                                             scope='Conv3d_{}_0a_1x1'.format(block))
        if use_gating:
            self.branch_0 = nn.Sequential(
                self.branch_0,
                Gating3D(in_channels=out_0_0a))
        self.branch_1 = nn.Sequential(
            Conv3DSpatioTemporal(in_channels, out_1_0a, kernel_size=(1, 1, 1),
                                 scope='Conv3d_{}_1a_1x1'.format(block)),
            Conv3DSpatioTemporal(out_1_0a, out_1_0b, kernel_size=(temporal_kernel_size, 3, 3),
                                 padding=(temporal_kernel_size // 2, 1, 1),
                                 scope='Conv3d_{}_1b_3x3'.format(block))
        )
        if use_gating:
            self.branch_1 = nn.Sequential(self.branch_1,
                                          Gating3D(in_channels=out_1_0b))
        self.branch_2 = nn.Sequential(
            Conv3DSpatioTemporal(in_channels, out_2_0a, kernel_size=(1, 1, 1),
                                 scope='Conv3d_{}_2a_1x1'.format(block)),
            Conv3DSpatioTemporal(out_2_0a, out_2_0b, kernel_size=(temporal_kernel_size, 3, 3),
                                 padding=(temporal_kernel_size // 2, 1, 1),
                                 scope='Conv3d_{}_2b_3x3'.format(block))
        )
        if use_gating:
            self.branch_2 = nn.Sequential(self.branch_2,
                                          Gating3D(in_channels=out_2_0b))
        self.branch_3 = nn.Sequential(
            nn.MaxPool3d((3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1)),
            Conv3DSpatioTemporal(in_channels, out_3_0b, kernel_size=(1, 1, 1),
                                 scope='Conv3d_{}_3b_1x1'.format(block))
        )
        if use_gating:
            self.branch_3 = nn.Sequential(self.branch_3,
                                          Gating3D(in_channels=out_3_0b))

    def forward(self, x):
        x = torch.cat((self.branch_0(x), self.branch_1(x), self.branch_2(x), self.branch_3(x)), 1)
        return x


class LogitsLayer(nn.Module):
    def __init__(self):
        super(LogitsLayer, self).__init__()

    def forward(self, x):
        x = torch.mean(x, dim=1, keepdim=False)
        return x


class S3DG(nn.Module):
    def __init__(self, num_classes=30, in_channels=1,
                 temporal_conv_startat='Conv3d_2c_3x3',
                 gating_startat='Conv3d_2c_3x3'):
        super(S3DG, self).__init__()
        self.num_classes = num_classes

        t = 1
        use_gating = False
        self.conv1 = Conv3DBN(in_channels, 64, kernel_size=(3, 7, 7), strides=(2, 2, 2), padding=(1, 3, 3))

        self.max_pool1 = nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))
        endpoint = "Conv3d_2b_1x1"
        self.conv3d_2b_1x1 = Conv3DSpatioTemporal(64, 64, kernel_size=(1, 1, 1), stride=(1, 1, 1),
                                                  scope=endpoint)
        endpoint = 'Conv3d_2c_3x3'
        if temporal_conv_startat == endpoint:
            t = 3
        if gating_startat == endpoint:
            use_gating = True

        self.conv3d_2c_3x3 = Conv3DSpatioTemporal(64, 192, kernel_size=(t, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1),
                                                  scope=endpoint)
        if use_gating:
            self.conv3d_2c_3x3 = nn.Sequential(self.conv3d_2c_3x3,
                                               Gating3D(in_channels=192))
        self.max_pool2 = nn.MaxPool3d((1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))

        endpoint = "Mixed_3b"
        if temporal_conv_startat == endpoint:
            t = 3
        if gating_startat == endpoint:
            use_gating = True
        self.mixed_3b = InceptionBlock3D(192,
                                         out_0_0a=64,
                                         out_1_0a=96,
                                         out_1_0b=128,
                                         out_2_0a=16,
                                         out_2_0b=32,
                                         out_3_0b=32,
                                         temporal_kernel_size=t,
                                         use_gating=use_gating,
                                         block="3b")
        endpoint = "Mixed_3c"
        if temporal_conv_startat == endpoint:
            t = 3
        if gating_startat == endpoint:
            use_gating = True

        self.mixed_3c = InceptionBlock3D(self.mixed_3b.out_channels,
                                         out_0_0a=128,
                                         out_1_0a=128,
                                         out_1_0b=192,
                                         out_2_0a=32,
                                         out_2_0b=96,
                                         out_3_0b=64,
                                         temporal_kernel_size=t,
                                         use_gating=use_gating,
                                         block="3c")

        self.mixed_3 = nn.Sequential(self.mixed_3b,
                                     self.mixed_3c)

        self.max_pool3 = nn.MaxPool3d((3, 3, 3), stride=(2, 2, 2), padding=(1, 1, 1))

        endpoint = "Mixed_4b"
        if temporal_conv_startat == endpoint:
            t = 3
        if gating_startat == endpoint:
            use_gating = True

        self.mixed_4b = InceptionBlock3D(self.mixed_3c.out_channels,
                                         out_0_0a=192,
                                         out_1_0a=96,
                                         out_1_0b=208,
                                         out_2_0a=16,
                                         out_2_0b=48,
                                         out_3_0b=64,
                                         temporal_kernel_size=t,
                                         use_gating=use_gating,
                                         block="4b")

        endpoint = "Mixed_4c"
        if temporal_conv_startat == endpoint:
            t = 3
        if gating_startat == endpoint:
            use_gating = True

        self.mixed_4c = InceptionBlock3D(self.mixed_4b.out_channels,
                                         out_0_0a=160,
                                         out_1_0a=112,
                                         out_1_0b=224,
                                         out_2_0a=24,
                                         out_2_0b=64,
                                         out_3_0b=64,
                                         temporal_kernel_size=t,
                                         use_gating=use_gating,
                                         block="4c")

        endpoint = "Mixed_4d"
        if temporal_conv_startat == endpoint:
            t = 3
        if gating_startat == endpoint:
            use_gating = True

        self.mixed_4d = InceptionBlock3D(self.mixed_4c.out_channels,
                                         out_0_0a=128,
                                         out_1_0a=128,
                                         out_1_0b=256,
                                         out_2_0a=24,
                                         out_2_0b=64,
                                         out_3_0b=64,
                                         temporal_kernel_size=t,
                                         use_gating=use_gating,
                                         block="4d")

        endpoint = "Mixed_4e"
        if temporal_conv_startat == endpoint:
            t = 3
        if gating_startat == endpoint:
            use_gating = True

        self.mixed_4e = InceptionBlock3D(self.mixed_4d.out_channels,
                                         out_0_0a=112,
                                         out_1_0a=144,
                                         out_1_0b=288,
                                         out_2_0a=32,
                                         out_2_0b=64,
                                         out_3_0b=64,
                                         temporal_kernel_size=t,
                                         use_gating=use_gating,
                                         block="4e")

        endpoint = "Mixed_4f"
        if temporal_conv_startat == endpoint:
            t = 3
        if gating_startat == endpoint:
            use_gating = True

        self.mixed_4f = InceptionBlock3D(self.mixed_4e.out_channels,
                                         out_0_0a=256,
                                         out_1_0a=160,
                                         out_1_0b=320,
                                         out_2_0a=32,
                                         out_2_0b=128,
                                         out_3_0b=128,
                                         temporal_kernel_size=t,
                                         use_gating=use_gating,
                                         block="4f")

        self.mixed_4 = nn.Sequential(self.mixed_4b,
                                     self.mixed_4c,
                                     self.mixed_4d,
                                     self.mixed_4e,
                                     self.mixed_4f)

        self.max_pool4 = nn.MaxPool3d((2, 2, 2), stride=(2, 2, 2), padding=(0, 0, 0))

        endpoint = "Mixed_5b"
        if temporal_conv_startat == endpoint:
            t = 3
        if gating_startat == endpoint:
            use_gating = True

        self.mixed_5b = InceptionBlock3D(self.mixed_4f.out_channels,
                                         out_0_0a=256,
                                         out_1_0a=160,
                                         out_1_0b=320,
                                         out_2_0a=32,
                                         out_2_0b=128,
                                         out_3_0b=128,
                                         temporal_kernel_size=t,
                                         use_gating=use_gating,
                                         block="5b")
        endpoint = "Mixed_5c"
        if temporal_conv_startat == endpoint:
            t = 3
        if gating_startat == endpoint:
            use_gating = True

        self.mixed_5c = InceptionBlock3D(self.mixed_5b.out_channels,
                                         out_0_0a=384,
                                         out_1_0a=192,
                                         out_1_0b=384,
                                         out_2_0a=48,
                                         out_2_0b=128,
                                         out_3_0b=128,
                                         temporal_kernel_size=t,
                                         use_gating=use_gating,
                                         block="5c")

        self.mixed_5 = nn.Sequential(self.mixed_5b,
                                     self.mixed_5c)

        self.dropout1 = nn.Dropout(p=0.5)

        self.final_conv = nn.Conv3d(self.mixed_5c.out_channels, self.num_classes,
                                    kernel_size=(1, 1, 1), padding=0, bias=True)
        self.logits = LogitsLayer()

    def replace_classifier(self, num_classes):
        self.num_classes = num_classes
        self.final_conv = nn.Conv3d(self.mixed_5c.out_channels, self.num_classes,
                                    kernel_size=(1, 1, 1), padding=0, bias=True)

    def transfer_learning(self, num_classes):
        for p in self.parameters():
            p.requires_grad = False
        self.replace_classifier(num_classes)

        for p in self.logits.parameters():
            p.requires_grad = True

    def fine_tuning(self):
        for p in self.parameters():
            p.requires_grad = True

    def forward(self, x):
        x = self.conv1(x)
        x = self.max_pool1(x)
        x = self.conv3d_2b_1x1(x)
        x = self.conv3d_2c_3x3(x)
        x = self.max_pool2(x)
        x = self.mixed_3(x)
        x = self.max_pool3(x)
        x = self.mixed_4(x)
        x = self.max_pool4(x)
        x = self.mixed_5(x)
        x = F.avg_pool3d(x, kernel_size=(2, x.size(3), x.size(4)), stride=(1, 1, 1))
        x = self.dropout1(x)
        x = self.final_conv(x)
        x = x.view(x.size(0), -1, self.num_classes)
        x = self.logits(x)
        return x


if __name__ == '__main__':
    B, C, T, H, W = 1, 1, 60, 100, 100
    input_tensor = torch.randn(B, C, T, H, W)
    model = S3DG(num_classes=30)
    print(model)
    output = model(input_tensor)
    print(output.size())
    pytorch_total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("Total number of trainable parameters: ", pytorch_total_params)
    # flops, prms = profile(model, input_size=(B, C, T, H, W))
    # print("Total number of FLOPs: ", flops)
