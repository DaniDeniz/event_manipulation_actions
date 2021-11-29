import torch
import pytorch_lightning as pl
import torch.nn as nn
import torch.nn.functional as F
import torchvision


class Conv3DBN(nn.Module):

    def __init__(self, in_channels, filters, num_frames, num_row, num_col, padding=0,
                 strides=(1, 1, 1), use_bias=False, name=None):
        super(Conv3DBN, self).__init__()
        self.conv1 = nn.Conv3d(in_channels, filters,
                               kernel_size=(num_frames, num_row, num_col),
                               stride=strides, padding=padding, bias=use_bias)
        self.bn = nn.BatchNorm3d(filters, affine=True)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn(x)
        x = F.relu(x, inplace=True)
        return x


class InceptionBlock3D(nn.Module):
    def __init__(self, in_channels, out_0, out_1a, out_1b, out_2a, out_2b, out_3b):
        super(InceptionBlock3D, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_0 + out_1b + out_2b + out_3b
        self.branch_0 = Conv3DBN(in_channels, out_0, 1, 1, 1, padding=0)
        self.branch_1 = nn.Sequential(
            Conv3DBN(in_channels, out_1a, 1, 1, 1, padding=0),
            Conv3DBN(out_1a, out_1b, 3, 3, 3, padding=1)
        )
        self.branch_2 = nn.Sequential(
            Conv3DBN(in_channels, out_2a, 1, 1, 1, padding=0),
            Conv3DBN(out_2a, out_2b, 3, 3, 3, padding=1)
        )
        self.branch_3 = nn.Sequential(
            nn.MaxPool3d(kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=1),
            Conv3DBN(in_channels, out_3b, 1, 1, 1, strides=(1, 1, 1), padding=0)
        )

    def forward(self, x):
        x = torch.cat((self.branch_0(x), self.branch_1(x), self.branch_2(x), self.branch_3(x)), 1)
        return x


class LogitsLayer(nn.Module):
    def __init__(self):
        super(LogitsLayer, self).__init__()

    def forward(self, x):
        x = torch.mean(x, dim=1, keepdim=False)
        return x


class RGBI3D(nn.Module):
    def __init__(self, num_classes, in_channels=1):
        super(RGBI3D, self).__init__()
        self.num_classes = num_classes
        # Downsampling via convolution (spatial and temporal)
        self.conv1 = Conv3DBN(in_channels, 64, 7, 7, 7, strides=(2, 2, 2), padding=3)

        # Downsampling (spatial only)
        self.max_pooling1 = nn.MaxPool3d((1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))
        self.conv2 = Conv3DBN(64, 64, 1, 1, 1, strides=(1, 1, 1), padding=0)
        self.conv3 = Conv3DBN(64, 192, 3, 3, 3, strides=(1, 1, 1), padding=1)
        #
        # Downsampling (spatial only)
        self.max_pooling2 = nn.MaxPool3d((1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))
        #
        # # Mixed_3 branch
        self.mixed_3b = InceptionBlock3D(192,
                                         out_0=64,
                                         out_1a=96,
                                         out_1b=128,
                                         out_2a=16,
                                         out_2b=32,
                                         out_3b=32)

        self.mixed_3c = InceptionBlock3D(self.mixed_3b.out_channels,
                                         out_0=128,
                                         out_1a=128,
                                         out_1b=192,
                                         out_2a=32,
                                         out_2b=96,
                                         out_3b=64)

        self.mixed_3 = nn.Sequential(self.mixed_3b,
                                     self.mixed_3c)

        # Downsampling (spatial and temporal)
        self.max_pooling3 = nn.MaxPool3d((3, 3, 3), stride=(2, 2, 2), padding=(1, 1, 1))

        self.mixed_4b = InceptionBlock3D(self.mixed_3c.out_channels,
                                         out_0=192,
                                         out_1a=96,
                                         out_1b=208,
                                         out_2a=16,
                                         out_2b=48,
                                         out_3b=64)

        self.mixed_4c = InceptionBlock3D(self.mixed_4b.out_channels,
                                         out_0=160,
                                         out_1a=112,
                                         out_1b=224,
                                         out_2a=24,
                                         out_2b=64,
                                         out_3b=64)

        self.mixed_4d = InceptionBlock3D(self.mixed_4c.out_channels,
                                         out_0=128,
                                         out_1a=128,
                                         out_1b=256,
                                         out_2a=24,
                                         out_2b=64,
                                         out_3b=64)

        self.mixed_4e = InceptionBlock3D(self.mixed_4d.out_channels,
                                         out_0=112,
                                         out_1a=144,
                                         out_1b=288,
                                         out_2a=32,
                                         out_2b=64,
                                         out_3b=64)

        self.mixed_4f = InceptionBlock3D(self.mixed_4e.out_channels,
                                         out_0=256,
                                         out_1a=160,
                                         out_1b=320,
                                         out_2a=32,
                                         out_2b=128,
                                         out_3b=128)

        self.mixed_4 = nn.Sequential(self.mixed_4b,
                                     self.mixed_4c,
                                     self.mixed_4d,
                                     self.mixed_4e,
                                     self.mixed_4f)

        # Downsampling (spatial and temporal)
        self.max_pooling4 = nn.MaxPool3d((2, 2, 2), stride=(2, 2, 2), padding=0)

        self.mixed_5b = InceptionBlock3D(self.mixed_4f.out_channels,
                                         out_0=256,
                                         out_1a=160,
                                         out_1b=320,
                                         out_2a=32,
                                         out_2b=128,
                                         out_3b=128)
        self.mixed_5c = InceptionBlock3D(self.mixed_5b.out_channels,
                                         out_0=384,
                                         out_1a=192,
                                         out_1b=384,
                                         out_2a=48,
                                         out_2b=128,
                                         out_3b=128)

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
        x = self.max_pooling1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.max_pooling2(x)
        x = self.mixed_3(x)
        x = self.max_pooling3(x)
        x = self.mixed_4(x)
        x = self.max_pooling4(x)
        x = self.mixed_5b(x)
        x = self.mixed_5c(x)
        x = F.avg_pool3d(x, kernel_size=(2, x.size(3), x.size(4)), stride=(1, 1, 1))
        x = self.dropout1(x)
        x = self.final_conv(x)
        x = x.view(x.size(0), -1, self.num_classes)

        x = self.logits(x)
        return x


if __name__ == '__main__':
    from ptflops import get_model_complexity_info
    B, C, T, H, W = 1, 3, 60, 144, 144
    input_tensor = torch.randn(B, C, T, H, W)
    model = RGBI3D(num_classes=30, in_channels=3)
    print(model)
    output = model(input_tensor)
    print(output.size())
    pytorch_total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("Total number of trainable parameters: ", pytorch_total_params)

    macs, params = get_model_complexity_info(model, (C, T, H, W), as_strings=True,
                                             print_per_layer_stat=True, verbose=True)
    print('{:<30}  {:<8}'.format('Computational complexity: ', macs))
    print('{:<30}  {:<8}'.format('Number of parameters: ', params))