import torch
import torch.nn as nn
import torchvision.models
import math
import torch.nn.functional as F


class Identity(nn.Module):
    def __init__(self):
        super(Identity, self).__init__()

    def forward(self, x):
        return x


class PositionalEncoding(nn.Module):
    def __init__(self, dim_model, dropout_p, max_len):
        super().__init__()
        # Modified version from: https://pytorch.org/tutorials/beginner/transformer_tutorial.html
        # max_len determines how far the position can have an effect on a token (window)

        # Info
        self.dropout = nn.Dropout(dropout_p)

        # Encoding - From formula
        pos_encoding = torch.zeros(max_len, dim_model)
        positions_list = torch.arange(0, max_len, dtype=torch.float).view(-1, 1)  # 0, 1, 2, 3, 4, 5
        division_term = torch.exp(
            torch.arange(0, dim_model, 2).float() * (-math.log(10000.0)) / dim_model)  # 1000^(2i/dim_model)

        # PE(pos, 2i) = sin(pos/1000^(2i/dim_model))
        pos_encoding[:, 0::2] = torch.sin(positions_list * division_term)

        # PE(pos, 2i + 1) = cos(pos/1000^(2i/dim_model))
        pos_encoding[:, 1::2] = torch.cos(positions_list * division_term)

        # Saving buffer (same as parameter without gradients needed)
        pos_encoding = pos_encoding.unsqueeze(0).transpose(0, 1)
        self.register_buffer("pos_encoding", pos_encoding)

    def forward(self, token_embedding: torch.tensor) -> torch.tensor:
        # Residual connection + pos encoding
        return self.dropout(token_embedding + self.pos_encoding[:token_embedding.size(0), :])


class MobilenetTransformer(nn.Module):
    def __init__(self, num_classes, d_model=1000, layer_norm_eps=1e-5):
        super(MobilenetTransformer, self).__init__()
        self.num_classes = num_classes
        self.d_model = d_model
        self.model = torchvision.models.mobilenet_v3_small(pretrained=True)
        self.model.fc = Identity()
        self.num_layers = 1
        self.positional_encoding = PositionalEncoding(d_model, dropout_p=0.1, max_len=100)
        encoder_layer = nn.TransformerEncoderLayer(d_model=self.d_model, nhead=4, dropout=0.1,
                                                   batch_first=False, activation="relu", layer_norm_eps=layer_norm_eps)
        encoder_norm = nn.LayerNorm(self.d_model, eps=layer_norm_eps)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer=encoder_layer, num_layers=self.num_layers,
                                                         norm=encoder_norm)

        self.classifier = nn.Sequential(
            nn.Dropout(0.25, inplace=False),
            nn.Linear(self.d_model, self.d_model // 2),
            nn.ReLU(inplace=False),
            nn.Dropout(0.25, inplace=False),
            nn.Linear(self.d_model // 2, self.d_model // 4),
            nn.ReLU(inplace=False),
            nn.Dropout(0.25, inplace=False),
            nn.Linear(self.d_model // 4, num_classes),
        )
        self._reset_parameters()

    def _reset_parameters(self):
        r"""Initiate parameters in the transformer model."""

        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)


    def replace_classifier(self, num_classes):
        self.num_classes = num_classes
        self.classifier = nn.Sequential(
            nn.Dropout(0.25, inplace=False),
            nn.Linear(self.d_model, self.d_model // 2),
            nn.ReLU(inplace=False),
            nn.Dropout(0.25, inplace=False),
            nn.Linear(self.d_model // 2, self.d_model // 4),
            nn.ReLU(inplace=False),
            nn.Dropout(0.25, inplace=False),
            nn.Linear(self.d_model // 4, num_classes),
        )

    def transfer_learning(self, num_classes):
        for p in self.parameters():
            p.requires_grad = False

        self.replace_classifier(num_classes)

    def fine_tuning(self):
        for p in self.parameters():
            p.requires_grad = True

        for p in self.model.parameters():
            p.requires_grad = False

    def forward(self, x):
        # If nº of channels is equal to 1, reshape to have 3
        if x.size(1) == 1:
            x = torch.cat((x, x, x), dim=1)
        timesteps = x.size(2)
        result_cnn = []
        for i in range(timesteps):
            input_t = x[:, :, i, ...]
            output = self.model(input_t)
            result_cnn.append(output)
        x = torch.stack(result_cnn, dim=1)
        # x = x.view(x.size(1), x.size(0), x.size(2))

        out = self.positional_encoding((x * math.sqrt(self.d_model)).permute(1, 0, 2))

        # out = out.permute(1, 0, 2)

        out = self.transformer_encoder(out)

        out = out.permute(1, 0, 2)

        out = F.avg_pool2d(out, (out.size(1), 1))

        out = torch.reshape(out, (out.size(0), out.size(2)))

        x = self.classifier(out)
        return x


if __name__ == '__main__':
    from thop import profile
    from ptflops import get_model_complexity_info
    import torch.nn.functional as F
    B, C, T, H, W = 1, 1, 60, 112, 112
    input_tensor = torch.randn(B, C, T, H, W)
    model = MobilenetTransformer(num_classes=6, d_model=1000)

    print(model)
    output = model(input_tensor)
    print(output.size())

    pytorch_total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # flops, prms = profile(model, input_size=(B, C, T, H, W))

    macs, params = get_model_complexity_info(model, (C, T, H, W), as_strings=True,
                                             print_per_layer_stat=True, verbose=True)
    print('{:<30}  {:<8}'.format('Computational complexity: ', macs))
    print('{:<30}  {:<8}'.format('Number of parameters: ', params))
    print("Total number of trainable parameters: ", pytorch_total_params)
    # print("Total number of FLOPs: ", flops)