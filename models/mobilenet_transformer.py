import torch
import torch.nn as nn
import torchvision.models
import math
import torch.nn.functional as F
from models.models_utils import forward_multihead

class Identity(nn.Module):
    def __init__(self):
        super(Identity, self).__init__()

    def forward(self, x):
        return x


class PositionalEncoding(nn.Module):

    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):
        """
        Args:
            x: Tensor, shape [seq_len, batch_size, embedding_dim]
        """
        x = x + self.pe[:x.size(0)]
        return self.dropout(x)


class MobilenetTransformer(nn.Module):
    def __init__(self, num_classes, d_model=256, layer_norm_eps=1e-5, num_heads=2, num_layers=2,
                 max_features_queue_size=60, use_mask=False):
        super(MobilenetTransformer, self).__init__()
        self.max_features_queue_size = max_features_queue_size
        self.feature_queue = None
        self.use_mask = use_mask
        self.num_classes = num_classes
        self.d_model = d_model
        self.model = torchvision.models.mobilenet_v2(pretrained=True)
        self.model.classifier = Identity()
        self.latent_dim = d_model
        self.latent_space = nn.Sequential(nn.Linear(1280, self.latent_dim),
                                          nn.ReLU())
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.positional_encoding = PositionalEncoding(d_model, max_len=100)
        encoder_layer = nn.TransformerEncoderLayer(d_model=self.d_model, nhead=self.num_heads, dropout=0.1,
                                                   batch_first=False, activation="gelu", layer_norm_eps=layer_norm_eps)
        encoder_norm = nn.LayerNorm(self.d_model, eps=layer_norm_eps)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer=encoder_layer, num_layers=self.num_layers,
                                                         norm=encoder_norm)

        self.classifier = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(self.d_model, self.d_model // 2),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(self.d_model // 2, num_classes)
        )
        self._reset_parameters()
        self.reset_state()

        for p in self.model.parameters():
            p.requires_grad = False

    @staticmethod
    def generate_square_subsequent_mask(sz: int, device):
        """Generates an upper-triangular matrix of -inf, with zeros on diag."""
        x = torch.ones(sz, sz, device=device) * float('-inf')
        l = x.shape[0]
        diagonal = 1
        arange = torch.arange(l, device=device)
        mask = arange.expand(l, l)
        arange_shape = [int(s) for s in arange.shape]
        new_dim = len(arange_shape)
        arange = arange.unsqueeze(new_dim)
        arange = arange + diagonal
        mask = mask >= arange
        return x.masked_fill(mask == 0, 0)

    def _reset_parameters(self):
        r"""Initiate parameters in the transformer model."""

        for p in self.transformer_encoder.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    @staticmethod
    def normalize_images(x):
        # If nº of channels is equal to 1, reshape to have 3
        if x.size(1) == 1:
            x = torch.cat((x, x, x), dim=1)
        with torch.no_grad():
            x[:, 0] -= 0.485
            x[:, 0] /= 0.229
            x[:, 1] -= 0.456
            x[:, 1] /= 0.224
            x[:, 2] -= 0.406
            x[:, 2] /= 0.225
        return x

    def replace_classifier(self, num_classes):
        self.num_classes = num_classes
        self.classifier = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(self.d_model, self.d_model // 2),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(self.d_model // 2, num_classes)
        )

    def transfer_learning(self, num_classes):
        for p in self.parameters():
            p.requires_grad = False

        self.replace_classifier(num_classes)

    def fine_tuning(self):
        for p in self.parameters():
            p.requires_grad = True

        # for p in self.model.parameters():
        #     p.requires_grad = False

    def process_with_cnn(self, x):
        batch_size, channel_x, timesteps, h_x, w_x = x.shape
        x = x.permute(0, 2, 1, 3, 4)
        conv_input = torch.reshape(x, (batch_size * timesteps, channel_x, h_x, w_x))
        conv_output = self.latent_space(self.model(conv_input))
        x = conv_output.view(batch_size, timesteps, self.latent_dim)
        return x

    def get_attention_weights(self, x=None):
        if x is None:
            x = self.feature_queue
        else:
            x = self.normalize_images(x)
            x = self.process_with_cnn(x)
            x = x.permute(1, 0, 2)

        src = self.positional_encoding(x)
        attention_weights = []
        if self.use_mask:
            mask = self.generate_square_subsequent_mask(int(src.shape[0]), x.device)
            for mod in self.transformer_encoder.layers:
                _, att_weights = forward_multihead(mod.self_attn, src, src, src, attn_mask=mask)
                attention_weights.append(att_weights)
        return attention_weights

    def forward(self, x):
        x = self.normalize_images(x)
        x = self.process_with_cnn(x)

        out = self.positional_encoding(x.permute(1, 0, 2))
        if self.use_mask:
            mask = self.generate_square_subsequent_mask(int(out.shape[0]), x.device)
            out = self.transformer_encoder(out, mask)
        else:
            out = self.transformer_encoder(out)

        out = out.permute(1, 0, 2)

        out = F.avg_pool2d(out, (int(out.shape[1]), 1))

        out = torch.reshape(out, (out.size(0), out.size(2)))

        x = self.classifier(out)
        return x

    def reset_state(self):
        self.feature_queue = None

    def add_to_features_queue(self, x):
        x = x.permute(1, 0, 2)
        if self.feature_queue is None:
            self.feature_queue = x
        else:
            self.feature_queue = torch.cat((self.feature_queue, x), dim=0)
            if self.feature_queue.shape[0] > self.max_features_queue_size:
                self.feature_queue = self.feature_queue[1:]

        return self.feature_queue

    def stateful_prediction(self, x):
        assert x.size(0) == 1
        x = self.normalize_images(x)
        if len(x.shape) < 5:
            x = torch.reshape(x, (x.shape[0], x.shape[1], 1, x.shape[2], x.shape[3]))

        x = self.process_with_cnn(x)

        x = self.add_to_features_queue(x)

        out = self.positional_encoding(x)

        if self.use_mask:
            mask = self.generate_square_subsequent_mask(out.size(0), x.device)
            out = self.transformer_encoder(out, mask)
        else:
            out = self.transformer_encoder(out)

        out = out.permute(1, 0, 2)

        out = F.avg_pool2d(out, (int(out.shape[1]), 1))

        out = torch.reshape(out, (out.size(0), out.size(2)))

        x = self.classifier(out)
        return x


if __name__ == '__main__':
    from ptflops import get_model_complexity_info
    import torch.nn.functional as F
    B, C, T, H, W = 16, 3, 60, 144, 144
    input_tensor = torch.randn(B, C, T, H, W)
    model = MobilenetTransformer(num_classes=30, d_model=256, num_heads=4, num_layers=1, use_mask=True)

    print(torch.__version__)

    print(model)
    output = model(input_tensor)
    print(output.size())
    model.eval()

    def measure_time_performance(model, input_tensor, iterations=100):
        import time
        measures = []
        model.cuda()
        input_tensor = input_tensor.cuda()

        with torch.no_grad():
            output = model(input_tensor)

        with torch.no_grad():
            for i in range(iterations):
                input_tensor = torch.rand(B, C, T, H, W).cuda()
                start_time = time.time_ns()
                output = model(input_tensor).cpu().numpy()
                end_time = time.time_ns()
                measures.append(end_time-start_time)
        from statistics import mean, stdev
        print("Mean", mean(measures) * 1e-6, "Stdev", stdev(measures) * 1e-6)
        print(measures)
        exit(0)

    measure_time_performance(model, input_tensor, iterations=100)

    y = model.get_attention_weights(input_tensor)

    dark_image = torch.zeros(B, C, H, W, dtype=torch.float)

    model.eval()
    with torch.no_grad():
        for i in range(60):
            output = F.softmax(model.stateful_prediction(dark_image), dim=1)

    pytorch_total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # flops, prms = profile(model, input_size=(B, C, T, H, W))

    # for p in model.parameters():
    #     p.requires_grad = True

    macs, params = get_model_complexity_info(model, (C, T, H, W), as_strings=True,
                                             print_per_layer_stat=True, verbose=True)
    print('{:<30}  {:<8}'.format('Computational complexity: ', macs))
    print('{:<30}  {:<8}'.format('Number of parameters: ', params))
    print("Total number of trainable parameters: ", pytorch_total_params)
    # print("Total number of FLOPs: ", flops)