import torch
import torch.nn as nn
import torchvision.models


class Identity(nn.Module):
    def __init__(self):
        super(Identity, self).__init__()

    def forward(self, x):
        return x


class TimeDistributed(nn.Module):
    "Applies a module over tdim identically for each step"

    def __init__(self, module, low_mem=False, tdim=1):
        super(TimeDistributed, self).__init__()
        self.module = module
        self.low_mem = low_mem
        self.tdim = tdim

    def forward(self, *args, **kwargs):
        "input x with shape:(bs,seq_len,channels,width,height)"
        if self.low_mem or self.tdim != 1:
            return self.low_mem_forward(*args)
        else:
            # only support tdim=1
            inp_shape = args[0].shape
            bs, seq_len = inp_shape[0], inp_shape[1]
            out = self.module(*[x.view(bs * seq_len, *x.shape[2:]) for x in args], **kwargs)
            out_shape = out.shape
            return out.view(bs, seq_len, *out_shape[1:])

    def low_mem_forward(self, *args, **kwargs):
        "input x with shape:(bs,seq_len,channels,width,height)"
        tlen = args[0].shape[self.tdim]
        args_split = [torch.unbind(x, dim=self.tdim) for x in args]
        out = []
        for i in range(tlen):
            out.append(self.module(*[args[i] for args in args_split]), **kwargs)
        return torch.stack(out, dim=self.tdim)

    def __repr__(self):
        return f'TimeDistributed({self.module})'


class MobilenetLSTM(nn.Module):
    def __init__(self, num_classes, hidden_dims=128, num_lstm_layers=2):
        super(MobilenetLSTM, self).__init__()
        self.num_classes = num_classes
        self.hidden_dims = hidden_dims
        self.latent_dim = hidden_dims
        self.model = torchvision.models.mobilenet_v3_small(pretrained=True)
        self.model.fc = Identity()
        self.latent_space = nn.Sequential(nn.Linear(1000, self.latent_dim),
                                          nn.ReLU())
        self.num_layers = num_lstm_layers
        self.lstm = nn.LSTM(input_size=self.latent_dim, hidden_size=self.hidden_dims, num_layers=self.num_layers,
                            batch_first=True)

        self.hidden_state = None
        self.reset_state()

        self.classifier = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(self.hidden_dims, self.hidden_dims // 2),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(self.hidden_dims // 2, num_classes)
        )

    def replace_classifier(self, num_classes):
        self.num_classes = num_classes
        self.classifier = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(self.hidden_dims, self.hidden_dims // 2),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(self.hidden_dims // 2, num_classes)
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
            
        batch_size, channel_x, timesteps, h_x, w_x = x.shape
        conv_input = x.view(batch_size * timesteps, channel_x, h_x, w_x)
        conv_output = self.latent_space(self.model(conv_input))
        lstm_input = conv_output.view(batch_size, timesteps, -1)
        
        out, hidden = self.lstm(lstm_input, None)

        x = out[:, -1, :].contiguous().view(-1, self.hidden_dims)
        x = self.classifier(x)
        return x

    def reset_state(self):
        self.hidden_state = None


    def stateful_prediction(self, x):
        # If nº of channels is equal to 1, reshape to have 3
        if x.size(1) == 1:
            x = torch.cat((x, x, x), dim=1)
            
        batch_size, channel_x, timesteps,  h_x, w_x = x.shape
        conv_input = x.view(batch_size * timesteps, channel_x, h_x, w_x)
        conv_output = self.model(conv_input)
        lstm_input = conv_output.view(batch_size, timesteps, -1)

        out, self.hidden_state = self.lstm(lstm_input, self.hidden_state)

        x = out[:, -1, :].contiguous().view(-1, self.hidden_dims)
        x = self.classifier(x)
        return x


if __name__ == '__main__':
    from ptflops import get_model_complexity_info
    import torch.nn.functional as F
    B, C, T, H, W = 5, 1, 60, 112, 112
    input_tensor = torch.randn(B, C, T, H, W)
    model = MobilenetLSTM(num_classes=6, hidden_dims=64)

    print(model)
    output = model(input_tensor)
    print(output.size())

    dark_image = torch.zeros(B, C, H, W, dtype=torch.float)

    model.eval()
    with torch.no_grad():
        for i in range(60):
            output = F.softmax(model.stateful_prediction(dark_image), dim=1)

    pytorch_total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    macs, params = get_model_complexity_info(model, (C, T, H, W), as_strings=True,
                                             print_per_layer_stat=True, verbose=True)
    print('{:<30}  {:<8}'.format('Computational complexity: ', macs))
    print('{:<30}  {:<8}'.format('Number of parameters: ', params))
    print("Total number of trainable parameters: ", pytorch_total_params)
    # print("Total number of FLOPs: ", flops)