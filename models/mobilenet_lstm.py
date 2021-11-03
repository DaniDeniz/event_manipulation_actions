import torch
import torch.nn as nn
import torchvision.models


class Identity(nn.Module):
    def __init__(self):
        super(Identity, self).__init__()

    def forward(self, x):
        return x


class MobilenetLSTM(nn.Module):
    def __init__(self, num_classes, hidden_dims=128, num_lstm_layers=1):
        super(MobilenetLSTM, self).__init__()
        self.num_classes = num_classes
        self.hidden_dims = hidden_dims
        self.latent_dim = hidden_dims
        self.model = torchvision.models.mobilenet_v2(pretrained=True)
        self.model.classifier = Identity()
        self.latent_space = nn.Sequential(nn.Linear(1280, self.latent_dim),
                                          nn.ReLU())
        self.num_layers = num_lstm_layers
        self.lstm = nn.LSTM(input_size=self.latent_dim, hidden_size=self.hidden_dims, num_layers=self.num_layers,
                            batch_first=True)

        self.hidden_state = None
        self.h_x = None
        self.c_x = None
        self.reset_state()

        self.classifier = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(self.hidden_dims, self.hidden_dims // 2),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(self.hidden_dims // 2, num_classes)
        )

        for p in self.model.parameters():
            p.requires_grad = False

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

        # for p in self.model.parameters():
        #     p.requires_grad = False

    @staticmethod
    def normalize_images(x):
        # If nº of channels is equal to 1, reshape to have 3
        if x.size(1) == 1:
            x = torch.cat((x, x, x), dim=1)
        x[:, 0] -= 0.485
        x[:, 0] /= 0.229
        x[:, 1] -= 0.456
        x[:, 1] /= 0.224
        x[:, 2] -= 0.406
        x[:, 2] /= 0.225
        return x

    def process_with_cnn(self, x):
        batch_size, channel_x, timesteps, h_x, w_x = x.shape
        x = x.permute(0, 2, 1, 3, 4)
        conv_input = x.view(batch_size * timesteps, channel_x, h_x, w_x)
        conv_output = self.latent_space(self.model(conv_input))
        lstm_input = conv_output.view(batch_size, timesteps, -1)
        return lstm_input

    def forward(self, x):
        x = self.normalize_images(x)
            
        lstm_input = self.process_with_cnn(x)
        
        out, hidden = self.lstm(lstm_input, None)

        x = out[:, -1, :].contiguous().view(-1, self.hidden_dims)
        x = self.classifier(x)
        return x

    def reset_state(self):
        self.hidden_state = None
        self.h_x = torch.zeros(self.num_layers, 1, self.hidden_dims).cuda()  # hidden state
        self.c_x = torch.zeros(self.num_layers, 1, self.hidden_dims).cuda()  # internal state

    def stateful_prediction(self, x):
        x = self.normalize_images(x)
        if len(x.shape) < 5:
            x = torch.reshape(x, (x.shape[0], x.shape[1], 1, x.shape[2], x.shape[3]))

        lstm_input = self.process_with_cnn(x)

        out, self.hidden_state = self.lstm(lstm_input, self.hidden_state)

        x = out[:, -1, :].contiguous().view(-1, self.hidden_dims)
        x = self.classifier(x)
        return x


if __name__ == '__main__':
    from ptflops import get_model_complexity_info
    import torch.nn.functional as F
    B, C, T, H, W = 1, 1, 60, 112, 112
    input_tensor = torch.randn(B, C, T, H, W)
    model = MobilenetLSTM(num_classes=6, hidden_dims=256)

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