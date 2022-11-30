import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from torch import optim
from torch.utils.data import DataLoader
from torchvision import transforms as transf
import yaml
# from model import X3DEvents
import torch.backends.cudnn
from callbacks_torch import ModelCheckpoint, ReduceLROnPlateau
import test_torch
import train_utils
# import pytorchvideo.models.x3d
import torchvision
import pytorchvideo.transforms
import torch.onnx
import reformat_and_watch
from models.mobilenet_lstm import MobilenetLSTM
from models.mobilenet_transformer import MobilenetTransformer

from sklearn.manifold import TSNE
import seaborn as sns


from transforms import RandomTimeWindow, EventToFrames, AddPaddingToSquareVideo, \
    VideoToTensor, TensorToVideo, RescaleTensor, MaxFramesPerTimestep, ReduceNoise, \
    FormatEventsForTesting, EventToFramesTest, AddPaddingToSquareVideoTest, ReduceNoiseTest, \
    MaxFramesPerTimestepTest, VideoToTensorTest, ResizeClipsTest, EventToFramesPolarity, \
    EventToDecayingTimeSurface, RandomShortSideScale, EventToTimeSurface, \
    RemoveIsolatedPixels, RemoveIsolatedPixelsTest

def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open('config.yaml', 'r') as f:
        config_file = yaml.full_load(f)

    dataset_dir = config_file.get("dataset")[0]
    train_dir = "{}/train".format(dataset_dir)
    val_dir = "{}/validation".format(dataset_dir)
    test_dir = "{}/test".format(dataset_dir)

    training_params = config_file.get("training_params")
    fps = training_params["fps"]
    time_span = int(1 / fps * 1000)
    n_frames = int(training_params["video_length_s"] * 1000 / time_span)

    only_items = config_file.get("only_items")
    n_classes = 6 if only_items else 30

    model_name = config_file.get("model_name")
    phase = 1
    base_model_dir = "{}_{}_{}/".format(model_name, n_frames, training_params["frames_size"])

    transform_function = transf.Compose([RandomTimeWindow(video_length_s=training_params["video_length_s"]),
                                         EventToDecayingTimeSurface(width=training_params["event_width"],
                                                                    height=training_params["event_height"],
                                                                    time_span_ms=time_span,
                                                                    polarity=training_params["use_polarity"]),

                                         RemoveIsolatedPixels(),
                                         AddPaddingToSquareVideo(target_size=training_params["frames_size"]),

                                         # RandomShortSideScale(min_size=training_params["frames_size"],
                                         #                      max_size=int(training_params["frames_size"] * 1.1)),
                                         MaxFramesPerTimestep(max_timesteps=n_frames),
                                         VideoToTensor(),
                                         RescaleTensor(scale=1/255., offset=0),
                                         pytorchvideo.transforms.ApplyTransformToKey(
                                             key="frames",
                                             transform=transf.Compose([
                                                 # torchvision.transforms.RandomRotation(degrees=10),
                                                 torchvision.transforms.RandomCrop(training_params["frames_size"]),
                                                 torchvision.transforms.RandomHorizontalFlip(p=0.5)
                                             ])),
                                         # RescaleTensor(scale=255, offset=0),
                                         # TensorToVideo(),
                                         ])


    transform_function_test = transf.Compose([
        FormatEventsForTesting(video_length_s=2, window_slide_s=0.5),
        EventToFramesTest(width=training_params["event_width"],
                          height=training_params["event_height"],
                          time_span_ms=time_span,
                          use_polarity=training_params["use_polarity"],
                          use_decaying=training_params["decaying_time_surface"]),
        AddPaddingToSquareVideoTest(target_size=training_params["frames_size"]),
        # ReduceNoiseTest(),
        RemoveIsolatedPixelsTest(),
        MaxFramesPerTimestepTest(max_timesteps=n_frames),
        ResizeClipsTest(size=training_params["frames_size"]),
        VideoToTensorTest(),
        RescaleTensor(scale=1 / 255., offset=0),
        # RescaleTensor(scale=255, offset=0),
        # TensorToVideo(),

    ])

    import load_data
    train = load_data.DAVISHandsDataset(dataset_directory=train_dir, transform=transform_function,
                                        only_items_labels=only_items)
    val = load_data.DAVISHandsDataset(dataset_directory=val_dir, transform=transform_function,
                                      only_items_labels=only_items)
    test = load_data.DAVISHandsDataset(dataset_directory=test_dir, transform=transform_function_test,
                                       only_items_labels=only_items)
    data_loader_train = DataLoader(train, batch_size=8, shuffle=True, num_workers=16, pin_memory=True)
    data_loader_val = DataLoader(val, batch_size=1, shuffle=True, num_workers=8, pin_memory=False)
    data_loader_test = DataLoader(test, batch_size=1, num_workers=8, pin_memory=True, shuffle=True)
    sample, y = val[50]

    # frames = sample["frames"]
    # for f in frames:
    #     plt.imshow(f)
    #     plt.show()
    #
    for i in range(len(train)):
        if i < 428:
            continue
        sample, y = train[i]
        frames = sample["frames"]
        # plt.imshow(frames[30], cmap="gray")
        # plt.show()
        # frames = sample["clips"][0]
        # idx_zeros = np.logical_and(frames[:, :, :, 0] == 0, frames[:, :, :, 2] == 0)
        # frames[idx_zeros, 0] = 255
        # frames[idx_zeros, 1] = 255
        # frames[idx_zeros, 2] = 255
        reformat_and_watch.visualize_frames(frames, time_span=time_span)



    # torch.backends.cudnn.benchmark = True

    # model = RGBI3D(n_classes=n_classes)
    # model = torch.load("weights/no_denoise_6_classes/rgbi3d_037_0.33.pt")
    # aux = torch.load("mobilenettransformer_019_0.56.pt")
    # model = torch.load("mobilenetlstm-d_084_0.24.pt")
    # model = torch.load("mobilenettransformer-i-r-contrastive_041_3.28.pt")
    # model = torch.load("mobilenettransformer-decay-polarity_049_0.14.pt")
    model = torch.load("mobilenettransformer-decay-polarity-i-r_108_0.08.pt")
    # model.classifier = nn.Identity()

    torch.save(model.state_dict(), "state_dict")
    # model = MobilenetLSTM(num_classes=30, hidden_dims=256)
    model = MobilenetTransformer(num_classes=30, d_model=256, num_heads=4, num_layers=1, max_features_queue_size=60,
                                 use_mask=True)
    model.load_state_dict(torch.load("state_dict"))

    model.to(device)

    from pytorch_grad_cam import GradCAM, ScoreCAM, GradCAMPlusPlus, AblationCAM, XGradCAM, EigenCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image

    # print(model)
    # print(model.model.f)
    target_layers = [model.model.features[-1][0]]
    # target_layers = [model.latent_space[0]]
    print(model.model.features[-1][-1])
    cam = GradCAM(model=model, target_layers=target_layers, use_cuda=True)


    # model.eval()
    for batch in data_loader_test:
        sample, y = batch
        x_frames = sample["frames"]
        x_frames = x_frames.permute(0, 2, 1, 3, 4, 5)
        _, batch_size, channels, timesteps, height, width = x_frames.shape
        x_frames = torch.reshape(x_frames, (-1, channels, timesteps, height, width))
        target = int(y.detach().cpu().numpy()[0])

        grayscale_cam = cam(input_tensor=x_frames.to(device), target_category=target)


        output_avg = F.softmax(model(x_frames.to(device))).cpu().numpy()
        # model.reset_state()
        for i in range(x_frames.shape[2]):
            input_data = x_frames[0, :, i]
            input_data = torch.unsqueeze(input_data, dim=0)
            # input_image = input_data.numpy()
            # input_image = np.transpose(np.squeeze(input_image, axis=0), (1, 2, 0))
            # plt.imshow(input_image)
            # plt.show()
            output = F.softmax(model.stateful_prediction(input_data.to(device))).cpu().numpy()

        # for f in sample["frames"]:
        #     x = f



    optimizer = optim.Adam(model.parameters(), lr=float(training_params["learning_rate"]))
    loss = nn.CrossEntropyLoss()
    model_checkpoint = ModelCheckpoint(model, "{}/weights_{}".format(base_model_dir, phase),
                                       model_name, monitor="val_loss")
    reduce_lr = ReduceLROnPlateau(optimizer, factor=0.2, patience=training_params["patience"])
    # train_torch.fit(epochs=training_params["epochs"], model=model,
    #                 data_loader_train=data_loader_train,
    #                 data_loader_val=data_loader_val,
    #                 optimizer=optimizer,
    #                 loss=loss,
    #                 device=device,
    #                 list_of_callbacks=[model_checkpoint, reduce_lr])
    model.eval()
    train_utils.close_phase_x(base_model_dir, phase_id=phase)
    model = train_utils.get_trained_model(base_model_dir, "weights_{}".format(phase))

    test_torch.evaluation_metrics_model(model, dataloader=data_loader_test, loss=loss, device=device,
                                        base_dir=base_model_dir, last_phase=1, n_frames=n_frames,
                                        labels=load_data.get_labels_items(), model_name=model_name)


if __name__ == '__main__':
    train()