import matplotlib.pyplot as plt
import numpy as np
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
from models.mobilenet_lstm import MobilenetLSTM


from transforms import RandomTimeWindow, EventToFrames, AddPaddingToSquareVideo, \
    VideoToTensor, TensorToVideo, RescaleTensor, MaxFramesPerTimestep, ReduceNoise, \
    FormatEventsForTesting, EventToFramesTest, AddPaddingToSquareVideoTest, ReduceNoiseTest, \
    MaxFramesPerTimestepTest, VideoToTensorTest, ResizeClipsTest


def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open('config.yaml', 'r') as f:
        config_file = yaml.full_load(f)

    data_location = config_file.get("data_location")
    dataset_dir = config_file.get("dataset")[0]
    train_file = "{}/train.txt".format(dataset_dir)
    val_file = "{}/validation.txt".format(dataset_dir)
    test_file = "{}/test.txt".format(dataset_dir)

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
                                         EventToFrames(width=70, height=110, time_span_ms=time_span),
                                         AddPaddingToSquareVideo(target_size=112),
                                         # ReduceNoise(),
                                         MaxFramesPerTimestep(max_timesteps=n_frames),
                                         VideoToTensor(),
                                         RescaleTensor(scale=1/255., offset=0),
                                         pytorchvideo.transforms.ApplyTransformToKey(
                                             key="frames",
                                             transform=transf.Compose([
                                                 pytorchvideo.transforms.RandomShortSideScale(
                                                     min_size=training_params["frames_size"],
                                                     max_size=training_params["frames_size"]+20),

                                                 torchvision.transforms.RandomCrop(training_params["frames_size"]),
                                                 torchvision.transforms.RandomHorizontalFlip(p=0.5)
                                             ])),
                                         # RescaleTensor(scale=255, offset=0),
                                         # TensorToVideo(),
                                         ])


    transform_function_test = transf.Compose([
        FormatEventsForTesting(video_length_s=2, window_slide_s=0.5),
        EventToFramesTest(width=70, height=110, time_span_ms=time_span),
        AddPaddingToSquareVideoTest(target_size=112),
        # ReduceNoiseTest(),
        MaxFramesPerTimestepTest(max_timesteps=n_frames),
        ResizeClipsTest(size=training_params["frames_size"]),
        VideoToTensorTest(),
        RescaleTensor(scale=1 / 255., offset=0),

    ])

    import load_data
    train = load_data.DAVISHandsDataset(data_location=data_location,
                                        split_specification_file=train_file, transform=transform_function,
                                        only_items_labels=only_items)
    val = load_data.DAVISHandsDataset(data_location=data_location, split_specification_file=val_file,
                                      transform=transform_function,
                                      only_items_labels=only_items)
    test = load_data.DAVISHandsDataset(data_location=data_location, split_specification_file=test_file,
                                       transform=transform_function_test,
                                       only_items_labels=only_items)
    data_loader_train = DataLoader(train, batch_size=8, shuffle=True, num_workers=16, pin_memory=True)
    data_loader_val = DataLoader(val, batch_size=1, shuffle=True, num_workers=8, pin_memory=True)
    data_loader_test = DataLoader(test, batch_size=1, num_workers=8, pin_memory=True)

    # for i in range(len(val)):
    #     sample, y = val[i]
    #     visualize_frames(sample["frames"], time_span=time_span)

    torch.backends.cudnn.benchmark = True

    # model = RGBI3D(n_classes=n_classes)
    # model = torch.load("weights/no_denoise_6_classes/rgbi3d_037_0.33.pt")
    aux = torch.load("mobilenetlstm_056_0.35.pt")
    model_2 = torch.load("mobilenetv2_055_0.25.pt")
    torch.save(aux.state_dict(), "state_dict")
    model = MobilenetLSTM(num_classes=6, hidden_dims=128)
    model.load_state_dict(torch.load("state_dict"))

    model.to(device)

    model.eval()
    with torch.no_grad():
        for batch in data_loader_val:
            sample, y = batch
            output_avg = F.softmax(model(sample["frames"].to(device)))
            model.reset_state()
            for i in range(sample["frames"].shape[2]):
                input_data = sample["frames"][:,:,i]
                input_image = input_data.numpy()
                input_image = np.transpose(np.squeeze(input_image, axis=0), (1, 2, 0))
                plt.imshow(input_image)
                plt.show()
                output = F.softmax(model.stateful_prediction(input_data.to(device)))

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