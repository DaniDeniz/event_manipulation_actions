import torch
import load_data
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import torch.nn as nn
import torch.nn.functional as F
import yaml
import random
import cv2
from torch.utils.data import DataLoader
from torchvision import transforms as transf
from transforms import RescaleTensor, \
    FormatEventsForTesting, EventToFramesTest, AddPaddingToSquareVideoTest, \
    MaxFramesPerTimestepTest, VideoToTensorTest, ResizeClipsTest, \
    RemoveIsolatedPixelsTest, FormatEventsForLiveStreaming


def generate_tsne_visualization(model, device):
    with open('config.yaml', 'r') as f:
        config_file = yaml.full_load(f)

    dataset_dir = config_file.get("dataset")[0]
    test_dir = "{}/test".format(dataset_dir)

    training_params = config_file.get("training_params")
    fps = training_params["fps"]
    time_span = int(1 / fps * 1000)
    n_frames = int(training_params["video_length_s"] * 1000 / time_span)

    only_items = config_file.get("only_items")
    n_classes = 6 if only_items else 30
    transform_function_test = transf.Compose([
        FormatEventsForTesting(video_length_s=2, window_slide_s=0.5),
        EventToFramesTest(width=training_params["event_width"],
                          height=training_params["event_height"],
                          time_span_ms=time_span,
                          use_polarity=training_params["use_polarity"],
                          use_decaying=training_params["decaying_time_surface"]),
        AddPaddingToSquareVideoTest(target_size=training_params["frames_size"]),
        RemoveIsolatedPixelsTest(),
        MaxFramesPerTimestepTest(max_timesteps=n_frames),
        ResizeClipsTest(size=training_params["frames_size"]),
        VideoToTensorTest(),
        RescaleTensor(scale=1 / 255., offset=0),

    ])

    import load_data
    test_dataset = load_data.DAVISHandsDataset(dataset_directory=test_dir, transform=transform_function_test,
                                               only_items_labels=only_items)

    model.classifier = nn.Identity()
    model.to(device)
    model.eval()
    features_ = []
    labels_ = []
    with torch.no_grad():
        for i in range(len(test_dataset)):
            sample, y = test_dataset[i]
            frames = sample["frames"][:, 1]
            features_.append(model(frames.unsqueeze(1).to(device))[0].cpu().detach().numpy())
            labels_.append(int(y.cpu().detach().numpy()))

    set_of_data = pd.DataFrame.from_dict({"y": labels_})

    features_ = np.array(features_)

    tsne = TSNE(n_components=2, verbose=1, perplexity=40, n_iter=10000)
    tsne_results = tsne.fit_transform(features_)

    set_of_data['tsne-2d-one'] = tsne_results[:, 0]
    set_of_data['tsne-2d-two'] = tsne_results[:, 1]
    figure = plt.figure(figsize=(14, 10))

    sns.scatterplot(
        x="tsne-2d-one", y="tsne-2d-two",
        hue="y",
        palette=sns.color_palette("hls", n_classes),
        data=set_of_data,
        legend="full",
        alpha=0.3
    )
    for i in range(set_of_data.shape[0]):
        plt.text(x=set_of_data["tsne-2d-one"][i] + 0.1, y=set_of_data["tsne-2d-two"][i] + 0.1,
                 s=set_of_data["y"][i],)
    #              fontdict=dict(size=10),)
    #              # bbox = dict(facecolor="yellow", alpha = 0.5))

    plt.show()
    figure.savefig("tsne_transformer.png")


def real_time_live_prediction(model, device):
    with open('config.yaml', 'r') as f:
        config_file = yaml.full_load(f)

    dataset_dir = config_file.get("dataset")[0]
    test_dir = "{}/test".format(dataset_dir)

    training_params = config_file.get("training_params")
    fps = training_params["fps"]
    time_span = int(1 / fps * 1000)
    only_items = config_file.get("only_items")
    n_frames = int(training_params["video_length_s"] * 1000 / time_span)

    labels = load_data.get_labels_items() if only_items else load_data.get_labels()
    labels = {v: k for k, v in labels.items()}

    transform_function_test = transf.Compose([
        FormatEventsForTesting(video_length_s=training_params["video_length_s"], window_slide_s=2),
        EventToFramesTest(width=training_params["event_width"],
                          height=training_params["event_height"],
                          time_span_ms=time_span,
                          use_polarity=training_params["use_polarity"],
                          use_decaying=training_params["decaying_time_surface"]),
        RemoveIsolatedPixelsTest(),
        AddPaddingToSquareVideoTest(target_size=training_params["frames_size"]),
        ResizeClipsTest(size=training_params["frames_size"]),
        MaxFramesPerTimestepTest(max_timesteps=n_frames),
        VideoToTensorTest(),
        RescaleTensor(scale=1 / 255., offset=0),

    ])

    test_dataset = load_data.DAVISHandsDataset(dataset_directory=test_dir, transform=transform_function_test,
                                               only_items_labels=only_items)

    indexes = list(np.arange(0, len(test_dataset)-1))
    random.shuffle(indexes)

    model.to(device)
    model.eval()

    with torch.no_grad():
        for idx in indexes:
            sample, y = test_dataset[idx]
            x_frames = sample["frames"]
            x_frames = x_frames.permute(1, 0, 2, 3, 4)
            batch_size, channels, timesteps, height, width = x_frames.shape
            x_frames = torch.reshape(x_frames, (-1, channels, timesteps, height, width))

            output_avg_ = F.softmax(model(x_frames.to(device))).cpu().numpy()
            output_avg = np.mean(output_avg_, axis=0)
            detected_action_idx_avg = np.argmax(output_avg, axis=-1)
            detected_action_avg = labels[detected_action_idx_avg]
            confidence_avg = output_avg[detected_action_idx_avg]

            x_frames = x_frames.permute(0, 2, 1, 3, 4)
            x_frames = torch.reshape(x_frames, (1, batch_size*timesteps, channels, height, width))
            x_frames = x_frames.permute(0, 2, 1, 3, 4)

            for i in range(x_frames.shape[2]):
                input_data = x_frames[0, :, i]
                input_data = torch.unsqueeze(input_data, dim=0)
                output = F.softmax(model.stateful_prediction(input_data.to(device))).cpu().numpy()

                frame_opencv = input_data.cpu().numpy()
                frame_opencv = np.transpose(np.squeeze(frame_opencv, axis=0), (1, 2, 0))
                frame_opencv *= 255
                frame_opencv = frame_opencv.astype(np.uint8)
                frame_opencv = cv2.cvtColor(frame_opencv, cv2.COLOR_RGB2BGR)
                frame_opencv = cv2.resize(frame_opencv, None, fx=4, fy=4)
                detected_action_idx = np.argmax(output, axis=-1)[0]
                detected_action = labels[detected_action_idx]
                confidence = output[0][detected_action_idx]
                font = cv2.FONT_HERSHEY_SIMPLEX

                true_label = int(y.cpu().numpy())
                frame_opencv = cv2.putText(frame_opencv, "{}: {:.2f}% ".format(detected_action, confidence*100),
                                           org=(30, 30),
                                           fontFace=font,
                                           fontScale=0.8,
                                           color=(255, 255, 255))
                frame_opencv = cv2.putText(frame_opencv, "True label: {} ".format(labels[true_label]),
                                           org=(30, 60),
                                           fontFace=font,
                                           fontScale=0.8,
                                           color=(255, 255, 255))

                cv2.imshow("frame", frame_opencv)
                if cv2.waitKey(time_span) & 0xFF == ord('q'):
                    break


if __name__ == '__main__':

    model = torch.load("mobilenettransformer-decay-polarity-i-r_108_0.08.pt")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # generate_tsne_visualization(model, device)
    real_time_live_prediction(model, device)