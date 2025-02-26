import torch
from matplotlib.pyplot import xlabel
import train_utils

import os
import load_data
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib
import matplotlib.pyplot as plt
# matplotlib.use('Qt5Agg')
from sklearn.manifold import TSNE
import torch.nn as nn
import torch.nn.functional as F
from collections import defaultdict
import yaml
import math
import random
import cv2
from torch.utils.data import DataLoader
from torchvision import transforms as transf
from transforms import RescaleTensor, \
    FormatEventsForTesting, EventToFramesTest, AddPaddingToSquareVideoTest, \
    MaxFramesPerTimestepTest, VideoToTensorTest, ResizeClipsTest, \
    RemoveIsolatedPixelsTest, FormatEventsForLiveStreaming

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed) 
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def generate_tsne_visualization(model, device):
    with open('config.yaml', 'r') as f:
        config_file = yaml.full_load(f)

    dataset_dir = config_file.get("data_location")
    test_dir = "{}/test.txt".format(config_file.get("dataset")[0])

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

    test_dataset = load_data.DAVISHandsDataset(
        data_location=dataset_dir,
        split_specification_file=test_dir,
        transform=transform_function_test,
        only_items_labels=only_items
    )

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

    indexes = list(np.arange(0, len(test_dataset)))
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
            # model.reset_state()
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

                cv2.imshow("Mobilenet Transformer: Live streaming prediction", frame_opencv)
                if cv2.waitKey(time_span) & 0xFF == ord('q'):
                    break

def attention_prediction(model, device, head, threshold = 0.9):
    with open('config.yaml', 'r') as f:
        config_file = yaml.full_load(f)

    dataset_dir = config_file.get("data_location")
    test_dir = "{}/test.txt".format(config_file.get("dataset")[0])

    training_params = config_file.get("training_params")
    fps = training_params["fps"]
    time_span = int(1 / fps * 1000)
    only_items = config_file.get("only_items")
    n_frames = int(training_params["video_length_s"] * 1000 / time_span)

    labels_names = load_data.get_labels_items() if only_items else load_data.get_labels()
    labels = {v: k for k, v in labels_names.items()}

    transform_function_test = transf.Compose([
        FormatEventsForLiveStreaming(),
        EventToFramesTest(width=training_params["event_width"],
                          height=training_params["event_height"],
                          time_span_ms=time_span,
                          use_polarity=training_params["use_polarity"],
                          use_decaying=training_params["decaying_time_surface"]),
        RemoveIsolatedPixelsTest(),
        AddPaddingToSquareVideoTest(target_size=training_params["frames_size"]),
        ResizeClipsTest(size=training_params["frames_size"]),
        VideoToTensorTest(),
        RescaleTensor(scale=1 / 255., offset=0),

    ])

    test_dataset = load_data.DAVISHandsDataset(
        data_location=dataset_dir,
        split_specification_file=test_dir,
        transform=transform_function_test,
        only_items_labels=only_items
    )
    set_seed(42)

    indexes = list(np.arange(0, len(test_dataset)))
    random.shuffle(indexes)

    model.to(device)
    model.eval()

    with torch.no_grad():
        for idx in indexes:
            sample, y = test_dataset[idx]
            x_frames = sample["frames"]
            x_frames = x_frames.permute(1, 0, 2, 3, 4)

            model.reset_state()
            frames_list = []
            y = int(y.detach().cpu().numpy())

            labels_true_object = [l for l in labels_names if labels[y].split("_")[0] in l]
            indexes_true_object = [labels_names[l] for l in labels_true_object]
            true_label_confidence = defaultdict(list)
            x_time_values = []
            for j in range(x_frames.shape[2]):
                plt.close("all")
                input_data = x_frames[0, :, j]
                input_data = torch.unsqueeze(input_data, dim=0)
                output = F.softmax(model.stateful_prediction(input_data.to(device)), dim=-1).cpu().numpy()
                attention_maps = model.get_attention_weights()

                input_data_ = torch.clone(input_data).cpu().numpy()
                input_data_ = np.transpose(np.squeeze(input_data_, axis=0), (1, 2, 0))
                input_data_ *= 255
                input_data_ = input_data_.astype(np.uint8)

                sub_tensor = attention_maps[0][0, head-1]

                # time_surface_to_events(input_data_, id=j)
                frames_list.append(input_data_)
                detection = np.argmax(output[0], axis=-1)
                for k in range(len(indexes_true_object)):
                    true_label_confidence[labels_true_object[k]].append(output[0][indexes_true_object[k]])
                x_time_values.append(time_span * j)

                if len(frames_list) == 60: 
                    plot_attention_maps(attention_maps, idx=0, detection="{} {:.2f}%".format(labels[detection]))

                    fig, ax = plt.subplots(figsize=(6, 3))

                    for class_ in true_label_confidence.keys():
                        ax.plot(x_time_values, true_label_confidence[class_], linewidth=1.0, label=class_.replace("_", " "))

                    ax.set(ylim=(0, 1), xlabel="Time (ms)", ylabel="Confidence")

                    title = "True label: {}".format(labels[y].replace("_", " "))
                    fig.suptitle(title, fontsize=13, y=0.94)
                    ax.set_xlabel("Time (ms)", fontsize=12)
                    ax.set_ylabel("Confidence", fontsize=12)
                    ax.tick_params(axis='both', which='major', labelsize=10)
                    # ax.axvline(x=550, color='black', linewidth=1, dashes=(10, 5))

                    plt.legend()
                    plt.show()
                    # plt.savefig('confidence.png', dpi=300)

                    columns_index = [
                        j for j in range(sub_tensor.shape[1]) 
                        if torch.any(sub_tensor[:, j] > threshold).item()
                    ]

                    display_ts(frames_list, columns_index)

def display_ts(ts_list, indices_columnas):
    print("TS: ", indices_columnas)

    filtered_frames = [(i, ts_list[i]) for i in indices_columnas if 0 <= i < len(ts_list)]
    
    if not filtered_frames:
        print("No time surfaces to show.")
        return
    
    for (id, frame) in filtered_frames:
        time_surface_to_events(frame, id=id)


def time_surface_to_events(time_s, tau=33, id=0):
    import numpy as np
    import plotly.express as px
    from plotly.offline import plot
    polarity = []
    positions_x = []
    positions_y = []
    timestamps = []
    polarity_values = [0, 1, 2]

    for i in range(time_s.shape[0]):
        for j in range(time_s.shape[1]):
            if time_s[i, j, 0] > 25:
                positions_x.append(j)
                positions_y.append(i)
                timestamps.append((time_s[i, j, 0] / 255.) * tau + (tau * id))
    
    if len(positions_x) == 0 or len(positions_y) == 0:
        print("Warning: No positions were found that meet the threshold. No graph will be generated.")
        return
    
    positions_x = np.max(positions_x) - positions_x
    positions_y = np.max(positions_y) - positions_y

    timestamps = np.array(timestamps)
    positions_y = np.array(positions_y)
    positions_x = np.array(positions_x)

    index_sorted = np.argsort(timestamps)
    timestamps = timestamps[index_sorted]
    positions_x = positions_x[index_sorted]
    positions_y = positions_y[index_sorted]

    color_polarity = polarity.copy()

    aux = timestamps
    if len(aux) > 1:
        aux[0] = aux[1]
    else:
        pass

    text_size=10

    fig = px.scatter_3d(x=positions_x, y=timestamps, z=positions_y,
                        # color=color_polarity[:num_events].astype(str),
                        color=aux,
                        labels=dict(x="Position (X)", z="Position (Y)", y="Time (ms)"),
                        color_continuous_scale="Plasma")
    fig.update_traces(marker=dict(size=3.5,
                                  line=dict(width=0.1,
                                            color='DarkSlateGrey')),
                      selector=dict(mode='markers'))
    fig.update_layout(
        scene=dict(
            xaxis=dict(
                backgroundcolor="white",
                gridcolor="#d9d9d9",
                showbackground=True,
                zerolinecolor="black",
                tickfont=dict(size=text_size),
                title=dict(font=dict(size=text_size))
            ),
            yaxis=dict(
                backgroundcolor="white",
                gridcolor="#d9d9d9",
                showbackground=True,
                zerolinecolor="black",
                tickfont=dict(size=text_size),
                range=[tau*id, tau*(id+1)],
                title=dict(font=dict(size=text_size))
            ),
            zaxis=dict(
                backgroundcolor="white",
                gridcolor="#d9d9d9",
                showbackground=True,
                zerolinecolor="black",
                tickfont=dict(size=text_size),
                title=dict(font=dict(size=text_size))
            ),
        ),
        scene_camera=dict(
            up=dict(x=0, y=0, z=1),
            eye=dict(x=0, y=2.5, z=0.4)
        ),
        showlegend=False
    )

    # plot(fig, filename=f'scatter_plot_{id}.html', auto_open=False)
    fig.show()

def plot_attention_maps_events(attn_maps, idx=1, detection=""):
    input_data = np.arange(attn_maps[0][idx].shape[-1])
    attn_maps = [m[idx].detach().cpu().numpy() for m in attn_maps]

    num_heads = attn_maps[0].shape[0]
    num_layers = len(attn_maps)
    seq_len = input_data.shape[0]
    step = 10

    fig_size = 4 if num_heads == 1 else 10
    fig, ax = plt.subplots(num_layers, num_heads, figsize=(num_heads * fig_size, num_layers * fig_size))

    if num_layers == 1:
        ax = [ax]
    if num_heads == 1:
        ax = [[a] for a in ax]

    for row in range(num_layers):
        for column in range(num_heads):
            attn_map = attn_maps[row][column].T
            ax[row][column].imshow(attn_map, origin='upper', vmin=0)

            ticks = np.arange(0, seq_len, step)
            ticks = np.append(ticks, seq_len - 1)
            ax[row][column].set_xticks(ticks)
            ax[row][column].set_yticks(ticks)

            ax[row][column].set_xticklabels(ticks, fontsize=15)
            ax[row][column].set_yticklabels(ticks, fontsize=15)

            ax[row][column].set_title(f"Layer {row + 1}, Head {column + 1}", fontsize=20)
            ax[row][column].tick_params(axis='x', labelrotation=90)
            ax[row][column].set_xlabel("Time Surface ID", fontsize=15)
            ax[row][column].set_ylabel("Attends to", fontsize=15)

    fig.subplots_adjust(hspace=0.3)
    fig.suptitle(detection)

    # plt.savefig("attention.png", dpi=300, bbox_inches='tight')
    plt.show()


def test_live_prediction_at_t(base_dir, model_name, device, t_list: list):
    with open('config.yaml', 'r') as f:
        config_file = yaml.full_load(f)

    results = defaultdict(list)

    dataset_dir = config_file.get("dataset")
    for dataset in dataset_dir:
        set_seed(1234)
        test_dir = "{}/test.txt".format(dataset)
        subject = os.path.basename(dataset).split("_")[0]
        print(subject)
        model_path = os.path.join(base_dir, "{}_{}".format(subject, model_name))
        weights_path = "weights_3"
        model = train_utils.get_trained_model(model_path, weights_path)

        training_params = config_file.get("training_params")
        fps = training_params["fps"]
        time_span = int(1 / fps * 1000)
        only_items = config_file.get("only_items")
        n_frames = int(training_params["video_length_s"] * 1000 / time_span)

        labels = load_data.get_labels_items() if only_items else load_data.get_labels()
        labels = {v: k for k, v in labels.items()}

        transform_function_test = transf.Compose([
            FormatEventsForLiveStreaming(),
            EventToFramesTest(width=training_params["event_width"],
                              height=training_params["event_height"],
                              time_span_ms=time_span,
                              use_polarity=training_params["use_polarity"],
                              use_decaying=training_params["decaying_time_surface"]),
            RemoveIsolatedPixelsTest(),
            AddPaddingToSquareVideoTest(target_size=training_params["frames_size"]),
            ResizeClipsTest(size=training_params["frames_size"]),
            VideoToTensorTest(),
            RescaleTensor(scale=1 / 255., offset=0),

        ])
        index_equivalence_to_time = [math.floor(t / time_span) for t in t_list]
        test_dataset = load_data.DAVISHandsDataset(
            data_location=config_file.get("data_location"),
            split_specification_file=test_dir,
            transform=transform_function_test,
            only_items_labels=only_items
        )

        indexes = list(np.arange(0, len(test_dataset)))
        random.shuffle(indexes)

        model.to(device)
        model.eval()

        confidence_list = []
        true_label_list = []
        with torch.no_grad():
            for idx in indexes:
                sample, y = test_dataset[idx]
                x_frames = sample["frames"]
                x_frames = x_frames.permute(1, 0, 2, 3, 4)
                batch_size, channels, timesteps, height, width = x_frames.shape
                x_frames = torch.reshape(x_frames, (-1, channels, timesteps, height, width))

                x_frames = x_frames.permute(0, 2, 1, 3, 4)
                x_frames = torch.reshape(x_frames, (1, batch_size*timesteps, channels, height, width))
                x_frames = x_frames.permute(0, 2, 1, 3, 4)
                model.reset_state()
                confidence_list_sample = []
                true_label = int(y.cpu().numpy())
                for i in range(x_frames.shape[2]):
                    input_data = x_frames[0, :, i]
                    input_data = torch.unsqueeze(input_data, dim=0)
                    output = F.softmax(model.stateful_prediction(input_data.to(device)), dim=-1).cpu().numpy()
                    confidence_list_sample.append(output[0])
                if len(confidence_list_sample) <= index_equivalence_to_time[-1]:
                    extension = [confidence_list_sample[-1]] * \
                                (index_equivalence_to_time[-1] + 1 - len(confidence_list_sample))
                    confidence_list_sample.extend(extension)

                confidence_list.append(np.array(confidence_list_sample)[index_equivalence_to_time])
                true_label_list.append(true_label)
        confidence_list = np.array(confidence_list)
        true_label_list = np.array(true_label_list)

        for i in range(len(index_equivalence_to_time)):
            confidence = confidence_list[:, i]
            arg_max = np.argmax(confidence, axis=-1)
            accuracy = np.sum(arg_max == true_label_list) / arg_max.shape[0]
            results[t_list[i]].append(accuracy)
        results["subject"].append(subject)
    pd_results = pd.DataFrame.from_dict(results)
    pd_results.to_csv(os.path.join(base_dir, "temporal_evaluation_events.csv"))
    print(results)


def test_3d_prediction_at_t(base_dir, model_name, device, t_list: list):
    with open('config.yaml', 'r') as f:
        config_file = yaml.full_load(f)

    results = defaultdict(list)

    dataset_dir = config_file.get("data_location")
    for dataset in dataset_dir:
        test_dir = "{}/test".format(dataset)
        subject = os.path.basename(dataset).split("_")[0]
        model_path = os.path.join(base_dir, "{}_{}".format(subject, model_name), "weights_3")
        model_file_path = os.listdir(model_path)[0]

        model = torch.load(os.path.join(model_path, model_file_path))

        training_params = config_file.get("training_params")
        fps = training_params["fps"]
        time_span = int(1 / fps * 1000)
        only_items = config_file.get("only_items")
        n_frames = int(training_params["video_length_s"] * 1000 / time_span)

        labels = load_data.get_labels_items() if only_items else load_data.get_labels()
        labels = {v: k for k, v in labels.items()}

        window_slide_s = (t_list[-1] - t_list[-2]) / 1000
        transform_function_test = transf.Compose([
            FormatEventsForTesting(video_length_s=training_params["video_length_s"], window_slide_s=window_slide_s),
            EventToFramesTest(width=training_params["event_width"],
                              height=training_params["event_height"],
                              time_span_ms=time_span,
                              use_polarity=training_params["use_polarity"],
                              use_decaying=training_params["decaying_time_surface"]),
            RemoveIsolatedPixelsTest(),
            AddPaddingToSquareVideoTest(target_size=training_params["frames_size"]),
            MaxFramesPerTimestepTest(max_timesteps=n_frames),
            ResizeClipsTest(size=training_params["frames_size"]),
            VideoToTensorTest(),
            RescaleTensor(scale=1 / 255., offset=0),

        ])

        index_equivalence_to_time = [math.floor(t / time_span) for t in t_list]
        test_dataset = load_data.DAVISHandsDataset(dataset_directory=test_dir, transform=transform_function_test,
                                                   only_items_labels=only_items)

        indexes = list(np.arange(0, len(test_dataset)))
        random.shuffle(indexes)

        model.to(device)
        model.eval()

        confidence_list = []
        true_label_list = []
        with torch.no_grad():
            for idx in indexes:
                sample, y = test_dataset[idx]
                x_frames = sample["frames"]
                x_frames = x_frames.permute(1, 0, 2, 3, 4)
                batch_size, channels, timesteps, height, width = x_frames.shape
                x_frames = torch.reshape(x_frames, (-1, channels, timesteps, height, width))
                true_label = int(y.cpu().numpy())

                output = F.softmax(model(x_frames.to(device))).cpu().numpy()

                index_first_prediction = t_list.index(training_params["video_length_s"]*1000)

                output = output[:min(len(t_list)-index_first_prediction, output.shape[0]), :]
                if output.shape[0] < (len(t_list)-index_first_prediction):
                    to_concatenate = np.array([output[-1]] *
                                              ((len(t_list)-index_first_prediction) - output.shape[0]))
                    output = np.concatenate((output, to_concatenate), axis=0)
                confidence_list.append(output)
                true_label_list.append(true_label)

        confidence_list = np.array(confidence_list)
        true_label_list = np.array(true_label_list)

        for i in range(index_first_prediction):
            results[t_list[i]].append(0.)

        for i in range(confidence_list.shape[1]):
            confidence = confidence_list[:, i]
            arg_max = np.argmax(confidence, axis=-1)
            accuracy = np.sum(arg_max == true_label_list) / arg_max.shape[0]
            results[t_list[i+index_first_prediction]].append(accuracy)
        results["subject"].append(subject)
    pd_results = pd.DataFrame.from_dict(results)
    pd_results.to_csv(os.path.join(base_dir,
                                   "temporal_evaluation_rgbi3d.csv"))
    print(results)
