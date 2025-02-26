import torch
import load_data
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
# matplotlib.use('Qt5Agg')
import torch.nn as nn
import torch.nn.functional as F
from collections import defaultdict
import yaml
import random
from torch.utils.data import DataLoader
from torchvision import transforms as transf
from transforms import RandomFrameWindowTest, CropToSquareVideo, ResizeToSquare, VideoToTensor, RescaleTensor

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed) 
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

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
        RandomFrameWindowTest(video_length_s=training_params["video_length_s"]+1, fps=training_params["fps"]),
        CropToSquareVideo(),
        ResizeToSquare(target_size=training_params["frames_size"]),   
        VideoToTensor(),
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
            x_frames = torch.unsqueeze(x_frames, dim=0)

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
                input_data_ = torch.clone(input_data)

                output = F.softmax(model.stateful_prediction(input_data.to(device)), dim=-1).cpu().numpy()
                attention_maps = model.get_attention_weights()

                sub_tensor = attention_maps[0][0, head-1]

                input_data_ = torch.squeeze(input_data_, dim=0).cpu().numpy()
                input_data_ = np.transpose(input_data_, (1, 2, 0))
 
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

                    display_image(frames_list, columns_index)

def display_image(frames_list, columns_index):
    print("Images: ", columns_index)

    filtered_frames = [(i, frames_list[i]) for i in columns_index if 0 <= i < len(frames_list)]
    
    if not filtered_frames:
        print("No frames to show.")
        return
    
    num_frames = len(filtered_frames)

    rows, cols = 1, num_frames

    figsize = (cols * 3, rows * 3)
    fig, axes = plt.subplots(rows, cols, figsize=figsize)

    if num_frames == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    for ax, (indice, frame) in zip(axes, filtered_frames):
        ax.imshow(frame)
        ax.axis('off')
        ax.set_title(f"Frame {indice} ({int(indice*33.33)} ms)", fontsize=12)

    for ax in axes[num_frames:]:
        ax.axis('off')

    plt.show()
    # plt.savefig("output_image.png", dpi=300, bbox_inches='tight')

def plot_attention_maps(attn_maps, idx=1, detection=""):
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
