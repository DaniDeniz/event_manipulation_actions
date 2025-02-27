import numpy as np
import torch
from torch.utils.data import Dataset
import yaml
import os

CONFIG_PATH = "config.yaml"

def get_labels():
    with open(CONFIG_PATH, 'r') as f:
        config_file = yaml.full_load(f)
    final_classes_labels = {}
    classes_ = config_file.get("classes")

    for i, c in enumerate(classes_):
        c_name = list(c.keys())[0]
        objects_dict = list(c.values())[0]
        for k, v in objects_dict.items():
            final_classes_labels["{}_{}".format(c_name, v)] = k + i * len(objects_dict.values())

    return final_classes_labels

def get_labels_items():
    with open(CONFIG_PATH, 'r') as f:
        config_file = yaml.full_load(f)
    final_classes_labels = {}
    classes_ = config_file.get("classes")

    for i, c in enumerate(classes_):
        c_name = list(c.keys())[0]
        final_classes_labels["{}".format(c_name)] = i

    return final_classes_labels

def load_video_sequence(file_path, get_frame_size=False):
    segment = np.load(file_path, allow_pickle=True).item()
    frames = segment["frames"]
    max_w = segment["frames"].shape[2]
    max_h = segment["frames"].shape[1]
    segment = {"frames": frames}
    if get_frame_size:
        return segment, (max_h, max_w)
    return segment

def load_segments_from_files(dataset_dir, specification_file: str):
    labels = get_labels()
    segments_list = []
    y_true = []
    segment_id = []
    with open(specification_file, "r") as f:
        for line in f:
            line = line.strip()
            item, action, individual_segment = line.split("/")
            segment_path = os.path.join(dataset_dir, item, action, individual_segment)
            segment = load_video_sequence(segment_path)
            frames = segment["frames"]
            segments_list.append(frames)
            y_true.append(labels["{}_{}".format(item, action)])
            segment_id.append(os.path.join(item, action, individual_segment))

    return segments_list, y_true, segment_id

def load_segments_from_files_items(dataset_dir, specification_file: str):

    labels = get_labels_items()
    segments_list = []
    y_true = []
    segment_id = []
    with open(specification_file, "r") as f:
        for line in f:
            line = line.strip()
            item, action, individual_segment = line.split("/")
            segment_path = os.path.join(dataset_dir, item, action, individual_segment)
            segment = load_video_sequence(segment_path)
            frames = segment["frames"]
            segments_list.append(frames)
            y_true.append(labels["{}".format(item)])
            segment_id.append(os.path.join(item, action, individual_segment))

    return segments_list, y_true, segment_id


class DAVISHandsDataset(Dataset):

    def __init__(self, data_location: str, split_specification_file: str, transform=None, only_items_labels=False):
        self.dataset_directory = data_location
        self.split_specification_file = split_specification_file
        if only_items_labels:
            self.segments, self.labels, self.segments_id = load_segments_from_files_items(self.dataset_directory, self.split_specification_file)
        else:
            self.segments, self.labels, self.segments_id = load_segments_from_files(self.dataset_directory,self.split_specification_file)
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        if torch.is_tensor(index):
            index = index.tolist()

        frames = self.segments[index]
        sample = {"frames": frames, "frames_id": self.segments_id[index]}
        if self.transform:
            sample = self.transform(sample)

        return sample, torch.tensor(self.labels[index])


