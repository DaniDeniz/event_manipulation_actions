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


def load_segment(segment_path, get_frame_size=False):
    segment = np.load(segment_path, allow_pickle=True).item()
    x_values = segment["x"]
    y_values = segment["y"]
    ts_values = segment["ts"].astype(np.int64)
    p_values = segment["p"]
    max_w = segment["max_width"]
    max_h = segment["max_height"]
    segment = {"x": x_values,
               "y": y_values,
               "t": ts_values,
               "p": p_values}
    segment = order_segment_by_time(segment)
    if get_frame_size:
        return segment, (max_h, max_w)
    return segment


def order_segment_by_time(segment):
    index_order = np.argsort(segment["t"])
    # print(index_order)
    segment["t"] = segment["t"][index_order]
    segment["x"] = segment["x"][index_order]
    segment["y"] = segment["y"][index_order]
    segment["p"] = segment["p"][index_order]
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
            segments_list.append(load_segment(os.path.join(dataset_dir, item,
                                                           action, individual_segment)))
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
            segments_list.append(load_segment(os.path.join(dataset_dir, item,
                                                           action, individual_segment)))
            y_true.append(labels["{}".format(item)])
            segment_id.append(os.path.join(item, action, individual_segment))
    return segments_list, y_true, segment_id


class DAVISHandsDataset(Dataset):

    def __init__(self, data_location: str, split_specification_file: str, transform=None, only_items_labels=False):
        self.dataset_directory = data_location
        self.split_specification_file = split_specification_file
        if only_items_labels:
            self.segments, self.labels, self.segments_id = load_segments_from_files_items(self.dataset_directory,
                                                                                          self.split_specification_file)
        else:
            self.segments, self.labels, self.segments_id = load_segments_from_files(self.dataset_directory,
                                                                                    self.split_specification_file)
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        if torch.is_tensor(index):
            index = index.tolist()
        sample = {"events": self.segments[index],
                  "events_id": self.segments_id[index]}

        if self.transform:
            sample = self.transform(sample)

        return sample, torch.tensor(self.labels[index])

