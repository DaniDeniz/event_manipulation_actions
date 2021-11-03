import numpy as np
import scipy.io as sio
import torch
from torch.utils.data import Dataset
from torch.utils.data.dataset import T_co
import torch.nn.functional as F
import yaml
import os


def get_labels():
    with open('config.yaml', 'r') as f:
        config_file = yaml.full_load(f)
    final_classes_labels = {}
    classes_ = config_file.get("classes")

    for i, c in enumerate(classes_.keys()):
        for k, v in classes_[c].items():
            final_classes_labels["{}_{}".format(c, v)] = k + i * len(classes_[c].values())

    return final_classes_labels


def get_labels_items():
    with open('config.yaml', 'r') as f:
        config_file = yaml.full_load(f)
    final_classes_labels = {}
    classes_ = config_file.get("classes")

    for i, c in enumerate(classes_.keys()):
        final_classes_labels["{}".format(c)] = i

    return final_classes_labels


def load_segment(segment_path):
    segment = sio.loadmat(segment_path)["segmented_td"][0][0]
    x_values = np.reshape(segment["x"], (-1,)) - 1
    y_values = np.reshape(segment["y"], (-1,)) - 1
    ts_values = (np.reshape(segment["ts"], (-1,))).astype(np.int64)
    p_values = np.reshape(segment["p"], (-1,))
    segment = {"x": x_values,
               "y": y_values,
               "t": ts_values,
               "p": p_values}
    return order_segment_by_time(segment)


def order_segment_by_time(segment):
    index_order = np.argsort(segment["t"])
    # print(index_order)
    segment["t"] = segment["t"][index_order]
    segment["x"] = segment["x"][index_order]
    segment["y"] = segment["y"][index_order]
    segment["p"] = segment["p"][index_order]
    return segment


def load_segments_from_files(dataset_dir):
    labels = get_labels()
    segments_list = []
    y_true = []
    segment_id = []
    for item in os.listdir(dataset_dir):
        for actions in os.listdir(os.path.join(dataset_dir, item)):
            for individual_segment in os.listdir(os.path.join(dataset_dir, item, actions)):
                segments_list.append(load_segment(os.path.join(dataset_dir, item,
                                                               actions, individual_segment)))
                y_true.append(labels["{}_{}".format(item, actions)])
                segment_id.append(os.path.join(item, actions, individual_segment))
    return segments_list, y_true, segment_id


def load_segments_from_files_items(dataset_dir):
    labels = get_labels_items()
    segments_list = []
    y_true = []
    segment_id = []
    for item in os.listdir(dataset_dir):
        for actions in os.listdir(os.path.join(dataset_dir, item)):
            for individual_segment in os.listdir(os.path.join(dataset_dir, item, actions)):
                segments_list.append(load_segment(os.path.join(dataset_dir, item,
                                                               actions, individual_segment)))
                y_true.append(labels["{}".format(item)])
                segment_id.append(os.path.join(item, actions, individual_segment))
    return segments_list, y_true, segment_id


class DAVISHandsDataset(Dataset):

    def __init__(self, dataset_directory, transform=None, only_items_labels=False):
        self.dataset_directory = dataset_directory
        if only_items_labels:
            self.segments, self.labels, self.segments_id = load_segments_from_files_items(self.dataset_directory)
        else:
            self.segments, self.labels, self.segments_id = load_segments_from_files(self.dataset_directory)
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

