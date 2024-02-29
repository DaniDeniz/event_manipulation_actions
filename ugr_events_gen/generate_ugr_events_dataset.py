import argparse
import os
import numpy as np
import pandas as pd
import json


def __create_dict_for_indexes_coherence(labels_pd, map_to_anonymous):
    dict_for_idx = {}
    subjects_idxs_unique = list(set(map_to_anonymous.values()))
    for subject_id in subjects_idxs_unique:
        objects = labels_pd["object"].unique()
        objects_for_idx = {}
        for obj in objects:
            actions_dict = {}
            labels_for_object = labels_pd[labels_pd["object"] == obj]
            unique_actions_for_object = labels_for_object["action"].unique()
            for action in unique_actions_for_object:
                actions_dict[action] = 0

            objects_for_idx[obj] = actions_dict

        dict_for_idx[subject_id] = objects_for_idx
    return dict_for_idx


def __crop_segment(segment, start_event_idx, end_event_idx):
    segment["x"] = segment["x"][start_event_idx: end_event_idx]
    segment["y"] = segment["y"][start_event_idx: end_event_idx]
    segment["ts"] = segment["ts"][start_event_idx: end_event_idx].astype(np.int64)
    segment["p"] = segment["p"][start_event_idx: end_event_idx]
    return segment


def iterate_over_labels(path_to_labelling, path_to_raw_events, map_to_anonymous, path_to_final_dataset):
    labels_pd = pd.read_csv(path_to_labelling, sep=";")
    dict_for_idx = __create_dict_for_indexes_coherence(labels_pd=labels_pd, map_to_anonymous=map_to_anonymous)
    names_for_segments = []

    for i, row in labels_pd.iterrows():
        subject_id = map_to_anonymous[row["event_id"].split("_")[0]]
        dest_directory = os.path.join(path_to_final_dataset, row["object"], row["action"])
        os.makedirs(dest_directory, exist_ok=True)
        segment_path = os.path.join(path_to_raw_events, f'{row["event_id"]}.npy')
        segment = np.load(segment_path, allow_pickle=True).item()
        cropped_segment = __crop_segment(segment, row["start_event_idx"], row["end_event_idx"])
        idx_for_segment = dict_for_idx[subject_id][row["object"]][row["action"]]
        dict_for_idx[subject_id][row["object"]][row["action"]] += 1
        name_for_segment = f'{subject_id}_{row["object"]}_{"-".join(row["action"].split(" "))}_{idx_for_segment:03}'
        dest_segment_path = os.path.join(dest_directory, f"{name_for_segment}.npy")
        np.save(dest_segment_path, cropped_segment)
        names_for_segments.append(name_for_segment)

    labels2_pd = labels_pd.assign(segment_name=names_for_segments)

    labels2_pd.to_csv(os.path.join(os.path.dirname(path_to_labelling), "segmented_raw_events.csv"), index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        prog='Generate UGR events dataset',
        description='Generate UGR events dataset')

    parser.add_argument("--path_to_labeling", help="Path to csv file with labeling of raw events into actions",
                        required=True)
    parser.add_argument("--path_to_raw_events", help="Path to raw events from each subject in npy format",
                        required=True)
    parser.add_argument("--path_to_anonymize_to_id", help="Path json file mapping subjects to an anonymous id",
                        required=True)
    parser.add_argument("--path_to_final_dataset", help="Path resulting generated dataset", required=True)

    args = parser.parse_args()
    
    with open(args.path_to_anonymize_to_id) as f:
        map_to_anonymous_ = json.load(f)
    
    iterate_over_labels(args.path_to_labeling, args.path_to_raw_events,
                        map_to_anonymous_, args.path_to_final_dataset)

