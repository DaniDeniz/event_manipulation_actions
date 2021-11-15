import scipy.io as sio
import os
import pandas as pd
import numpy as np
import event_to_image
import cv2


def process_segment(mat_file, subject, item, labeled_information, dest_data_location):

    for i, (_, row) in enumerate(labeled_information.iterrows()):
        row = row.to_dict()
        start_idx = row["start_time"]
        end_idx = row["end_time"]

        selected_ts = mat_file["ts"][start_idx:end_idx]
        selected_p = mat_file["pol"][start_idx:end_idx]

        # Vertical Flip image
        selected_x = mat_file["x"][start_idx:end_idx]
        selected_y = mat_file["y"][start_idx:end_idx]
        selected_y = 255 - selected_y

        # Crop values in width higher than 190
        crop_depending_on_x = selected_x < 190
        selected_x = selected_x[crop_depending_on_x]
        selected_y = selected_y[crop_depending_on_x]
        selected_ts = selected_ts[crop_depending_on_x]
        selected_p = selected_p[crop_depending_on_x]

        # Crop values in width smaller than 30
        crop_depending_on_x = selected_x > 29
        selected_x = selected_x[crop_depending_on_x] - 30
        selected_y = selected_y[crop_depending_on_x]
        selected_ts = selected_ts[crop_depending_on_x]
        selected_p = selected_p[crop_depending_on_x]

        crop_depending_on_y = selected_y > 75
        selected_x = selected_x[crop_depending_on_y]
        selected_y = selected_y[crop_depending_on_y]
        selected_y -= 76
        selected_ts = selected_ts[crop_depending_on_y]
        selected_p = selected_p[crop_depending_on_y]

        segment = {
            "x": selected_x,
            "y": selected_y,
            "ts": selected_ts,
            "p": selected_p,
            "max_width": 160,
            "max_height": 180
        }

        # list_of_frames = event_to_image.compose_frame_in_ms(segment["x"], segment["y"],
        #                                                     segment["ts"], segment["p"], time_span=33,
        #                                                     max_h=segment["max_height"],
        #                                                     max_w=segment["max_width"])
        # cv2.imwrite("image.png", list_of_frames[30])
        os.makedirs(os.path.join(dest_data_location, "{}_{}_rgb".format(subject, item)), exist_ok=True)
        np.save(os.path.join(dest_data_location, "{}_{}_rgb".format(subject, item),
                            "segment_{:03d}.npy".format(i + 1)),
                segment)


def read_labels(labels_file):
    labels = {}
    subjects = {
        "4": "and",
        "3": "cor",
        "1": "gui",
        "2": "kos",
        "5": "mic"
    }

    labels["cup"] = pd.read_excel(labels_file, sheet_name="cup")
    labels["knife"] = pd.read_excel(labels_file, sheet_name="knife")
    labels["spoon"] = pd.read_excel(labels_file, sheet_name="spoon")
    labels["spatula"] = pd.read_excel(labels_file, sheet_name="spatula")
    labels["sponge"] = pd.read_excel(labels_file, sheet_name="sponge")
    labels["stone"] = pd.read_excel(labels_file, sheet_name="stone")

    for key in labels.keys():
        labels[key]["subject_id"] = labels[key]["subject_id"].apply(lambda x: subjects[str(x)])
        labels[key]["start_time"] = labels[key]["start_time"].apply(lambda x: x - 1)
        labels[key]["time_2"] = labels[key]["time_2"].apply(lambda x: x - 1)
        labels[key]["end_time"] = labels[key]["end_time"].apply(lambda x: x - 1)
        labels[key]["action_id"] = labels[key]["action_id"].apply(lambda x: x - 1)

    return labels


def generate_dataset(raw_data_location, dest_data_location, labels_file):
    labels = read_labels(labels_file)

    for file in os.listdir(raw_data_location):
        if file.endswith(".mat"):
            mat_file = sio.loadmat(os.path.join(raw_data_location, file))
            subject = file.split("_")[0]
            item = file.split("_")[1]
            labeled_information = labels[item][labels[item]["subject_id"] == subject]
            process_segment(mat_file, subject, item, labeled_information, dest_data_location)


if __name__ == '__main__':
    labels_file = "F:/Datasets/Telluride2015/DavisHandSegments/raw_data/labeling_DAVIS.xlsx"
    raw_data_location = "F:/Datasets/Telluride2015/DavisHandSegments/raw_data"
    new_data_location = "F:/Datasets/Telluride2015/DavisHandSegments/raw_data_processed"
    generate_dataset(raw_data_location, new_data_location, labels_file)

