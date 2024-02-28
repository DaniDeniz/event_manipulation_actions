import yaml
import os
import cv2
import shutil
import numpy as np
from video_writer import VideoWriter
import concurrent.futures
import event_to_image


def examine_original_dataset(time_span, desired_fps):
    with open('config.yaml', 'r') as f:
        config_file = yaml.full_load(f)
    dataset_dir = config_file.get("dataset")
    dataset_dir = dataset_dir[0]
    dest_directory = "{}/../tracking_event_mp4".format(dataset_dir)
    # executor = concurrent.futures.ProcessPoolExecutor(max_workers=16)
    for directory in os.listdir(dataset_dir):
        subject, item, _ = directory.split("_")
        for individual_videos in os.listdir(os.path.join(dataset_dir, directory)):
           save_video(dataset_dir,
                            directory, individual_videos,
                            time_span, desired_fps, dest_directory)
            # visualize_video(dataset_dir, directory, individual_videos, time_span, subject, item)


def save_video(dataset_dir, directory, individual_videos, time_span, desired_fps, dest_directory):
    list_of_frames = event_to_image.process_segment(dataset_dir, directory, individual_videos, time_span)
    save_generated_videos(np.array(list_of_frames), time_span=time_span, fps=desired_fps,
                          base_dir=os.path.join(dest_directory, directory),
                          video_name=individual_videos.split(".")[0])


def visualize_video(dataset_dir, directory, individual_videos, time_span, subject, item):
    list_of_frames = event_to_image.process_segment(dataset_dir, directory, individual_videos, time_span)
    visualize_frames(list_of_frames, time_span=time_span, window_name="{} - {}".format(subject, item))


def visualize_frames(list_of_frames, time_span=16, window_name="Frame"):
    for frame in list_of_frames:
        # frame = cv2.applyColorMap(frame, cv2.COLORMAP_MAGMA)
        frame = cv2.resize(frame, None, fx=4, fy=4)
        # frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        cv2.imshow(window_name, frame)
        if cv2.waitKey(time_span) & 0xFF == ord('q'):
            break
    cv2.destroyWindow(window_name)


def organize_dataset_in_folders():
    with open('config.yaml', 'r') as f:
        config_file = yaml.full_load(f)
    dataset_dir = config_file.get("dataset")[0]
    classes_list = config_file.get("classes")

    new_directory = "{}/../organized".format(dataset_dir)
    for directory in os.listdir(dataset_dir):
        subject, item, _ = directory.split("_")
        for individual_videos in os.listdir(os.path.join(dataset_dir, directory)):
            segment_idx = int(individual_videos.split("_")[-1].split(".")[0])
            class_selected = classes_list.get(item)[(segment_idx-1) % 5]
            new_individual_videos = "{}_{}".format(subject, individual_videos)
            os.makedirs(os.path.join(new_directory, item, class_selected), exist_ok=True)
            shutil.copy(os.path.join(dataset_dir, directory, individual_videos),
                        os.path.join(new_directory, item, class_selected, new_individual_videos))


def examine_organized_dataset(time_span, desired_fps):
    with open('config.yaml', 'r') as f:
        config_file = yaml.full_load(f)
    dataset_dir_ = config_file.get("dataset")
    dataset_dir = "{}/organized".format(dataset_dir_[0])
    dest_directory = "{}/organized_mp4".format(dataset_dir_[0])
    executor = concurrent.futures.ProcessPoolExecutor(max_workers=16)
    for item in os.listdir(dataset_dir):
        for actions in os.listdir(os.path.join(dataset_dir, item)):
            os.makedirs(os.path.join(dest_directory, item, actions), exist_ok=True)
            for individual_segment in os.listdir(os.path.join(dataset_dir, item, actions)):
                executor.submit(save_video, dataset_dir,
                                os.path.join(item, actions), individual_segment,
                                time_span, desired_fps, dest_directory)


def split_dataset_train_val_test(train=0.7, test=0.15, val=0.15):
    import random
    import math
    dataset_dir = "F:/Datasets/Telluride2015/DavisHandSegments/organized"
    dest_dir = "{}_splitted_2".format(dataset_dir)
    for item in os.listdir(dataset_dir):
        for actions in os.listdir(os.path.join(dataset_dir, item)):
            segments_list = []
            for individual_segment in os.listdir(os.path.join(dataset_dir, item, actions)):
                segments_list.append((item, actions, individual_segment))
            random.shuffle(segments_list)
            segments_list_len = len(segments_list)
            os.makedirs(os.path.join(dest_dir, "train", item, actions))
            os.makedirs(os.path.join(dest_dir, "validation", item, actions))
            os.makedirs(os.path.join(dest_dir, "test", item, actions))
            [shutil.copy(os.path.join(dataset_dir, segment[0], segment[1], segment[2]),
                         os.path.join(dest_dir, "train", segment[0], segment[1], segment[2]))
             for segment in segments_list[:math.floor(segments_list_len*train)]]

            [shutil.copy(os.path.join(dataset_dir, segment[0], segment[1], segment[2]),
                         os.path.join(dest_dir, "validation", segment[0], segment[1], segment[2]))
             for segment in segments_list[math.floor(segments_list_len * train):math.floor(segments_list_len * (train + val))]]

            [shutil.copy(os.path.join(dataset_dir, segment[0], segment[1], segment[2]),
                         os.path.join(dest_dir, "test", segment[0], segment[1], segment[2]))
             for segment in segments_list[math.floor(segments_list_len * (train + val)):]]


def split_dataset_cross_validation(train=0.7, val=0.15, k=4):
    import random
    from sklearn.model_selection import KFold
    import math
    # dataset_dir = "E:/Datasets/Telluride2015/DavisHandSegments/organized"
    dataset_dir = "E:/Datasets/DavisHandSegments/data/all_davis_hand_dataset_tracker_npy"
    dest_dir = "{}_folds".format(dataset_dir)
    for item in os.listdir(dataset_dir):
        for actions in os.listdir(os.path.join(dataset_dir, item)):
            segments_list = []
            for individual_segment in os.listdir(os.path.join(dataset_dir, item, actions)):
                segments_list.append((item, actions, individual_segment))
            segments_list_len = len(segments_list)
            k_fold = KFold(n_splits=k, shuffle=True)

            for i, (indexes_train, indexes_test) in enumerate(k_fold.split(segments_list)):
                random.shuffle(indexes_train)
                idx_val = int(len(indexes_train) * 0.2)
                indexes_validation = indexes_train[-idx_val:]
                indexes_train = indexes_train[:-idx_val]

                os.makedirs(os.path.join(dest_dir, "kfold_{}".format(i+1), "train", item, actions), exist_ok=True)
                os.makedirs(os.path.join(dest_dir, "kfold_{}".format(i+1), "validation", item, actions), exist_ok=True)
                os.makedirs(os.path.join(dest_dir, "kfold_{}".format(i+1), "test", item, actions), exist_ok=True)

                segment_train = [segments_list[i] for i in indexes_train]
                [shutil.copy(os.path.join(dataset_dir, segment[0], segment[1], segment[2]),
                             os.path.join(dest_dir, "kfold_{}".format(i+1), "train", segment[0], segment[1], segment[2]))
                 for segment in segment_train]

                segment_validation = [segments_list[i] for i in indexes_validation]
                [shutil.copy(os.path.join(dataset_dir, segment[0], segment[1], segment[2]),
                             os.path.join(dest_dir, "kfold_{}".format(i+1), "validation", segment[0], segment[1], segment[2]))
                 for segment in segment_validation]

                segment_test = [segments_list[i] for i in indexes_test]
                [shutil.copy(os.path.join(dataset_dir, segment[0], segment[1], segment[2]),
                             os.path.join(dest_dir, "kfold_{}".format(i+1), "test", segment[0], segment[1], segment[2]))
                 for segment in segment_test]


def split_dataset_train_val_test_author(train=0.75, author="and"):
    import random
    import math
    dataset_dir = "F:/Datasets/Telluride2015/DavisHandSegments/organized"
    dest_dir = "{}_splitted_{}".format(dataset_dir, author)
    for item in os.listdir(dataset_dir):
        for actions in os.listdir(os.path.join(dataset_dir, item)):
            segments_list = []
            for individual_segment in os.listdir(os.path.join(dataset_dir, item, actions)):
                segments_list.append((item, actions, individual_segment))
            test_list = [s for s in segments_list if author in s[-1]]
            train_val_list = [s for s in segments_list if author not in s[-1]]
            random.shuffle(train_val_list)
            train_val_list_len = len(train_val_list)
            os.makedirs(os.path.join(dest_dir, "train", item, actions))
            os.makedirs(os.path.join(dest_dir, "validation", item, actions))
            os.makedirs(os.path.join(dest_dir, "test", item, actions))
            [shutil.copy(os.path.join(dataset_dir, segment[0], segment[1], segment[2]),
                         os.path.join(dest_dir, "train", segment[0], segment[1], segment[2]))
             for segment in train_val_list[:math.floor(train_val_list_len*train)]]

            [shutil.copy(os.path.join(dataset_dir, segment[0], segment[1], segment[2]),
                         os.path.join(dest_dir, "validation", segment[0], segment[1], segment[2]))
             for segment in train_val_list[math.floor(train_val_list_len * train):]]

            [shutil.copy(os.path.join(dataset_dir, segment[0], segment[1], segment[2]),
                         os.path.join(dest_dir, "test", segment[0], segment[1], segment[2]))
             for segment in test_list]


def save_generated_videos(list_of_frames, time_span, fps,  base_dir, video_name):
    list_of_frames_2 = []
    for f in list_of_frames:
        frame = cv2.applyColorMap(f, cv2.COLORMAP_MAGMA)
        frame = cv2.resize(frame, None, fx=4, fy=4)
        list_of_frames_2.append(frame)
    out_w = VideoWriter(base_dir=base_dir, fps=fps)
    out_w.write(video_name, np.array(list_of_frames_2))


if __name__ == '__main__':
    # split_dataset_train_val_test_author(train=0.85, author="mic")
    split_dataset_cross_validation(k=4)