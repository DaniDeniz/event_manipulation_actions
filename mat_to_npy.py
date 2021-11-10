import numpy as np
import scipy.io as sio
import os


def process_mat_files_in_dir(dir_path, dest_path):
    for mat_file in os.listdir(dir_path):
        if mat_file.endswith('.mat'):
            mat_file_path = os.path.join(dir_path, mat_file)
            mat_data = sio.loadmat(mat_file_path)
            segment = mat_data['segmented_td'][0][0]
            selected_x = np.reshape(segment["x"], (segment["x"].shape[0],)) - 1
            selected_y = np.reshape(segment["y"], (segment["y"].shape[0],)) - 1
            selected_ts = np.reshape(segment["ts"], (segment["ts"].shape[0],))
            selected_p = np.reshape(segment["p"], (segment["p"].shape[0],))

            segment = {
                "x": selected_x,
                "y": selected_y,
                "ts": selected_ts,
                "p": selected_p,
                "max_width": 70,
                "max_height": 110
            }
            os.makedirs(dest_path, exist_ok=True)
            np.save(os.path.join(dest_path, "{}.npy".format(mat_file[:-4])), segment)


def mat_to_npy(orig_directory, dest_directory):
    for d in os.listdir(orig_directory):
        if os.path.isdir(os.path.join(orig_directory, d)):
            for d2 in os.listdir(os.path.join(orig_directory, d)):
                if os.path.isdir(os.path.join(orig_directory, d, d2)):
                    for d3 in os.listdir(os.path.join(orig_directory, d, d2)):
                        process_mat_files_in_dir(os.path.join(orig_directory, d, d2, d3),
                                                 os.path.join(dest_directory, d, d2, d3))
                else:
                    process_mat_files_in_dir(os.path.join(orig_directory, d, d2),
                                             os.path.join(dest_directory, d, d2))
        else:
            process_mat_files_in_dir(os.path.join(orig_directory, d),
                                     os.path.join(dest_directory, d))


if __name__ == '__main__':
    directory = "F:/Datasets/DavisHandSegments/data/mic_davis_hand_dataset_val_3"
    dest_dir = "F:/Datasets/DavisHandSegments/data/mic_davis_hand_dataset_val_3_tracker_npy"
    mat_to_npy(directory, dest_dir)