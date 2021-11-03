import numpy as np
import os
import scipy.io as sio
import cv2
import load_data


def process_segment(dataset_dir, directory, individual_videos, time_span):
    segment = load_data.load_segment(os.path.join(dataset_dir, directory, individual_videos))
    # time_span = 16
    list_of_frames = compose_frame_in_ms(segment["x"], segment["y"],
                                         segment["t"], segment["p"], time_span=time_span)
    return list_of_frames


def find_idx_by_time(ts_values, time_span_microseconds):
    time_start = ts_values[0]
    final_time = time_start + time_span_microseconds
    # Find the index of the first occurrence when the value is greater or equal to the desired duration
    idx = np.argmax(ts_values >= final_time)

    # If remaining time is below the final desired time, then we define the index as the last one
    if idx == 0:
        idx = ts_values.shape[0] - 1
    # We sum 1 to the index to include in slicing operations
    return idx + 1


def process_raw_composed_frame(frame):
    frame = cv2.normalize(frame, None, 0, 255, cv2.NORM_MINMAX)
    frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    # frame = np.reshape(frame, (frame.shape[0], frame.shape[1], 1))
    frame = frame.astype(np.uint8)
    return frame


def compose_frame_in_ms(x_values, y_values, ts_values, p_values, time_span=16, max_h=110, max_w=70):
    time_span_microseconds = time_span * 1000
    list_of_frames = []
    while ts_values.shape[0] > 0:
        idx = find_idx_by_time(ts_values, time_span_microseconds)
        x_ = x_values[0:idx]
        y_ = y_values[0:idx]

        # Inverted height and width because the image is going to be rotated 90 degrees
        current_frame = np.zeros((max_w, max_h))
        current_frame[x_, y_] = (ts_values[0:idx] - ts_values[0])
        current_frame = process_raw_composed_frame(current_frame)
        list_of_frames.append(current_frame)

        x_values = x_values[idx:]
        y_values = y_values[idx:]
        ts_values = ts_values[idx:]
        p_values = p_values[idx:]

    return list_of_frames
