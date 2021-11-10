import numpy as np
import os
import cv2
import load_data


def process_segment(dataset_dir, directory, individual_videos, time_span):
    segment, (max_h, max_w) = load_data.load_segment(os.path.join(dataset_dir, directory, individual_videos),
                                                     get_frame_size=True)

    list_of_frames = compose_frame_in_ms(segment["x"], segment["y"],
                                         segment["t"], segment["p"], time_span=time_span,
                                         max_h=max_h, max_w=max_w)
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
    frame = frame.astype(np.uint8)
    return frame


def compose_frame_in_ms(x_values, y_values, ts_values, p_values, time_span=16, max_h=256, max_w=256):
    time_span_microseconds = time_span * 1000
    list_of_frames = []
    while ts_values.shape[0] > 0:
        idx = find_idx_by_time(ts_values, time_span_microseconds)
        x_ = x_values[0:idx]
        y_ = y_values[0:idx]

        current_frame = np.zeros((max_h, max_w))
        current_frame[y_, x_] = (ts_values[0:idx] - ts_values[0])
        current_frame = process_raw_composed_frame(current_frame)
        list_of_frames.append(current_frame)
        x_values = x_values[idx:]
        y_values = y_values[idx:]
        ts_values = ts_values[idx:]
        p_values = p_values[idx:]

    return list_of_frames
