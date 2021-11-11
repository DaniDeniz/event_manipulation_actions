import numpy as np
import event_to_image
import math
import cv2


def plot_points_on_background(y, x, background, points_color=[0, 0, 255]):
    """Return numpy image with overlayed points.
    Args:
        x, y : numpy vectors with points coordinates (might be empty).
        background: (height x width x 3) torch tensor.
        color: color of points [red, green, blue] uint8.
    """
    if x.size == 0:
        return background
    background = np.array(background)
    if not (len(background.shape) == 3 and background.shape[-1] == 3):
        raise ValueError("background should be (height x width x color).")
    height, width, _ = background.shape
    x_min, x_max = x.min(), x.max()
    y_min, y_max = y.min(), y.max()
    if not (x_min >= 0 and y_min >= 0 and x_max < width and y_max < height):
        raise ValueError('points coordinates are outsize of "background" ' "boundries.")
    background[y, x, :] = points_color
    return background


def compose_decaying_time_surface_in_ms_polarity(polarity_values, x_values, y_values,
                                                 ts_values, time_span=16, max_h=110, max_w=70,
                                                 use_polarity=False, max_surfaces_to_compute=4):
    time_span_microseconds = time_span * 1000
    ts_values_for_iterate = ts_values
    list_of_frames = []
    idx_list = []

    while ts_values_for_iterate.shape[0] > 0:
        aux_idx = event_to_image.find_idx_by_time(ts_values_for_iterate, time_span_microseconds)
        idx_list.append(aux_idx)
        idx = sum(idx_list)

        polarity = polarity_values[:idx] == 1
        x_negative = x_values[:idx][~polarity].astype(np.int)
        y_negative = y_values[:idx][~polarity].astype(np.int)
        x_positive = x_values[:idx][polarity].astype(np.int)
        y_positive = y_values[:idx][polarity].astype(np.int)
        ts_positive = ts_values[:idx][polarity].astype(np.float)
        ts_negative = ts_values[:idx][~polarity].astype(np.float)
        last_ts = ts_values[:idx][-1]

        positive_frame = np.zeros((max_w, max_h), np.float32)
        if len(ts_positive) > 0:
            aux = ts_positive - last_ts
            aux /= time_span_microseconds
            positive_frame[x_positive, y_positive] = np.exp(aux)

        negative_frame = np.zeros((max_w, max_h), np.float32)
        if len(ts_negative) > 0:
            aux = ts_negative - last_ts
            aux /= time_span_microseconds
            negative_frame[x_negative, y_negative] = np.exp(aux)
        if use_polarity:
            current_frame = np.full((max_w, max_h, 3), 0, dtype=np.float32)
            current_frame[:, :, 0] = positive_frame
            current_frame[:, :, 2] = negative_frame
        else:
            current_frame = np.maximum(positive_frame, negative_frame)

        current_frame = cv2.rotate(current_frame, cv2.ROTATE_90_CLOCKWISE)
        current_frame = cv2.normalize(current_frame, 0, 255, norm_type=cv2.NORM_MINMAX)
        current_frame = current_frame.astype(np.uint8)

        list_of_frames.append(current_frame)
        ts_values_for_iterate = ts_values_for_iterate[aux_idx:]
        if len(idx_list) == max_surfaces_to_compute:
            polarity_values = polarity_values[idx_list[0]:]
            x_values = x_values[idx_list[0]:]
            y_values = y_values[idx_list[0]:]
            ts_values = ts_values[idx_list[0]:]
            del idx_list[0]

    return list_of_frames


def compose_frame_in_ms_polarity(polarity_values, x_values, y_values, ts_values, time_span=16, max_h=110, max_w=70):
    time_span_microseconds = time_span * 1000
    list_of_frames = []
    while ts_values.shape[0] > 0:
        idx = event_to_image.find_idx_by_time(ts_values, time_span_microseconds)
        polarity = polarity_values[0:idx] == 1
        x_negative = x_values[0:idx][~polarity].astype(np.int)
        y_negative = y_values[0:idx][~polarity].astype(np.int)
        x_positive = x_values[0:idx][polarity].astype(np.int)
        y_positive = y_values[0:idx][polarity].astype(np.int)

        # Inverted height and width because the image is going to be rotated 90 degrees
        current_frame = process_polarity_frame(x_positive, y_positive, x_negative, y_negative,
                                               width=max_w, height=max_h)
        list_of_frames.append(current_frame)

        x_values = x_values[idx:]
        y_values = y_values[idx:]
        ts_values = ts_values[idx:]
        # p_values = p_values[idx:]

    return list_of_frames


def process_polarity_frame(x_positive, y_positive, x_negative, y_negative, width, height, background=None):
    positive_histogram, _, _ = np.histogram2d(
        x_positive,
        y_positive,
        bins=(width, height),
        range=[[0, width], [0, height]],
    )
    negative_histogram, _, _ = np.histogram2d(
        x_negative,
        y_negative,
        bins=(width, height),
        range=[[0, width], [0, height]],
    )

    red = np.transpose(positive_histogram > negative_histogram)
    blue = np.transpose(positive_histogram < negative_histogram)

    if background is None:
        height, width = red.shape
        background = np.full((height, width, 3), 0, dtype=np.uint8)
    y, x = np.nonzero(red)
    points_on_background = plot_points_on_background(
        y, x, background, [255, 0, 0]
    )
    y, x = np.nonzero(blue)
    points_on_background = plot_points_on_background(
        y, x, points_on_background, [0, 0, 255]
    )
    return points_on_background


def remove_isolated_pixels(image, c=8):
    connectivity = c

    output = cv2.connectedComponentsWithStats(image, connectivity, cv2.CV_32S)

    num_stats = output[0]
    labels = output[1]
    stats = output[2]

    new_image = image.copy()

    for label in range(num_stats):
        if stats[label, cv2.CC_STAT_AREA] == 1:
            new_image[labels == label] = 0

    return new_image
