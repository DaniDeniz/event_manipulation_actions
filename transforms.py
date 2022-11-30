import cv2
import torch
import copy

import event_to_image
import numpy as np
import random
from PIL import Image, ImageOps
from collections import defaultdict
import transforms_utils


class RandomTimeWindow:
    def __init__(self, video_length_s=2):
        self.video_length = video_length_s
        self.video_length_in_microseconds = video_length_s * 1e6

    def __call__(self, sample):
        events = sample["events"]
        events["t"] -= events["t"][0]
        first_event_t = events["t"][0]
        last_event_t = events["t"][-1]
        last_selectable_event = int(last_event_t - self.video_length_in_microseconds)
        if last_selectable_event < 0:
            remaining_time = -1 * last_selectable_event
            while remaining_time > 0:
                idx = np.argmax(events["t"] >= remaining_time)
                if idx == 0:
                    idx = events["ts"].shape[0] - 1
                    remaining_time -= events["t"][-1]
                else:
                    remaining_time = 0
                    last_selectable_event = 0
                aux_last_event_ts = events["t"][idx]
                events["t"] = np.append(events["t"], events["t"][:idx + 1] + aux_last_event_ts)
                events["x"] = np.append(events["x"], events["x"][:idx + 1])
                events["y"] = np.append(events["y"], events["y"][:idx + 1])
                events["p"] = np.append(events["p"], events["p"][:idx + 1])

        if sample.get("idx_start") is not None and sample.get("idx_end"):
            idx_start = sample.get("idx_start")
            idx_end = sample.get("idx_end")
        else:
            first_event_selected = random.randint(first_event_t, last_selectable_event)
            time_start = first_event_selected
            final_time = time_start + self.video_length_in_microseconds

            idx_start = np.argmax(events["t"] >= time_start)
            # Find the index of the first occurrence when the value is greater or equal to the desired duration
            idx = np.argmax(events["t"] >= final_time)

            if idx == 0:
                idx = events["t"].shape[0] - 1
            # We sum 1 to the index to include in slicing operations
            last_event_selected = idx + 1
            idx_end = last_event_selected

        sample["idx_start"] = idx_start
        sample["idx_end"] = idx_end
        events["x"] = events["x"][idx_start:idx_end]
        events["y"] = events["y"][idx_start:idx_end]
        events["t"] = events["t"][idx_start:idx_end]
        events["p"] = events["p"][idx_start:idx_end]
        sample["events"] = events
        return sample


class EventToTimeSurface:
    def __init__(self, width=70, height=110, time_span_ms=16, polarity=False):
        if polarity:
            self.fn = EventToFramesPolarity(width, height, time_span_ms)
        else:
            self.fn = EventToFrames(width, height, time_span_ms)

    def __call__(self, sample):
        return self.fn(sample)


class EventToFrames:
    def __init__(self, width=70, height=110, time_span_ms=16):
        self.width = width
        self.height = height
        self.time_span_ms = time_span_ms

    def __call__(self, sample):
        events = sample["events"]
        list_of_frames = event_to_image.compose_frame_in_ms(events["x"], events["y"],
                                                            events["t"], events["p"],
                                                            self.time_span_ms,
                                                            max_h=self.height,
                                                            max_w=self.width)
        frames = np.array(list_of_frames)
        sample["frames"] = frames
        del sample["events"]
        return sample


class EventToFramesPolarity:
    def __init__(self, width=70, height=110, time_span_ms=16):
        self.width = width
        self.height = height
        self.time_span_ms = time_span_ms

    def __call__(self, sample):
        events = sample["events"]
        polarity = events["p"]
        x_values = events["x"]
        y_values = events["y"]
        ts_values = events["t"]
        list_of_frames = transforms_utils.compose_frame_in_ms_polarity(polarity, x_values, y_values,
                                                                       ts_values, time_span=self.time_span_ms,
                                                                       max_h=self.height, max_w=self.width)
        sample["frames"] = np.array(list_of_frames)
        del sample["events"]
        return sample


class EventToDecayingTimeSurface:
    def __init__(self, width=70, height=110, time_span_ms=16, polarity=False):
        self.width = width
        self.height = height
        self.time_span_ms = time_span_ms
        self.use_polarity = polarity

    def __call__(self, sample):
        events = sample["events"]
        polarity = events["p"]
        x_values = events["x"]
        y_values = events["y"]
        ts_values = events["t"]

        # if sample["events_id"] == "stone\\play\\mic_segment_013.npy":
        #
        #     import plotly.express as px
        #     import plotly.graph_objects as go
        #     color_polarity = polarity.copy()
        #     color_polarity[color_polarity < 0] = 0
        #
        #     num_events = len(y_values)-1
        #
        #     ts_values_copy = ts_values.copy().astype(np.float64)
        #     ts_values_copy /= 1e3
        #
        #     find_time_2_seconds = np.argmax(ts_values_copy > 2000)
        #
        #     num_events = find_time_2_seconds
        #
        #     y_values_copy = y_values.copy()
        #
        #     ts_values_copy = ts_values_copy - np.min(ts_values_copy[:num_events])
        #     max_value = np.max(y_values_copy)
        #     y_values_copy = max_value - y_values_copy
        #
        #     aux = (ts_values_copy[:num_events] - ts_values_copy[:num_events][-1])/33000.0
        #
        #     tick_font_size = 16
        #
        #     fig = px.scatter_3d(x=x_values[:num_events], y=ts_values_copy[:num_events], z=y_values_copy[:num_events],
        #                         # color=color_polarity[:num_events].astype(str),
        #                         # color=np.exp(aux),
        #                         color=ts_values_copy[:num_events],
        #                         labels=dict(x="Position (X)", z="Position (Y)", y="Time (ms)", size=tick_font_size))
        #
        #     fig.update_traces(marker=dict(size=2,
        #                                   line=dict(width=0.1,
        #                                             color='DarkSlateGrey')),
        #                       selector=dict(mode='markers'))
        #
        #     fig.update_layout(scene_aspectmode='manual',
        #           scene_aspectratio=dict(x=1, y=2.5, z=1), scene=dict(
        #         xaxis=dict(
        #             tickfont=dict(
        #                 size=tick_font_size),
        #             backgroundcolor="white",
        #             gridcolor="#d9d9d9",
        #             showbackground=True,
        #             zerolinecolor="black", ),
        #         yaxis=dict(
        #             tickfont=dict(
        #                 size=tick_font_size),
        #             nticks=11,
        #             range=[0, 2000],
        #             backgroundcolor="white",
        #             gridcolor="#d9d9d9",
        #             showbackground=True,
        #             zerolinecolor="black"),
        #         zaxis=dict(
        #             tickfont=dict(
        #                 size=tick_font_size),
        #             backgroundcolor="white",
        #             gridcolor="#d9d9d9",
        #             showbackground=True,
        #             zerolinecolor="black", ), ),
        #     )
        #
        #     fig.show()

        list_of_frames = transforms_utils.compose_decaying_time_surface_in_ms_polarity(polarity, x_values, y_values,
                                                                                       ts_values,
                                                                                       time_span=self.time_span_ms,
                                                                                       max_h=self.height,
                                                                                       max_w=self.width,
                                                                                       use_polarity=self.use_polarity)
        sample["frames"] = np.array(list_of_frames)
        del sample["events"]
        return sample


class RescaleTensor:
    def __init__(self, scale, offset=0):
        self.scale = scale
        self.offset = offset

    def __call__(self, sample):
        frames = sample["frames"]
        frames *= self.scale
        frames += self.offset
        sample["frames"] = frames
        return sample


class AddPaddingToSquareVideo:
    def __init__(self, target_size):
        self.target_size = target_size

    def __call__(self, sample):
        frames = sample["frames"]
        frames_padded = []

        def padding(img, desired_size):
            delta_width = desired_size - img.size[0]
            delta_height = desired_size - img.size[1]
            pad_width = delta_width // 2
            pad_height = delta_height // 2
            padding_ = (pad_width, pad_height, delta_width - pad_width, delta_height - pad_height)
            return ImageOps.expand(img, padding_)

        for f in frames:
            image = Image.fromarray(f)
            expected_size = f.shape[0] if f.shape[0] >= f.shape[1] else f.shape[1]
            expected_size = expected_size if expected_size > self.target_size else self.target_size
            frames_padded.append(np.array(padding(image, expected_size)))
        sample["frames"] = np.array(frames_padded)
        return sample


class VideoToTensor:
    # Convert Video from (T, H, W, C) to (C, T, H, W)
    def __call__(self, sample):
        frames = sample["frames"]
        if len(frames.shape) < 4:
            frames = np.expand_dims(frames, axis=-1)
            # frames = np.concatenate((frames, frames, frames), axis=-1)

        frames = np.transpose(frames, (3, 0, 1, 2))
        frames = frames.astype(np.float32)
        sample["frames"] = torch.from_numpy(frames).contiguous()
        return sample


class PILtoNDArray:
    def __call__(self, sample):
        frames_list = []
        for f in sample["frames"]:
            frames_list.append(np.array(f))
        sample["frames"] = np.array(frames_list)
        return sample


class TensorToVideo:
    def __call__(self, sample):
        frames = sample["frames"]
        frames = frames.numpy()
        frames = np.transpose(frames, (1, 2, 3, 0))
        sample["frames"] = frames.astype(np.uint8)
        # sample["frames"] = frames
        return sample


class MaxFramesPerTimestep:
    def __init__(self, max_timesteps):
        self.max_timesteps = max_timesteps

    def __call__(self, sample):
        frames = sample["frames"]
        if frames.shape[0] > self.max_timesteps:
            sample["frames"] = frames[:self.max_timesteps]
        else:
            frames_left = self.max_timesteps - frames.shape[0]
            if len(frames.shape) < 4:
                zeros = np.zeros((frames_left, frames.shape[1], frames.shape[2]))
            else:
                zeros = np.zeros((frames_left, frames.shape[1], frames.shape[2], frames.shape[3]))
            sample["frames"] = np.concatenate((frames, zeros), axis=0)

        # print("Nº Frames:", sample["frames"].shape[0], sample["events_id"])
        return sample


class ReduceNoise:
    def __call__(self, sample):
        frames = sample["frames"]
        frames_blur = []
        for f in frames:
            orig_h, orig_w = f.shape[0], f.shape[1]
            f = cv2.resize(f, None, fx=1.10, fy=1.10)
            x = cv2.medianBlur(f, 3)
            # x = cv2.GaussianBlur(f, [3, 3], 0)
            x = cv2.resize(x, (orig_h, orig_w))
            frames_blur.append(x)
        sample["frames"] = np.array(frames_blur)
        return sample


class FormatEventsForTesting:
    def __init__(self, video_length_s=2, window_slide_s=0.5):
        self.video_length = video_length_s
        self.window_slide = window_slide_s
        self.video_length_in_microseconds = video_length_s * 1e6
        self.window_slide_in_microseconds = self.window_slide * 1e6

    def __call__(self, sample):
        events = sample["events"]
        events["t"] -= events["t"][0]
        new_events = defaultdict(list)
        while events["t"].shape[0] > 0:
            idx = np.argmax(events["t"] >= (events["t"][0] + self.video_length_in_microseconds))
            idx = idx if idx > 0 else events["t"].shape[0] - 1
            new_events["t"].append(events["t"][:idx + 1])
            new_events["x"].append(events["x"][:idx + 1])
            new_events["y"].append(events["y"][:idx + 1])
            new_events["p"].append(events["p"][:idx + 1])

            remove_until_idx = np.argmax(events["t"] >= (events["t"][0] + self.window_slide_in_microseconds))

            # If we reach the end of the events with a video length lower than the required, we dont select more events
            remove_until_idx = remove_until_idx if idx != events["t"].shape[0] - 1 else idx

            events["t"] = events["t"][remove_until_idx + 1:]
            events["x"] = events["x"][remove_until_idx + 1:]
            events["y"] = events["y"][remove_until_idx + 1:]
            events["p"] = events["p"][remove_until_idx + 1:]
        sample["events"] = new_events
        return sample


class FormatEventsForLiveStreaming:
    def __init__(self):
        pass

    def __call__(self, sample):
        events = sample["events"]
        events["t"] -= events["t"][0]
        new_events = defaultdict(list)

        new_events["t"].append(events["t"])
        new_events["x"].append(events["x"])
        new_events["y"].append(events["y"])
        new_events["p"].append(events["p"])

        sample["events"] = new_events
        return sample


class EventToFramesTest:
    def __init__(self, width=110, height=70, time_span_ms=16, use_polarity=False, use_decaying=False):
        if use_decaying:
            self.individual_events_to_frames = EventToDecayingTimeSurface(width=width, height=height,
                                                                          time_span_ms=time_span_ms,
                                                                          polarity=use_polarity)
        else:
            self.individual_events_to_frames = EventToTimeSurface(width=width, height=height,
                                                                  time_span_ms=time_span_ms,
                                                                  polarity=use_polarity)

    def __call__(self, sample):
        clips_list = []
        events = sample["events"]
        n_clips = len(events["t"])
        for i in range(n_clips):
            clips_list.append(
                self.individual_events_to_frames(
                    {"events": {
                        "t": events["t"][i],
                        "x": events["x"][i],
                        "y": events["y"][i],
                        "p": events["p"][i],
                        },
                        "events_id": sample["events_id"]
                    }
                )["frames"])
        del sample["events"]
        sample["clips"] = clips_list
        return sample


class AddPaddingToSquareVideoTest:
    def __init__(self, target_size):
        self.padding_to_square = AddPaddingToSquareVideo(target_size=target_size)

    def __call__(self, sample):
        clips_list = []
        clips = sample["clips"]
        n_clips = len(clips)
        for i in range(n_clips):
            clips_list.append(
                self.padding_to_square(
                    {"frames": clips[i]})["frames"])
        sample["clips"] = clips_list
        return sample


class ReduceNoiseTest:
    def __init__(self):
        self.reduce_noise = ReduceNoise()

    def __call__(self, sample):
        clips_list = []
        clips = sample["clips"]
        n_clips = len(clips)
        for i in range(n_clips):
            clips_list.append(
                self.reduce_noise(
                    {"frames": clips[i]})["frames"])
        sample["clips"] = clips_list
        return sample


class MaxFramesPerTimestepTest:
    def __init__(self, max_timesteps):
        self.max_frames_per_timestep = MaxFramesPerTimestep(max_timesteps=max_timesteps)

    def __call__(self, sample):
        clips_list = []
        clips = sample["clips"]
        n_clips = len(clips)
        for i in range(n_clips):
            clips_list.append(
                self.max_frames_per_timestep(
                    {"frames": clips[i]})["frames"])
        sample["clips"] = clips_list
        return sample


class VideoToTensorTest:
    def __init__(self):
        self.video_to_tensor = VideoToTensor()

    def __call__(self, sample):
        frames = np.array(sample["clips"])
        if len(frames.shape) < 5:
            frames = np.expand_dims(frames, axis=-1)

        frames = np.transpose(frames, (4, 0, 1, 2, 3))
        frames = frames.astype(np.float32)
        sample["frames"] = torch.from_numpy(frames).contiguous()
        del sample["clips"]
        return sample


class ResizeClipsTest:
    def __init__(self, size):
        self.size = size

    def __call__(self, sample):
        clips_list = []
        clips = sample["clips"]
        n_clips = len(clips)
        for i in range(n_clips):
            new_frames = []
            for f in clips[i]:
                new_frames.append(
                    cv2.resize(f, (self.size, self.size),  interpolation=cv2.INTER_NEAREST))
            new_frames = np.array(new_frames)
            clips_list.append(new_frames)
        sample["clips"] = clips_list
        return sample


class RandomShortSideScale:
    def __init__(self, min_size, max_size):
        self.target_size = random.randint(min_size, max_size)

    def __call__(self, sample):
        frames = sample["frames"]
        frames_list = []
        for f in frames:
            x = cv2.resize(f, (self.target_size, self.target_size), interpolation=cv2.INTER_NEAREST)
            frames_list.append(x)
        sample["frames"] = np.array(frames_list)
        return sample


class RemoveIsolatedPixels:
    def __init__(self):
        pass

    def __call__(self, sample):
        frames = sample["frames"]
        frames_list = []
        for f in frames:
            new_frame = np.zeros_like(f)
            if len(f.shape) > 2 and f.shape[-1] == 3:
                for i in range(f.shape[-1]):
                    new_frame[..., i] = transforms_utils.remove_isolated_pixels(f[..., i])
            else:
                new_frame = transforms_utils.remove_isolated_pixels(f)
            frames_list.append(new_frame)
        sample["frames"] = np.array(frames_list)
        return sample


class RemoveIsolatedPixelsTest:
    def __init__(self):
        self.remove_isolated = RemoveIsolatedPixels()

    def __call__(self, sample):
        clips_list = []
        clips = sample["clips"]
        n_clips = len(clips)
        for i in range(n_clips):
            clips_list.append(
                self.remove_isolated(
                    {"frames": clips[i]})["frames"])
        sample["clips"] = clips_list
        return sample


class TwoCropTransform:
    """Create two crops of the same video"""
    def __init__(self, transform):
        self.transform = transform

    def __call__(self, x):
        x_1 = copy.deepcopy(x)
        x_2 = copy.deepcopy(x)
        x_1 = self.transform(x_1.copy())
        x_2.update({"idx_start": x_1.get("idx_start"),
                    "idx_end": x_1.get("idx_end")
                    })
        return [x_1, self.transform(x_2)]
