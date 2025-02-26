import cv2
import torch
import copy

import event_to_image
import numpy as np
import random
from PIL import Image, ImageOps
from collections import defaultdict
import transforms_utils


import random
import numpy as np

class RandomFrameWindowTest:
    def __init__(self, video_length_s=2, fps=30):
        self.video_length = video_length_s
        self.num_frames = int(video_length_s * fps)

    def __call__(self, sample):
        frames = sample["frames"]
        total_frames = frames.shape[0]

        if total_frames <= self.num_frames:
            sample["frames"] = frames
        else:
            start_idx = random.randint(0, total_frames - self.num_frames)
            end_idx = start_idx + self.num_frames
            sample["frames"] = frames[start_idx:end_idx]

        return sample
    
class RandomFrameWindow:
    def __init__(self, video_length_s=2, fps=30):
        self.video_length = video_length_s
        self.num_frames = int(video_length_s * fps)

    def __call__(self, sample):
        frames = sample["frames"]
        total_frames = frames.shape[0]

        if total_frames < self.num_frames:
            repetitions = int(np.ceil(self.num_frames / total_frames))
            frames = np.tile(frames, (repetitions, 1, 1, 1))[:self.num_frames]
        else:
            start_idx = random.randint(0, total_frames - self.num_frames)
            end_idx = start_idx + self.num_frames
            frames = frames[start_idx:end_idx]

        sample["frames"] = frames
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
            f = f.astype(np.uint8)

            if f.ndim == 3 and f.shape[-1] == 1:
                image = Image.fromarray(f.squeeze(), mode="L")
            elif f.ndim == 2:
                image = Image.fromarray(f, mode="L")
            else:
                image = Image.fromarray(f, mode="RGB")

            expected_size = max(f.shape[:2])
            expected_size = max(expected_size, self.target_size)

            frames_padded.append(np.array(padding(image, expected_size)))

        sample["frames"] = np.array(frames_padded)
        return sample

class CropToSquareVideo:
    def __init__(self):
        self.target_size = 0

    def __call__(self, sample):
        frames = sample["frames"]
        frames_cropped = []

        def crop_center(img, crop_size):
            width, height = img.size
            new_width, new_height = crop_size, crop_size

            left = (width - new_width) // 2
            top = (height - new_height) // 2
            right = left + new_width
            bottom = top + new_height

            return img.crop((left, top, right, bottom))

        for f in frames:
            if f.shape[-1] == 1:
                f = np.repeat(f, 3, axis=-1)

            f = f.astype(np.uint8)
            image = Image.fromarray(f, mode="RGB")            
            crop_size = min(image.size)
            cropped_image = crop_center(image, crop_size)
            
            frames_cropped.append(np.array(cropped_image))

        sample["frames"] = np.array(frames_cropped)
        return sample


class VideoToTensor:
    def __call__(self, sample):
        frames = sample["frames"]
        if len(frames.shape) < 4:
            frames = np.expand_dims(frames, axis=-1)

        frames = np.transpose(frames, (3, 0, 1, 2))
        frames = frames.astype(np.float32)
        sample["frames"] = torch.from_numpy(frames).contiguous()
        return sample

class TwoCropTransform:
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
    
class ResizeToSquare:
    def __init__(self, target_size):
        self.target_size = target_size

    def __call__(self, sample):
        frames = sample["frames"]
        resized_frames = []
        for f in frames:
            resized_frame = cv2.resize(f, (self.target_size, self.target_size), interpolation=cv2.INTER_NEAREST)
            resized_frames.append(resized_frame)
        sample["frames"] = np.array(resized_frames)
        return sample
