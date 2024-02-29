from torch.utils.data import DataLoader, random_split
from torchvision import transforms as transf
import pytorchvideo.transforms
import torchvision
import load_data
from transforms import RandomTimeWindow, EventToTimeSurface, EventToDecayingTimeSurface, AddPaddingToSquareVideo, \
    VideoToTensor, TensorToVideo, RescaleTensor, MaxFramesPerTimestep, ReduceNoise, \
    FormatEventsForTesting, EventToFramesTest, AddPaddingToSquareVideoTest, ResizeClipsTest, \
    MaxFramesPerTimestepTest, VideoToTensorTest, RandomShortSideScale, RemoveIsolatedPixels,\
    RemoveIsolatedPixelsTest, TwoCropTransform


def get_frames_and_time_span(training_params):
    fps = training_params["fps"]
    time_span = int(1 / fps * 1000)
    n_frames = int(training_params["video_length_s"] * 1000 / time_span)
    return time_span, n_frames


def train_and_validation_transform(training_params):
    time_span, n_frames = get_frames_and_time_span(training_params)

    event_to_frame = EventToDecayingTimeSurface(width=training_params["event_width"],
                                                height=training_params["event_height"],
                                                time_span_ms=time_span,
                                                polarity=training_params["use_polarity"]) \
        if training_params["decaying_time_surface"] else \
        EventToTimeSurface(width=training_params["event_width"], height=training_params["event_height"],
                           time_span_ms=time_span,
                           polarity=training_params["use_polarity"])

    transform_function = transf.Compose([RandomTimeWindow(video_length_s=training_params["video_length_s"]),
                                         event_to_frame,
                                         RemoveIsolatedPixels(),
                                         AddPaddingToSquareVideo(target_size=training_params["frames_size"]),
                                         RandomShortSideScale(min_size=training_params["frames_size"],
                                                              max_size=int(training_params["frames_size"] * 1.1)),
                                         MaxFramesPerTimestep(max_timesteps=n_frames),
                                         VideoToTensor(),
                                         RescaleTensor(scale=1 / 255., offset=0),
                                         pytorchvideo.transforms.ApplyTransformToKey(
                                             key="frames",
                                             transform=transf.Compose([
                                                 torchvision.transforms.RandomRotation(degrees=10),
                                                 torchvision.transforms.RandomCrop(training_params["frames_size"]),
                                                 torchvision.transforms.RandomHorizontalFlip(p=0.5)
                                             ])),
                                         # RescaleTensor(scale=255, offset=0),
                                         # TensorToVideo(),
                                         ])
    return transform_function


def test_transform(training_params):
    time_span, n_frames = get_frames_and_time_span(training_params)
    transform_function_test = transf.Compose([
        FormatEventsForTesting(video_length_s=training_params["video_length_s"], window_slide_s=0.5),
        EventToFramesTest(width=training_params["event_width"],
                          height=training_params["event_height"],
                          time_span_ms=time_span,
                          use_polarity=training_params["use_polarity"],
                          use_decaying=training_params["decaying_time_surface"]),
        RemoveIsolatedPixelsTest(),
        AddPaddingToSquareVideoTest(target_size=training_params["frames_size"]),
        ResizeClipsTest(size=training_params["frames_size"]),
        MaxFramesPerTimestepTest(max_timesteps=n_frames),
        VideoToTensorTest(),
        RescaleTensor(scale=1 / 255., offset=0),

    ])
    return transform_function_test


def get_training_data(training_params, data_location, dataset_dir, only_items=False, contrastive_learning=False):
    train_file = "{}/train.txt".format(dataset_dir)
    transform_function = train_and_validation_transform(training_params=training_params)
    if contrastive_learning:
        transform_function = TwoCropTransform(transform_function)
    train = load_data.DAVISHandsDataset(data_location=data_location,
                                        split_specification_file=train_file,
                                        transform=transform_function,
                                        only_items_labels=only_items)
    data_loader_params = training_params.get("data_loader")
    data_loader_train = DataLoader(train, batch_size=data_loader_params.get("batch_size"),
                                   shuffle=True,
                                   num_workers=data_loader_params.get("num_workers"),
                                   pin_memory=False)
    return data_loader_train


def get_validation_data(training_params, data_location, dataset_dir, only_items=False, contrastive_learning=False):
    val_file = "{}/validation.txt".format(dataset_dir)
    transform_function = train_and_validation_transform(training_params=training_params)
    if contrastive_learning:
        transform_function = TwoCropTransform(transform_function)
    val = load_data.DAVISHandsDataset(data_location=data_location,
                                      split_specification_file=val_file,
                                      transform=transform_function,
                                      only_items_labels=only_items)
    data_loader_params = training_params.get("data_loader")
    data_loader_val = DataLoader(val,
                                 batch_size=data_loader_params.get("batch_size"),
                                 num_workers=data_loader_params.get("num_workers"),
                                 pin_memory=False)
    return data_loader_val


def get_test_data(training_params, data_location, dataset_dir, only_items=False):
    test_file = "{}/test.txt".format(dataset_dir)
    transform_function = test_transform(training_params=training_params)

    test = load_data.DAVISHandsDataset(data_location=data_location,
                                       split_specification_file=test_file,
                                       transform=transform_function,
                                       only_items_labels=only_items)

    data_loader_params = training_params.get("data_loader")
    data_loader_test = DataLoader(test, batch_size=1,
                                  num_workers=data_loader_params.get("num_workers"),
                                  pin_memory=False)
    return data_loader_test
