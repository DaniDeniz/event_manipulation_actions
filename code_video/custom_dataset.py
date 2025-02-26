from torch.utils.data import DataLoader
from torchvision import transforms as transf
import pytorchvideo.transforms
import torchvision
import load_data
from transforms import RandomFrameWindow, RandomFrameWindowTest, AddPaddingToSquareVideo, \
    VideoToTensor, RescaleTensor, TwoCropTransform, ResizeToSquare, CropToSquareVideo


def get_frames_and_time_span(training_params):
    fps = training_params["fps"]
    time_span = int(1 / fps * 1000)
    n_frames = int(training_params["video_length_s"] * 1000 / time_span)
    return time_span, n_frames


def train_and_validation_transform(training_params):
    transform_function = transf.Compose([
        RandomFrameWindow(video_length_s=training_params["video_length_s"], fps=training_params["fps"]),
        # AddPaddingToSquareVideo(target_size=training_params["frames_size"]),
        CropToSquareVideo(),
        ResizeToSquare(target_size=training_params["frames_size"]),                     
        VideoToTensor(),
        RescaleTensor(scale=1 / 255., offset=0),
        pytorchvideo.transforms.ApplyTransformToKey(
            key="frames",
            transform=transf.Compose([
                torchvision.transforms.RandomRotation(degrees=10),
                torchvision.transforms.RandomHorizontalFlip(p=0.5)
            ])),
    ])
    return transform_function

def test_transform(training_params):
    transform_function_test = transf.Compose([
        RandomFrameWindowTest(video_length_s=training_params["video_length_s"], fps=training_params["fps"]),
        # AddPaddingToSquareVideo(target_size=training_params["frames_size"]),
        CropToSquareVideo(),
        ResizeToSquare(target_size=training_params["frames_size"]),   
        VideoToTensor(),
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
                                   pin_memory=True)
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
                                 pin_memory=True)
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
                                  pin_memory=True)

    return data_loader_test
