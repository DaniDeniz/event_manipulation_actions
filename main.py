import yaml
import train_model_in_phases
import custom_dataset
import argparse


def train_model(dataset_dir, training_params, config_file):
    time_span, n_frames = custom_dataset.get_frames_and_time_span(training_params)

    models_list_names = config_file.get("models")
    in_channels = 3 if training_params["use_polarity"] else 1
    for m in models_list_names:
        if "rgbi3d" in m:
            from models.rgbi3d import RGBI3D
            model = RGBI3D(num_classes=6, in_channels=in_channels)
        elif "s3dg" in m:
            from models.s3dg import S3DG
            model = S3DG(num_classes=6, in_channels=in_channels)
        elif "mobilenetv2" in m:
            from models.mobilenetv2 import MobileNetV2
            model_properties = training_params.get("model_properties")
            width_mult = 1.
            if model_properties is not None:
                width_mult = model_properties.get("width_mult") \
                    if model_properties.get("width_mult") is not None else width_mult
            model = MobileNetV2(num_classes=6, in_channels=in_channels,
                                sample_size=training_params["frames_size"],
                                width_mult=width_mult)
        elif "shufflenet" in m:
            from models.shufflenetv2 import ShuffleNetV2
            model_properties = training_params.get("model_properties")
            width_mult = 1.
            if model_properties is not None:
                width_mult = model_properties.get("width_mult") \
                    if model_properties.get("width_mult") is not None else width_mult
            model = ShuffleNetV2(num_classes=6, in_channels=in_channels,
                                 sample_size=training_params["frames_size"],
                                 width_mult=width_mult)
        elif "mobilenetlstm" in m:
            from models.mobilenet_lstm import MobilenetLSTM
            model = MobilenetLSTM(num_classes=6, hidden_dims=256)
        elif "mobilenettransformer" in m:
            from models.mobilenet_transformer import MobilenetTransformer
            model = MobilenetTransformer(num_classes=6, d_model=256, num_heads=4, num_layers=1,
                                         use_mask=True, max_features_queue_size=n_frames)
        else:
            raise Exception("Model name {} not registered, create a compatible model in models/ first".format(m))

        base_model_dir = "trained_models/{}_{}_{}_{}".format(dataset_dir.split("/")[-1].split("_")[0], m,
                                                             n_frames, training_params["frames_size"])

        train_model_in_phases.train(model, base_model_dir, m, training_params, dataset_dir)


def main(config_path: str):
    with open(config_path, 'r') as f:
        config_file = yaml.full_load(f)

    dataset_dirs = config_file.get("dataset")
    training_params = config_file.get("training_params")
    for dataset_dir in dataset_dirs:
        train_model(dataset_dir, training_params, config_file)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        prog='Event-based manipulation action trainer')

    parser.add_argument("--config_path",
                        default="config.yaml",
                        help="Path to training configuration file (yaml)")

    args = parser.parse_args()
    main(args.config_path)
