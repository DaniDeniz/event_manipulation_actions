import copy
import os
import random
import numpy as np
import yaml
import train_model_in_phases
import custom_dataset
import argparse
import load_data
import torch

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "caching_allocator"

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed) 
    # torch.backends.cudnn.deterministic = True # only for inference

def train_model(data_location, dataset_dir, dataset_idx, training_params, config_file):
    time_span, n_frames = custom_dataset.get_frames_and_time_span(training_params)

    models_list_names = config_file.get("models")
    in_channels = 3 if training_params["use_polarity"] else 1
    for m_idx, m in enumerate(models_list_names):
        if "mobilenettransformer" in m:
            from mobilenet_transformer_video import MobilenetTransformer
            model = MobilenetTransformer(num_classes=5, d_model=256, num_heads=4, num_layers=1,
                                         use_mask=True, max_features_queue_size=n_frames, dropout=0.25)
        else:
            raise Exception("Model name {} not registered, create a compatible model in models/ first".format(m))
        
        print("\nTotal params: ", sum(p.numel() for p in model.parameters()), flush=True)

        base_model_dir = "/workspace/code_videos/trained_models/{}_{}_{}_{}".format(dataset_dir.split("/")[-1].split("_")[0], m, n_frames, training_params["frames_size"])
        os.makedirs(base_model_dir, exist_ok=True)

        config_file_for_model = copy.deepcopy(config_file)

        config_file_for_model["dataset"] = [config_file_for_model["dataset"][dataset_idx]]
        config_file_for_model["models"] = [config_file_for_model["models"][m_idx]]

        with open(os.path.join(base_model_dir, "config.yaml"), "w") as f_out:
            f_out.write(yaml.dump(config_file_for_model))

        train_model_in_phases.train(model, base_model_dir, m, training_params, data_location, dataset_dir)

        torch.cuda.empty_cache()


def main(config_path: str):
    with open(config_path, 'r') as f:
        config_file = yaml.full_load(f)

    load_data.CONFIG_PATH = config_path

    dataset_dirs = config_file.get("dataset")
    training_params = config_file.get("training_params")
    for dataset_idx, dataset_dir in enumerate(dataset_dirs):
        set_seed(1234)
        train_model(data_location=config_file.get("data_location"),
                    dataset_dir=dataset_dir,
                    dataset_idx=dataset_idx,
                    training_params=training_params,
                    config_file=config_file)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        prog='Video-based manipulation action trainer')

    parser.add_argument("--config_path",
                        default="config.yaml",
                        help="Path to training configuration file (yaml)")

    args = parser.parse_args()
    main(args.config_path)
