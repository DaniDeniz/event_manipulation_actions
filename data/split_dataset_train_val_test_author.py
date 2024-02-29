import os
import argparse
import logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def split_dataset_train_val_test_author(dataset_path, train_prop=0.85, author="s1", random_seed: int = 1234):
    import random
    import math
    random.seed(random_seed)
    folder_name = os.path.basename(dataset_path)
    new_folder_name = "{}_{}".format(author, folder_name)
    dest_dir = os.path.join(os.path.dirname(dataset_path), new_folder_name)
    os.makedirs(dest_dir, exist_ok=True)
    train_segments = []
    validation_segments = []
    test_segments = []

    for item in os.listdir(dataset_path):
        for actions in os.listdir(os.path.join(dataset_path, item)):
            segments_list = []
            for individual_segment in os.listdir(os.path.join(dataset_path, item, actions)):
                segments_list.append((item, actions, individual_segment))
            test_list = [s for s in segments_list if author in s[-1]]
            train_val_list = [s for s in segments_list if author not in s[-1]]
            random.shuffle(train_val_list)
            train_val_list_len = len(train_val_list)

            train_segments.extend([f"{segment[0]}/{segment[1]}/{segment[2]}"
                                   for segment in train_val_list[:math.floor(train_val_list_len*train_prop)]])

            validation_segments.extend([f"{segment[0]}/{segment[1]}/{segment[2]}"
                                        for segment in train_val_list[math.floor(train_val_list_len * train_prop):]])

            test_segments.extend([f"{segment[0]}/{segment[1]}/{segment[2]}" for segment in test_list])

    with open(os.path.join(dest_dir, "train.txt"), "w") as f_out:
        for s in train_segments:
            f_out.write(f"{s}\n")

    with open(os.path.join(dest_dir, "validation.txt"), "w") as f_out:
        for s in validation_segments:
            f_out.write(f"{s}\n")

    with open(os.path.join(dest_dir, "test.txt"), "w") as f_out:
        for s in test_segments:
            f_out.write(f"{s}\n")


def split_dataset_by_subjects(dataset_path, subjects: list, train_prop: float = 0.85, random_seed: int = 1234):
    for s in subjects:
        logger.info("Splitting dataset for subject {}".format(s))
        split_dataset_train_val_test_author(dataset_path, author=s, train_prop=train_prop, random_seed=random_seed)
        logger.info("Splitting dataset for subject {} done".format(s))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        prog='Create dataset for individual subjects',
        description='Create dataset for individual subjects, leaving them only for testing')

    parser.add_argument("--dataset_path", help="Path to event dataset", required=True)
    parser.add_argument("--subjects", help="List of subjects, provide them separated with spaces",
                        nargs="+", required=True)
    parser.add_argument("--train_prop", type=float, help="Prop of train samples with respect to validation",
                        default=0.85)
    parser.add_argument("--random_seed", type=int, help="Random seed for generating the subsets", default=1234)

    args = parser.parse_args()

    split_dataset_by_subjects(args.dataset_path,
                              subjects=args.subjects,
                              train_prop=args.train_prop,
                              random_seed=args.random_seed)
