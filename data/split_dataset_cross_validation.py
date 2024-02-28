import os
import shutil
import argparse


def split_dataset_cross_validation(dataset_dir: str, val_prop: float = 0.2, k: int = 4, random_seed: int = 1234):
    import random
    from sklearn.model_selection import KFold
    dest_dir = "{}_folds".format(dataset_dir)
    for item in os.listdir(dataset_dir):
        for actions in os.listdir(os.path.join(dataset_dir, item)):
            segments_list = []
            for individual_segment in os.listdir(os.path.join(dataset_dir, item, actions)):
                segments_list.append((item, actions, individual_segment))

            k_fold = KFold(n_splits=k, shuffle=True, random_state=random_seed)

            for i, (indexes_train, indexes_test) in enumerate(k_fold.split(segments_list)):
                random.shuffle(indexes_train)
                idx_val = int(len(indexes_train) * val_prop)
                indexes_validation = indexes_train[-idx_val:]
                indexes_train = indexes_train[:-idx_val]

                os.makedirs(os.path.join(dest_dir, "kfold_{}".format(i+1), "train", item, actions), exist_ok=True)
                os.makedirs(os.path.join(dest_dir, "kfold_{}".format(i+1), "validation", item, actions), exist_ok=True)
                os.makedirs(os.path.join(dest_dir, "kfold_{}".format(i+1), "test", item, actions), exist_ok=True)

                segment_train = [segments_list[i] for i in indexes_train]
                [shutil.copy(os.path.join(dataset_dir, segment[0], segment[1], segment[2]),
                             os.path.join(dest_dir, "kfold_{}".format(i+1), "train", segment[0], segment[1], segment[2]))
                 for segment in segment_train]

                segment_validation = [segments_list[i] for i in indexes_validation]
                [shutil.copy(os.path.join(dataset_dir, segment[0], segment[1], segment[2]),
                             os.path.join(dest_dir, "kfold_{}".format(i+1), "validation", segment[0], segment[1], segment[2]))
                 for segment in segment_validation]

                segment_test = [segments_list[i] for i in indexes_test]
                [shutil.copy(os.path.join(dataset_dir, segment[0], segment[1], segment[2]),
                             os.path.join(dest_dir, "kfold_{}".format(i+1), "test", segment[0], segment[1], segment[2]))
                 for segment in segment_test]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        prog='Create folds for events dataset',
        description='Create folds for events dataset')

    parser.add_argument("--dataset_path", help="Path to dataset to generate folds", required=True)
    parser.add_argument("--k", type=int, help="Number of folds", required=True)
    parser.add_argument("--validation_proportion", default=0.2, type=float,
                        help="Prop of validation samples to extract from the train samples")
    parser.add_argument("--random_seed", type=int, help="Random seed for generating the folds", default=1234)

    args = parser.parse_args()
    split_dataset_cross_validation(args.dataset_path, k=args.k, val_prop=args.validation_proportion,
                                   random_seed=args.random_seed)
