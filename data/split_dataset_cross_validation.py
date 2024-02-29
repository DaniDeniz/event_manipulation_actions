import os
import argparse


def __get_kfold_id(k_id: int):
    return "kfold{}".format(k_id + 1)


def split_dataset_cross_validation(dataset_dir: str, val_prop: float = 0.2, k: int = 4, random_seed: int = 1234):
    import random
    from sklearn.model_selection import KFold
    dest_dir = "{}_folds".format(dataset_dir)

    for i in range(k):
        kfold_id = __get_kfold_id(i)
        with open(os.path.join(dest_dir, kfold_id, "train.txt"), "w") as f_out:
            pass

        with open(os.path.join(dest_dir, kfold_id, "validation.txt"), "w") as f_out:
            pass

        with open(os.path.join(dest_dir, kfold_id, "test.txt"), "w") as f_out:
            pass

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
                kfold_id = __get_kfold_id(i)
                os.makedirs(os.path.join(dest_dir, kfold_id), exist_ok=True)

                segment_train = [segments_list[i] for i in indexes_train]
                k_fold_train_segments = [f"{segment[0]}/{segment[1]}/{segment[2]}" for segment in segment_train]

                segment_validation = [segments_list[i] for i in indexes_validation]
                k_fold_validation_segments = [f"{segment[0]}/{segment[1]}/{segment[2]}"
                                              for segment in segment_validation]

                segment_test = [segments_list[i] for i in indexes_test]
                k_fold_test_segments = [f"{segment[0]}/{segment[1]}/{segment[2]}" for segment in segment_test]

                with open(os.path.join(dest_dir, kfold_id, "train.txt"), "a") as f_out:
                    for s in k_fold_train_segments:
                        f_out.write(f"{s}\n")

                with open(os.path.join(dest_dir, kfold_id, "validation.txt"), "a") as f_out:
                    for s in k_fold_validation_segments:
                        f_out.write(f"{s}\n")

                with open(os.path.join(dest_dir, kfold_id, "test.txt"), "a") as f_out:
                    for s in k_fold_test_segments:
                        f_out.write(f"{s}\n")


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
