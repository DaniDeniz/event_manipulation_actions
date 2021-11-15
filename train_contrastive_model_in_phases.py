import os
import custom_dataset
import train_contrastive_utils
import load_data
import torch.nn as nn


def train_phase_1(model, base_model_dir, model_name, training_params, dataset_dir):
    phase_id = 1
    if os.path.isdir(os.path.join(base_model_dir, "weights_{}".format(phase_id))):
        return True

    # Pretrain the network in identifying only the items
    data_loader_train = custom_dataset.get_training_data(training_params, dataset_dir, only_items=True,
                                                         contrastive_learning=True)
    data_loader_val = custom_dataset.get_validation_data(training_params, dataset_dir, only_items=True,
                                                         contrastive_learning=True)
    train_contrastive_utils.common_training(model, data_loader_train, data_loader_val, base_model_dir,
                                            model_name=model_name,
                                            training_params=training_params, phase=phase_id)
    train_contrastive_utils.close_phase_x(base_model_dir, phase_id=phase_id)


def train_phase_2(base_model_dir, model_name, training_params, dataset_dir):
    phase_id = 2
    if os.path.isdir(os.path.join(base_model_dir, "weights_{}".format(phase_id))):
        return True
    model = train_contrastive_utils.get_trained_model(base_model_dir, "weights_{}".format(phase_id - 1))

    model.transfer_learning(num_classes=30)

    # Transfer Learning using the 30 classes using the pretrained model on the items as the basis
    data_loader_train = custom_dataset.get_training_data(training_params, dataset_dir, only_items=False,
                                                         contrastive_learning=True)
    data_loader_val = custom_dataset.get_validation_data(training_params, dataset_dir, only_items=False,
                                                         contrastive_learning=True)
    train_contrastive_utils.common_training(model, data_loader_train, data_loader_val, base_model_dir,
                                            model_name=model_name,
                                            training_params=training_params, phase=phase_id)
    train_contrastive_utils.close_phase_x(base_model_dir, phase_id=phase_id)


def train_phase_3(base_model_dir, model_name, training_params, dataset_dir):
    phase_id = 3
    if os.path.isdir(os.path.join(base_model_dir, "weights_{}".format(phase_id))):
        return True
    model = train_contrastive_utils.get_trained_model(base_model_dir, "weights_{}".format(phase_id - 1))

    model.fine_tuning()

    # Finetuning all the model layers
    data_loader_train = custom_dataset.get_training_data(training_params, dataset_dir, only_items=False,
                                                         contrastive_learning=True)
    data_loader_val = custom_dataset.get_validation_data(training_params, dataset_dir, only_items=False,
                                                         contrastive_learning=True)
    train_contrastive_utils.common_training(model, data_loader_train, data_loader_val, base_model_dir,
                                            model_name=model_name,
                                            training_params=training_params, phase=phase_id)
    train_contrastive_utils.close_phase_x(base_model_dir, phase_id=phase_id)


def test_phase_1(base_model_dir, model_name, training_params, dataset_dir):
    phase_id = 1
    model = train_contrastive_utils.get_trained_model(base_model_dir, "weights_{}".format(phase_id))
    data_loader_test = custom_dataset.get_test_data(training_params, dataset_dir, only_items=True)
    train_contrastive_utils.common_test(model, data_loader_test, base_model_dir,
                            model_name, training_params,
                            load_data.get_labels_items(), phase_id=phase_id)


def test_phase_2(base_model_dir, model_name, training_params, dataset_dir):
    phase_id = 2
    model = train_contrastive_utils.get_trained_model(base_model_dir, "weights_{}".format(phase_id))
    data_loader_test = custom_dataset.get_test_data(training_params, dataset_dir, only_items=False)
    train_contrastive_utils.common_test(model, data_loader_test, base_model_dir,
                            model_name, training_params,
                            load_data.get_labels(), phase_id=phase_id)


def test_phase_3(base_model_dir, model_name, training_params, dataset_dir):
    phase_id = 3
    model = train_contrastive_utils.get_trained_model(base_model_dir, "weights_{}".format(phase_id))
    data_loader_test = custom_dataset.get_test_data(training_params, dataset_dir, only_items=False)
    train_contrastive_utils.common_test(model, data_loader_test, base_model_dir,
                            model_name, training_params,
                            load_data.get_labels(), phase_id=phase_id)


def train(model, base_model_dir, model_name, training_params, dataset_dir):
    model.classifier = nn.Identity()
    train_phase_1(model, base_model_dir, model_name, training_params, dataset_dir)
    del model
    train_phase_2(base_model_dir, model_name, training_params, dataset_dir)
    train_phase_3(base_model_dir, model_name, training_params, dataset_dir)
    test_phase_1(base_model_dir, model_name, training_params, dataset_dir)
    test_phase_2(base_model_dir, model_name, training_params, dataset_dir)
    test_phase_3(base_model_dir, model_name, training_params, dataset_dir)
