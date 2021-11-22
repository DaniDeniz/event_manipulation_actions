import os
import torch
from torch import optim
import torch.nn as nn
import torch.backends.cudnn
import train_contrastive_torch
import custom_dataset
import test_torch
from callbacks_torch import ModelCheckpoint, ReduceLROnPlateau
from losses import SupConLoss


def common_training(model, data_loader_train, data_loader_val, base_model_dir, model_name, training_params, phase):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    model.to(device)
    optimizer = optim.SGD(model.parameters(),
                          lr=float(training_params["learning_rate"]),
                          momentum=0.9,
                          weight_decay=1e-4)
    loss = SupConLoss(temperature=0.1, base_temperature=0.1)

    model_checkpoint = ModelCheckpoint(model, "{}/weights_{}".format(base_model_dir, phase),
                                       model_name, monitor="val_loss")
    reduce_lr = ReduceLROnPlateau(optimizer, factor=0.2, patience=training_params["patience"])
    train_contrastive_torch.fit(epochs=training_params["epochs"][phase - 1], model=model,
                    data_loader_train=data_loader_train,
                    data_loader_val=data_loader_val,
                    optimizer=optimizer,
                    loss=loss,
                    device=device,
                    list_of_callbacks=[model_checkpoint, reduce_lr])


def common_test(model, data_loader_test, base_model_dir, model_name, training_params, labels, phase_id):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loss = SupConLoss()
    time_span, n_frames = custom_dataset.get_frames_and_time_span(training_params)
    test_torch.evaluation_metrics_model(model, dataloader=data_loader_test, loss=loss, device=device,
                                        base_dir=base_model_dir, last_phase=phase_id, n_frames=n_frames,
                                        labels=labels, model_name=model_name)


def close_phase_x(model_path, phase_id):
    weights_dir = "weights_{}".format(phase_id)
    weights_dir = os.path.join(model_path, weights_dir)
    models_list = [model_name for model_name in os.listdir(weights_dir)]
    models_list.sort()
    for m in models_list[0:-1]:
        os.remove("{}/{}".format(weights_dir, m))


def get_trained_model(model_path, weights_path):
    weights_dir = os.path.join(model_path, weights_path)
    models_list = [model_name for model_name in os.listdir(weights_dir)]
    return torch.load(os.path.join(model_path, weights_path, models_list[0]))