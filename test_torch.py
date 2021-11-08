import os
import numpy as np
import torch
from barbar import Bar
import test_utils as utils
import matplotlib.pyplot as plt
import torch.nn.functional as F


def test_model(model, dataloader, loss, device):
    model.eval()
    losses = []
    accuracies = []
    label_and_preds = []
    errors = []
    prediction_values = []
    for batch in Bar(dataloader):
        x, y = batch
        x_frames = x["frames"]
        x_frames = x_frames.permute(0, 2, 1, 3, 4, 5)
        _, batch_size, channels, timesteps, height, width = x_frames.shape
        x_frames = torch.reshape(x_frames, (-1, channels, timesteps, height, width))

        with torch.no_grad():
            y_hat = model(x_frames.to(device))
            y_hat = torch.mean(y_hat, dim=0, keepdim=True)
        J = loss(y_hat, y.to(device))
        losses.append(J.item())
        predicted_label = y_hat.detach().argmax(dim=1).cpu()
        is_correct = y.eq(predicted_label)
        prediction_values_example = F.softmax(y_hat.detach(), dim=1).cpu().numpy()[0]
        if not is_correct:
            errors.append((x["events_id"], y.numpy()[0],
                          predicted_label.numpy()[0], prediction_values_example))
        label_and_preds.append((y.numpy()[0], predicted_label.numpy()[0]))
        prediction_values.append(prediction_values_example)
        accuracies.append(is_correct.cpu().float().mean())

    losses = float(torch.tensor(losses).mean().numpy())
    accuracy = float(torch.tensor(accuracies).mean().numpy())
    prediction_values = np.array(prediction_values)
    label_and_preds = np.array(label_and_preds)
    print("Test results -- test_loss: {:.2f}  -- test_accuracy: {:.2f}".format(losses, accuracy))
    return accuracy, label_and_preds, errors, prediction_values


def evaluation_metrics_model(model, dataloader, loss, device, base_dir, last_phase, n_frames, labels, model_name):

    accuracy, label_and_preds, errors, prediction_values = test_model(model, dataloader, loss, device)

    os.makedirs("{}/metrics_{}".format(base_dir, last_phase), exist_ok=True)
    utils.save_computation_test_metrics("{}/metrics_{}".format(base_dir, last_phase),
                                        n_frames, accuracy,
                                        label_and_preds, errors, prediction_values)
    fig_size = plt.rcParams["figure.figsize"]
    fig_size[0] = 18
    fig_size[1] = 12
    plt.rcParams["figure.figsize"] = fig_size

    matrix = utils.plot_confusion_matrix(label_and_preds[:, 0], label_and_preds[:, 1],
                                         classes=labels,
                                         title="{} - Step {}".format(model_name, last_phase),
                                         normalize=True,
                                         show_threshold=0.03)
    plt.show()
    fig = matrix.get_figure()
    utils.save_figure(fig, "{}/metrics_{}".format(base_dir, last_phase),
                      "{} - Step {}.png".format(model_name, last_phase))
    eval_report = utils.create_evaluation_report(label_and_preds, labels)
    utils.save_metrics(eval_report, "{}/metrics_{}".format(base_dir, last_phase),
                       "{} - Step {}.csv".format(model_name, last_phase))
    # print(errors)
