import os
import pickle
import math
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report
from matplotlib import pyplot as plt


def save_object(object_, name: str):
    """
    Write object in secondary memory
    :param object_: Python variable
    :param name: filename
    :return:
    """
    file_pi = open(name + '.obj', 'wb')
    pickle.dump(object_, file_pi)


def read_object(name: str):
    """
    Read object from secondary memory
    :param name: filename
    :return: Python variable read
    """
    file_pi = open(name + '.obj', 'rb')
    return pickle.load(file_pi)


def __fix_used_labels(label_and_pred, labels):
    labels_changed = {val: key for (key, val) in labels.items()}
    wanted_keys = list(np.unique(label_and_pred))
    used_labels = dict((k, labels_changed[k]) for k in wanted_keys if k in labels_changed)
    classes = {val: key for (key, val) in used_labels.items()}
    return classes


def save_computation_test_metrics(save_dir, step, accuracy, label_and_preds, errors, prediction_values):
    create_directory(save_dir)
    save_object(accuracy, os.path.join(save_dir, "accuracy-full-videos-STEP-" + str(step)))
    save_object(label_and_preds, os.path.join(save_dir, "labelAndPreds-" + str(step)))
    save_object(errors, os.path.join(save_dir, "errors-" + str(step)))
    save_object(prediction_values, os.path.join(save_dir, "prediction_values-" + str(step)))


def save_metrics(pandas_object, save_dir, name):
    create_directory(save_dir)
    pandas_object.to_csv(os.path.join(save_dir, name))


def save_figure(figure, save_dir, name):
    create_directory(save_dir)
    figure.savefig(os.path.join(save_dir, name))


def create_directory(dir_name):
    if not os.path.isdir(dir_name):
        os.makedirs(dir_name, exist_ok=True)


def create_evaluation_report(label_and_pred, classes):

    classes = __fix_used_labels(label_and_pred, classes)

    dict_report = classification_report(label_and_pred[:, 0], label_and_pred[:, 1],
                                        target_names=list(classes.keys()),
                                        output_dict=True)
    report = pd.DataFrame.from_dict(dict_report).T
    return report


def plot_confusion_matrix(y_true, y_pred, classes,
                          normalize=True,
                          title=None,
                          cmap="viridis",
                          show_threshold=0):
    """
    This function prints and plots the confusion matrix.
    Normalization can be applied by setting `normalize=True`.
    """

    classes = __fix_used_labels(np.concatenate((y_true, y_pred)), classes)
    if not title:
        if normalize:
            title = 'Normalized confusion matrix'
        else:
            title = 'Confusion matrix, without normalization'

    # Compute confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        print("Normalized confusion matrix")
    else:
        print('Confusion matrix, without normalization')
    cm = cm.T
    fig, ax = plt.subplots()
    im = ax.imshow(cm, interpolation='nearest', cmap=cmap)
    ax.figure.colorbar(im, ax=ax)
    # We want to show all ticks...
    ax.set(xticks=np.arange(cm.shape[1]),
           yticks=np.arange(cm.shape[0]),
           # ... and label them with the respective list entries
           xticklabels=list(classes.keys()), yticklabels=list(classes.keys()),
           title=title,
           ylabel='Predicted label',
           xlabel='True label')

    # Rotate the tick labels and set their alignment.
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right",
             rotation_mode="anchor")

    if cmap == "viridis":
        color_down = "black"
        color_up = "white"
    else:
        color_down = "white"
        color_up = "black"

    # Loop over data dimensions and create text annotations.
    fmt = '.2f' if normalize else 'd'
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            cell_text = format(cm[i, j], fmt) if cm[i, j] > show_threshold else ""
            ax.text(j, i, cell_text,
                    ha="center", va="center",
                    color=color_down if cm[i, j] > thresh else color_up)
    fig.tight_layout()
    return ax