from typing import Mapping
import pandas as pd
import os
from collections import defaultdict
import torch


def compare_models_results(trained_models_dir):
    accuracy_six_classes = defaultdict(list)
    accuracy_thirty_classes = defaultdict(list)

    tau = int(trained_models_dir.split('/')[-1].split('_')[3][3:])
    for trained_model_dir in os.listdir(trained_models_dir):
        if not os.path.isdir(os.path.join(trained_models_dir, trained_model_dir)):
            continue
        subject = trained_model_dir.split('_')[0]
        model = trained_model_dir.split('_')[1]
        metrics_1 = pd.read_csv(os.path.join(trained_models_dir, trained_model_dir,
                                             "metrics_1", "{} - Step 1.csv".format(model)), index_col=0)
        metrics_3 = pd.read_csv(os.path.join(trained_models_dir, trained_model_dir,
                                             "metrics_3", "{} - Step 3.csv".format(model)), index_col=0)

        accuracy_1 = metrics_1["f1-score"]["accuracy"]
        accuracy_3 = metrics_3["f1-score"]["accuracy"]
        accuracy_six_classes["Subject"].append(subject)
        accuracy_six_classes["Model"].append(model)
        accuracy_six_classes["Accuracy"].append(accuracy_1)
        
        accuracy_thirty_classes["Subject"].append(subject)
        accuracy_thirty_classes["Model"].append(model)
        accuracy_thirty_classes["Accuracy"].append(accuracy_3)
    
    accuracy_six_classes = pd.DataFrame(accuracy_six_classes)
    accuracy_six_classes.sort_values(by=["Subject", "Model"], inplace=True)
    accuracy_six_classes.to_csv(os.path.join(trained_models_dir, "accuracy_six_classes_tau{}.csv".format(tau)))
    accuracy_thirty_classes = pd.DataFrame(accuracy_thirty_classes)
    accuracy_thirty_classes.sort_values(by=["Subject", "Model"], inplace=True)
    accuracy_thirty_classes.to_csv(os.path.join(trained_models_dir, "accuracy_thirty_classes_tau{}.csv".format(tau)))
    
    with pd.ExcelWriter(os.path.join(trained_models_dir, "metrics_tau{}.xlsx".format(tau))) as writer:
        accuracy_six_classes.to_excel(writer, sheet_name="Six_classes", engine='xlsxwriter')
        accuracy_thirty_classes.to_excel(writer, sheet_name="Thirty_classes", engine='xlsxwriter')
        

def model_to_onnx(model, dest="EventClassifier.onnx"):
    model.eval()
    model.to("cpu")

    # Let's create a dummy input tensor
    dummy_input = torch.randn(1, 3, 60, 144, 144, requires_grad=True)

    # Export the model
    torch.onnx.export(model,  # model being run
                      dummy_input,  # model input (or a tuple for multiple inputs)
                      dest,  # where to save the model
                      export_params=True,  # store the trained parameter weights inside the model file
                      opset_version=11,  # the ONNX version to export the model to
                      do_constant_folding=True,  # whether to execute constant folding for optimization
                      input_names=['input_surface'],  # the model's input names
                      output_names=['logits'],  # the model's output names
                      dynamic_axes={'input_surface': {0: 'batch_size'},  # variable length axes
                                    'logits': {0: 'batch_size'}})
    print(" ")
    print('Model has been converted to ONNX')


if __name__ == '__main__':
    compare_models_results("trained_models/Ablation_Val_3_tau33_decay_polarity_i_r_vanilla_b")
