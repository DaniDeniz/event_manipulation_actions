import os
import torch
from torch.optim import lr_scheduler


class CallbacksManager:
    def __init__(self, list_of_callbacks=None):
        self.callbacks_list = [] if list_of_callbacks is None else list_of_callbacks

    def on_epoch_end(self, **kwargs):
        [c.on_epoch_end(**kwargs) for c in self.callbacks_list]


class Callback:
    def on_epoch_end(self, *args, **kwargs):
        pass


class ModelCheckpoint(Callback):
    def __init__(self, model, save_dir, model_name, monitor="val_loss"):
        super(ModelCheckpoint, self).__init__()
        self.model = model
        self.monitor = monitor
        self.min_last_value = float('inf')
        self.save_dir = save_dir
        self.model_name = model_name
        if not os.path.isdir(save_dir):
            os.makedirs(save_dir, exist_ok=True)

    def on_epoch_end(self, epoch, logs=None):
        monitor_quality = logs.get(self.monitor)
        if monitor_quality <= self.min_last_value:

            model_save_dest = os.path.join(self.save_dir, "{}_{:03d}_{:.2f}.pt".format(self.model_name,
                                                                                       epoch,
                                                                                       monitor_quality))
            print("\nEpoch {}: {} improved from {:.4f} to {:.4f}. Saving model to {}\n".format(epoch + 1, self.monitor,
                                                                                               self.min_last_value,
                                                                                               monitor_quality,
                                                                                               model_save_dest))
            torch.save(self.model, model_save_dest)
            self.min_last_value = monitor_quality

        else:
            print("\nEpoch {}: {} did not improved from {:.4f}\n".format(epoch + 1, self.monitor,
                                                                         self.min_last_value))


class ReduceLROnPlateau(Callback):
    def __init__(self, optimizer, factor=0.1, patience=5, verbose=True, min_lr=1e-7):
        self.scheduler = lr_scheduler.ReduceLROnPlateau(optimizer,
                                                        factor=factor,
                                                        patience=patience,
                                                        verbose=verbose,
                                                        min_lr=min_lr)

    def on_epoch_end(self, epoch, logs=None):
        val_loss = logs.get("val_loss")
        self.scheduler.step(val_loss)

