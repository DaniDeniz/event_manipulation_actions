from barbar import Bar
import torch
from callbacks_torch import CallbacksManager


def fit(epochs, model, data_loader_train, data_loader_val, optimizer, loss, device, list_of_callbacks=None):
    c_manager = CallbacksManager(list_of_callbacks)

    for epoch in range(epochs):
        logs = {}
        train_loss, train_accuracy = train_step(model, data_loader_train, epoch, loss, optimizer, device)
        logs.update({"train_loss": train_loss,
                    "train_accuracy": train_accuracy})
        val_loss, val_accuracy = eval_step(model, data_loader_val, loss, device)
        logs.update({"val_loss": val_loss,
                     "val_accuracy": val_accuracy})
        c_manager.on_epoch_end(epoch=epoch, logs=logs)


def train_step(model, dataloader, epoch, loss, optimizer, device):
    losses = []
    accuracies = []
    model.train()
    for batch in Bar(dataloader):
        x, y = batch
        x = x["frames"].to(device)
        y_hat = model(x)

        J = loss(y_hat, y.to(device))
        model.zero_grad()

        J.backward()
        optimizer.step()
        losses.append(J.item())
        accuracies.append(y.eq(y_hat.detach().argmax(dim=1).cpu()).float().mean())
    losses = torch.tensor(losses).mean()
    accuracies = torch.tensor(accuracies).mean()
    print("Epoch {:03d} -- train_loss: {:.2f}  -- train_accuracy: {:.2f}".format(epoch + 1,
                                                                                 losses,
                                                                                 accuracies),
          end=" -- ")
    return losses, accuracies


def eval_step(model, dataloader, loss, device):
    losses = []
    accuracies = []
    model.eval()
    for batch in dataloader:
        x, y = batch
        x = x["frames"].to(device)
        with torch.no_grad():
            y_hat = model(x)

        J = loss(y_hat, y.to(device))
        losses.append(J.item())
        accuracies.append(y.eq(y_hat.detach().argmax(dim=1).cpu()).float().mean())
    losses = torch.tensor(losses).mean()
    accuracies = torch.tensor(accuracies).mean()
    print("val_loss: {:.2f}  -- val_accuracy: {:.2f}".format(losses,
                                                             accuracies))
    return losses, accuracies

