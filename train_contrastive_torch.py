from barbar import Bar
import torch
from callbacks_torch import CallbacksManager


def fit(epochs, model, data_loader_train, data_loader_val, optimizer, loss, device, list_of_callbacks=None):
    c_manager = CallbacksManager(list_of_callbacks)

    for epoch in range(epochs):
        logs = {}
        train_loss = train_step(model, data_loader_train, epoch, loss, optimizer, device)
        logs.update({"train_loss": train_loss})
        val_loss = eval_step(model, data_loader_val, loss, device)
        logs.update({"val_loss": val_loss})
        c_manager.on_epoch_end(epoch=epoch, logs=logs)


def train_step(model, dataloader, epoch, loss, optimizer, device):
    losses = []
    model.train()
    for batch in Bar(dataloader):
        x, y = batch
        x = torch.cat([x[0]["frames"], x[1]["frames"]], dim=0)
        x = x.to(device)
        bsz = y.shape[0]
        features = model(x)
        f1, f2 = torch.split(features, [bsz, bsz], dim=0)
        features = torch.cat([f1.unsqueeze(1), f2.unsqueeze(1)], dim=1)
        J = loss(features, y.to(device))

        model.zero_grad()

        J.backward()
        optimizer.step()
        losses.append(J.item())
    losses = torch.tensor(losses).mean()
    print("Epoch {:03d} -- train_loss: {:.2f}".format(epoch + 1, losses),
          end=" -- ")
    return losses


def eval_step(model, dataloader, loss, device):
    losses = []
    model.eval()
    for batch in dataloader:
        x, y = batch
        x = torch.cat([x[0]["frames"], x[1]["frames"]], dim=0)
        x = x.to(device)
        bsz = y.shape[0]
        with torch.no_grad():
            features = model(x)
            f1, f2 = torch.split(features, [bsz, bsz], dim=0)
            features = torch.cat([f1.unsqueeze(1), f2.unsqueeze(1)], dim=1)

        J = loss(features, y.to(device))
        losses.append(J.item())
    losses = torch.tensor(losses).mean()
    print("val_loss: {:.2f}".format(losses))
    return losses

