import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from src.training.dataset import MultiChannelCSVDataset
from src.training.model import PoseModel
from src.training.utils import TrainingStats
from src.training.constants import *
from src.training.evaluate import evaluate
import time

def pretrain(
    posemodel: PoseModel,
    num_epochs: int,
    patience: int,
    optimizer_name: str,
    lr: float,
    batch_size: int,
    verbose: bool,
    train_ds: MultiChannelCSVDataset,
    val_ds: MultiChannelCSVDataset,
    stats: TrainingStats,
) -> PoseModel:
    
    """
    Perform pretraining of the posemodel.
    
    This function trains the posemodel with the tradition classifyin algorithm, using cross-entropy loss.
    The training history is saved in the pretrain entry of the stats object.

    The best found model is saved under stats.path, it is not reloaded at the end of the function.
    """

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    # Optimizer and Loss Function
    criterion = nn.CrossEntropyLoss()

    if optimizer_name == "Adam":
        optimizer = optim.Adam(posemodel.parameters(), lr=lr)
    else:
        optimizer = optim.SGD(posemodel.parameters(), lr=lr)
    scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.3, patience=10)

    stats.pretrain.add(None, evaluate(posemodel, val_loader, stats.device)[0], evaluate(posemodel, train_loader, stats.device)[0])
    if verbose:
        print(f"Epoch  0/{num_epochs}, Train Acc: {stats.pretrain.train_acc[0]:.4f}, Val Acc: {stats.pretrain.val_acc[0]:.4f}")
    best_val_acc = stats.pretrain.val_acc[0]
    best_epoch = 0

    for epoch in range(1, num_epochs+1):
        T0 = time.time()
        posemodel.train()
        running_loss = 0.0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(stats.device), labels.to(stats.device)
            optimizer.zero_grad()
            outputs = posemodel(inputs)
            loss: torch.Tensor = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        running_loss /= len(train_loader)

        train_acc = evaluate(posemodel, train_loader, stats.device)[0]
        val_acc = evaluate(posemodel, val_loader, stats.device)[0]
        scheduler.step(val_acc)
        dur = time.time() - T0
        if verbose:
            print(f"Epoch {str(epoch):>2}/{num_epochs}, Loss: {running_loss:.4f}, Train Acc: {train_acc:.4f}, Val Acc: {val_acc:.4f}, Epoch Duration: {dur:.2f} s, Learning Rate: {scheduler.get_last_lr()[-1]:.6f}")
        stats.pretrain.add(running_loss, val_acc, train_acc) 

        # Save the best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            posemodel.save(stats.path)

        if epoch - best_epoch > patience:
            break

    if verbose:
        print(f"Best Validation Accuracy: {best_val_acc:.4f}")

    return posemodel
