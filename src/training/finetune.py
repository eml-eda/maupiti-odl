import torch
import os
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from src.training.dataset import MultiChannelCSVDataset, BalancedBatchSampler
from src.training.utils import TrainingStats, TrainingHistory
from src.training.model import Backbone, NearestClassMean
from src.training.constants import *
from src.training.evaluate import evaluate
from src.training.loss import EuclideanPrototypicalLoss, EuclideanTripletLoss, AngularPrototypeLoss, AngularTripletLoss, ManhattanPrototypicalLoss, ManhattanTripletLoss
import time

def finetune(
    backbone: Backbone,
    num_epochs: int,
    patience: int,
    optimizer_name: str,
    lr: float,
    save_dir: Path,
    verbose: bool,
    train_ds: MultiChannelCSVDataset,
    val_ds: MultiChannelCSVDataset,
    stats: TrainingStats,
    loss_name: str,
    margin: int,
    n_query: int,
    n_support: int,
    save_name: str,
    training_history: TrainingHistory
):    
    """
    Finetune the backbone using the given loss, optimizer, distance etc.
    The history is saved in the provided TrainingHistory object.
    """
    
    n_classes = len(stats.classes_to_include)

    os.makedirs(save_dir, exist_ok=True)
    batch_size = n_classes*(n_query + n_support)
    train_loader = DataLoader(train_ds, batch_sampler=BalancedBatchSampler(train_ds.labels, batch_size))
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    # Optimizer and Loss Function
    if loss_name == 'ETL':
        criterion = EuclideanTripletLoss(n_query + n_support, n_classes, margin).to(stats.device)
    elif loss_name == 'EPL':
        criterion = EuclideanPrototypicalLoss(n_support, n_query, n_classes, stats.device)
    elif loss_name == 'ATL':
        criterion = AngularTripletLoss(n_query + n_support, n_classes, margin).to(stats.device)
    elif loss_name == 'APL':
        criterion = AngularPrototypeLoss(n_query, n_support, n_classes, margin, device=stats.device)
    elif loss_name == "MTL":
        criterion = ManhattanTripletLoss(n_query + n_support, n_classes, margin).to(stats.device)
    elif loss_name == "MPL":
        criterion = ManhattanPrototypicalLoss(n_support, n_query, n_classes, stats.device)

    if optimizer_name == "Adam":
        optimizer = optim.Adam(backbone.parameters(), lr=lr)
    else:
        optimizer = optim.SGD(backbone.parameters(), lr=lr)
    scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.3, patience=patience/2)

    ncm = NearestClassMean(backbone, stats.params['model']['prototype_size'], stats.dist_name, len(stats.classes_to_include) + len(stats.classes_to_exclude)).to(stats.device)
    ncm.train_(train_loader)
    training_history.add(None, evaluate(ncm, val_loader, stats.device)[0], evaluate(ncm, train_loader, stats.device)[0])

    if verbose:
        print(f"Epoch  0/{num_epochs}, Train Acc: {training_history.train_acc[0]:.4f}, Val Acc: {training_history.val_acc[0]:.4f}")
    best_val_acc = training_history.val_acc[0]
    best_epoch = 0

    for epoch in range(1, num_epochs+1):
        T0 = time.time()
        backbone.train()
        running_loss = 0.0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(stats.device), labels.to(stats.device)
            optimizer.zero_grad()
            outputs = backbone(inputs)
            loss: torch.Tensor = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        running_loss /= len(train_loader)

        ncm = NearestClassMean(backbone, stats.params['model']['prototype_size'], 'angular' if loss_name.startswith('A') else 'euclidean' if loss_name.startswith('E') else 'manhattan', len(stats.classes_to_include) + len(stats.classes_to_exclude)).to(stats.device)
        ncm.train_(train_loader)
        train_acc, _ = evaluate(ncm, train_loader, stats.device)
        val_acc, _ = evaluate(ncm, val_loader, stats.device)
        scheduler.step(val_acc)

        dur = time.time() - T0
        if verbose:
            print(f"Epoch {str(epoch):>2}/{num_epochs}, Loss: {running_loss:.4f}, Train Acc: {train_acc:.4f}, Val Acc: {val_acc:.4f}, Epoch Duration: {dur:.2f} s, Learning Rate: {scheduler.get_last_lr()[-1]:.6f}")
        training_history.add(running_loss, val_acc, train_acc) 

        # Save the best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            torch.save(backbone.state_dict(), stats.path / save_name)

        if epoch - best_epoch > patience:
            break

    if verbose:
        print(f"Best Validation Accuracy: {best_val_acc:.4f}")

    if best_epoch != 0:
        backbone.load_state_dict(torch.load(stats.path / save_name, weights_only=False))
    return backbone
