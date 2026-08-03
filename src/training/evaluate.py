import torch
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, confusion_matrix
from src.training.utils import plot_confusion_matrix
from src.training.model import Backbone, NearestClassMean
from src.training.dataset import FewShotSampler, MultiChannelCSVDataset
from src.training.constants import GESTURE_CLASSES, POSE_CLASSES


def evaluate(model: torch.nn.Module, val_loader: DataLoader, device: str):
    """Evaluate any module with a dataloader."""
    model.eval()
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)
            
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    accuracy = correct / total
    f1_per_class = list(f1_score(all_labels, all_preds, average=None))  # array of F1 for each class
    
    return accuracy, f1_per_class

def confusion_mat(model: torch.nn.Module, val_loader: DataLoader, device: str, gesture: bool):
    """Compute the confusion matrix of the samples from a data loader."""
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)

            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    cm = confusion_matrix(all_labels, all_preds)
    # Change the list below if using the gesture dataset
    if gesture:
        class_names = GESTURE_CLASSES
    else:
        class_names = POSE_CLASSES
    return plot_confusion_matrix(cm, class_names)
    

def evaluate_N_shots(
    backbone: Backbone,
    N_shot: int, # the number of samples used to compute the prototypes, if 0, the whole dataset is used
    train_ds: MultiChannelCSVDataset,
    test_ds: MultiChannelCSVDataset,
    classes_to_include: tuple[int],
    n_class: int,
    device: str,
    dist_name: str,
    batch_size: int,
    prototype_size: int,
    accuracy_dict: dict,
    f1_dict: dict,
    exclusion: bool
    ):
    """Evaluate a backbone by building a NCM and training it with a given number of shot"""
    if N_shot:
        train_fsl_loader = DataLoader(train_ds, batch_sampler=FewShotSampler(train_ds.labels, N_shot, classes_to_include))
    else:
        train_fsl_loader = DataLoader(train_ds, batch_size)
    ncm = NearestClassMean(
        backbone,
        prototype_size,
        dist_name,
        n_class
    ).to(device)
    ncm.train_(train_fsl_loader)
    acc, f1_scores = evaluate(ncm, DataLoader(test_ds, batch_size), device)
    accuracy_dict[N_shot] = acc
    f1_dict[N_shot] = f1_scores
    print(f"{N_shot} shots => {(acc*100):.2f} % of accuracy across {'the included' if exclusion else 'all'} classes.")
    
    return ncm