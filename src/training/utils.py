from pathlib import Path
from typing import Literal
import random
import json

import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from openTSNE import TSNE
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from scipy.spatial import voronoi_plot_2d, Voronoi
from sklearn.metrics import confusion_matrix
import seaborn as sns
import pandas as pd

from src.training.constants import DENSE_UNITS, N_CLASSES
from src.training.model import NearestClassMean
from src.training.parse_args import classes_to_exclude, device

def binary_search(div, low, high, x):
    if high != low:
        mid = (low + high) // 2
        if x == mid * div:
            return mid
        if x < mid * div:
            return binary_search(div, low, mid, x)
        else:
            return binary_search(div, mid + 1, high, x)
    else:
        return low

def integer_approximation(fractions, scale_bit=16, shift_bit=32):
    scales = {}
    # TODO: check if scale can be unsigned? (probably not necessary)
    upper_bound = 2 ** (scale_bit-1) - 1
    for sh in range(shift_bit):
        scales[sh] = []
        for fraction in fractions:
            scales[sh].append(binary_search(2**-sh, 1, upper_bound, fraction))

    # For each `shift` amount compute the average difference between the
    # integer approximation and targets
    avg_diff = {}
    for sh in range(shift_bit):
        diff = 0
        for idx, fraction in enumerate(fractions):
            diff += abs(scales[sh][idx] / 2**sh - fraction)
        avg_diff[sh] = diff / len(fractions)

    min_sh = min(avg_diff, key=lambda x: avg_diff[x])
    # print("Minimum average difference is", avg_diff[min_sh], "for shift", min_sh)
    min_scales = scales[min_sh]

    return min_scales, min_sh

def load_calibration(path_covered = './calibration/output_covered.csv', path_hand = './calibration/output_hand.csv'):
    covered = np.array(pd.read_csv(path_covered, header=None))[50:, :]
    hand = np.array(pd.read_csv(path_hand, header=None))[50:, :]
    min_pixel_covered = np.min(covered, axis=0)
    max_pixel_hand = np.max(hand, axis=0)
    fractions = [255/(max_pixel_hand[n] - min_pixel_covered[n]) for n in range(len(min_pixel_covered))]
    scales, shift = integer_approximation(fractions)

    # print("Max of min values:", max(abs(min_pixel_covered)))
    # print("Min Values and Scales:")
    # print("int16_t MIN_VALUES[256] = {" + ', '.join(str(_) for _ in min_pixel_covered) + "};")
    # print("int16_t SCALES[256] = {" + ', '.join(str(_) for _ in scales) + "};")
    # print("Shift:", shift)

    return min_pixel_covered, max_pixel_hand, scales, shift

def set_seed(seed):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

def plot_history(train_hist, val_hist, loss_hist):
    plt.plot(range(0, len(train_hist)), train_hist, 'r-o', label="Training accuracy")
    plt.plot(range(0, len(val_hist)), val_hist, 'b-*', label="Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.twinx()
    plt.plot(range(0, len(loss_hist)), loss_hist, linestyle='--', label="Training loss", c='g')
    plt.ylabel("Loss")
    plt.legend()
    plt.show()

def compute_confusion_matrix(model, test_ds, device):
    y_true = []
    y_pred = []
    # Iterate over the test dataset
    for images, labels in test_ds:
        predictions_proba = model(images.reshape((1,)+images.shape).to(device))
        pred_classes = np.argmax(predictions_proba.cpu().detach().numpy(), axis=1)
        true_classes = labels.cpu().numpy()
        y_true.append(true_classes)
        y_pred.append(pred_classes[0])
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    conf_matrix = confusion_matrix(y_true, y_pred)
    return conf_matrix, y_true, y_pred


def compute_accuracy_from_confusion_matrix(conf_matrix):
    accuracy = np.trace(conf_matrix) / np.sum(conf_matrix)
    # Accuracy is the sum of the diagonal elements (true positives)
    # divided by the total number of samples
    return accuracy


def plot_confusion_matrix(conf_matrix, class_names):
    fig, ax = plt.subplots(figsize=(8, 6))
    class_names = [
        el.split("_")[-1].capitalize().replace("arm", " arm")
        for el in class_names
    ]

    im = sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names, ax=ax,
                annot_kws={"size": 16})
    ax.set_xlabel('Predicted Label', fontsize=18)
    ax.set_ylabel('True Label', fontsize=18)
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=18)
    ax.set_yticklabels(class_names, fontsize=18, ha="right", rotation=0)
    cbar = im.collections[0].colorbar
    cbar.ax.tick_params(labelsize=15)
    cbar.ax.set_title('Count', fontsize=18, pad=10)
    return fig


def visualize_samples_by_class(dataset, num_classes=N_CLASSES, samples_per_class=3):
    """
    Visualize multiple randomly sampled images per class.

    Args:
        dataset (torch.utils.data.Dataset): The dataset object containing images and labels.
        num_classes (int): Number of classes in the dataset.
        samples_per_class (int): Number of samples to display per class.
    """
    # Dictionary to store multiple images per class
    class_samples = {class_id: [] for class_id in range(num_classes)}

    # Collect indices of samples for each class
    class_indices = {class_id: [] for class_id in range(num_classes)}
    for idx, (img, label) in enumerate(dataset):
        if isinstance(label, torch.Tensor):
            lbl = label.item()
        else:
            lbl = label
        class_indices[lbl].append(idx)

    # Randomly select samples_per_class samples per class
    for class_id in range(num_classes):
        if class_indices[class_id]:
            random_indices = random.sample(class_indices[class_id],
                                           min(samples_per_class, len(class_indices[class_id])))
            class_samples[class_id] = [dataset[idx][0] for idx in random_indices]

    # Plot the images in a grid
    _, axes = plt.subplots(samples_per_class, num_classes, figsize=(15, 5))
    for class_id in range(num_classes):
        for sample_idx in range(samples_per_class):
            ax = axes[sample_idx, class_id] if samples_per_class > 1 else axes[class_id]
            if sample_idx < len(class_samples[class_id]):
                # Convert the image tensor to numpy for visualization
                img = class_samples[class_id][sample_idx].squeeze().numpy()
                if img.shape[0] == 3:  # Handle (3, 16, 16) case
                    img = np.transpose(img, (1, 2, 0))
                    ax.imshow(img)
                else:  # Handle (1, 16, 16) or (16, 16) case
                    img = img.squeeze()
                    ax.imshow(img, cmap='hot')
                    ax.set_title(f"Class {dataset.classes[class_id]}")
            else:
                ax.set_title(f"Class {dataset.classes[class_id]}\nNot Found")
            ax.axis('off')

    plt.tight_layout()
    plt.show()

def make_protos_and_reprs(
    train_loader: torch.utils.data.DataLoader,
    test_loader: torch.utils.data.DataLoader,
    backbone: torch.nn.Module,
    classes: list[str],
):
    n_classes = len(classes)

    # Compute the prototypes
    output_train = []
    y_train = []
    for X, y_true in train_loader:
        output = backbone(X)
        output_train.append(output)
        y_train.append(y_true)
    output_train = torch.concatenate(output_train).cpu().detach().numpy()
    y_train = torch.concatenate(y_train).cpu().detach().numpy()
    protos = []
    train_dist = []
    for class_ in range(n_classes):
        this_class_outputs = output_train[y_train == class_]
        protos.append(this_class_outputs.mean(0))
        train_dist.append(this_class_outputs)
    
    # Compute the representation of the test inputs
    output_test = []
    y_test = []
    for X, y_true in test_loader:
        output = backbone(X)
        output_test.append(output)
        y_test.append(y_true)
    output_test = torch.concatenate(output_test).cpu().detach().numpy()
    y_test = torch.concatenate(y_test).cpu().detach().numpy()
    reprs = []
    mean_reprs = []
    for class_ in range(n_classes):
        this_class_outputs = output_test[y_test == class_]
        reprs.append(this_class_outputs)
        mean_reprs.append(this_class_outputs.mean(0))
    
    return train_dist, protos, reprs, mean_reprs


def visualize_prototypes_distribution(
    train_loader: torch.utils.data.DataLoader,
    test_loader: torch.utils.data.DataLoader,
    backbone: torch.nn.Module,
    classes: list[str],
    feature_dimension: int = DENSE_UNITS,
    show_training_distrib: bool = True
):
    n_classes = len(classes)
    train_dist, protos, reprs, mean_reprs = make_protos_and_reprs(
        train_loader,
        test_loader,
        backbone,
        classes
    )

    # Plot the distribution and the prototypes
    fig, ax = plt.subplots(n_classes, feature_dimension, sharex='col', figsize=(5*feature_dimension, 5*n_classes))
    for i in range(n_classes):
        ax[i, 0].set_ylabel(f"Class {classes[i]}")
        for j in range(feature_dimension):
            this_ax: Axes = ax[i,j]
            this_ax.hist(reprs[i][:,j], bins=50, density=True, label="Test distribution", alpha=0.5)
            if show_training_distrib:
                this_ax.hist(train_dist[i][:,j], bins=50, density=True, label="Training distribution", alpha=0.5)
            this_ax.axvline(protos[i][j], color='r', label="Prototype value")
            # this_ax.axvline(mean_reprs[i][j], color='#0f0', label="Mean test value")
            this_ax.legend()

    for j in range(feature_dimension):
        ax[n_classes-1, j].set_xlabel(f"{j+1}-th component of the representations.")

    return fig

def show_conf_proto(
        backbone: torch.nn.Module,
        train_loader: torch.utils.data.DataLoader,
        val_loader: torch.utils.data.DataLoader,
        device: str,
        title: str = "Confusion matrix",
    ):
    backbone.eval()
    protonet = NearestClassMean(backbone, backbone.dense_units, len(train_loader.dataset.classes), device)
    protonet.train_(train_loader) # fit the training data
    with torch.no_grad():
        conf_matrix, y_true, y_pred = compute_confusion_matrix(protonet, val_loader.dataset, device)
        plot_confusion_matrix(conf_matrix, val_loader.dataset.classes, title)
        accuracy = compute_accuracy_from_confusion_matrix(conf_matrix)
    print(f"Accuracy: {accuracy * 100:.2f}%")
    return accuracy, conf_matrix, protonet

def visualize_representation_2d(
    train_loader: torch.utils.data.DataLoader,
    test_loader: torch.utils.data.DataLoader,
    backbone: torch.nn.Module,
    classes: list[str],
    voronoi: bool = False,
    algo: Literal['pca', 'tsne'] = 'pca'
):
    n_classes = len(classes)
    train_dist, protos, reprs, mean_reprs = make_protos_and_reprs(
        train_loader,
        test_loader,
        backbone,
        classes
    )
    class_lengths = [len(sample) for sample in reprs]
    reprs = np.vstack(reprs)
    ss = StandardScaler()
    scaled_reprs = ss.fit_transform(reprs)
    protos = np.vstack(protos)
    scaled_protos = ss.transform(protos)

    if algo == 'pca':

        pca = PCA()
        reprs2d = pca.fit_transform(scaled_reprs)
        print("Variances of the principal components:", pca.explained_variance_)

        protopca = pca.transform(scaled_protos)
        proto2d = protopca[:, 0:2]

    else:
        tsne = TSNE(2)
        reprs2d = tsne.fit(scaled_reprs)
        proto2d = reprs2d.transform(scaled_protos)

    repr_colors = ['#f00', '#0c0', '#00f', '#fa0', '#f0f']
    proto_colors = ['#a00', '#0a0', '#00a', "#a80", "#a0a"]
    plt.figure(figsize=(8, 8))
    if voronoi:
        vor = Voronoi(proto2d)
        voronoi_plot_2d(vor, plt.gca(), show_points=False, show_vertices=False)
    start = 0
    for class_ in range(n_classes):
        end = start + class_lengths[class_]
        this_class_protos = reprs2d[start:end]
        start = end

        plt.scatter(this_class_protos[:, 0], this_class_protos[:, 1], c=repr_colors[class_], marker='o', s=1, label=classes[class_] + " val")
        plt.scatter([proto2d[class_][0]], [proto2d[class_][1]], c=proto_colors[class_], marker='*', s=100, label=classes[class_] + " pro")
    plt.legend()

    return plt.gcf()

def _parse_args(args) -> dict:
    return {
        'training' : {
            'max_epoch' : args.num_epochs,
            'patience' : args.patience,
            'loss' : (args.loss, args.margin),
            'batch_size' : args.batch_size,
            'optimizer' : args.optimizer,
            'lr' : args.lr,
            'n_query' : args.n_query,
            'n_support' : args.n_support,
        },
        'model' : {
            'dropout_rate' : args.dropout_rate,
            'num_filters1' : args.num_filters1,
            'num_filters2' : args.num_filters2,
            'num_filters3' : args.num_filters3,
            'pool_size' : args.pool_size,
            'kernel_size' : args.kernel_size,
            'prototype_size' : args.prototype_size,
        }
    }

class TrainingHistory:

    def __init__(self):
        self.loss = []
        self.val_acc = []
        self.train_acc = []
    
    def add(self, loss, val, train):
        self.loss.append(loss)
        self.val_acc.append(val)
        self.train_acc.append(train)

    def to_dict(self):
        return {"loss" : self.loss, "val_acc" : self.val_acc, "train_acc" : self.train_acc}

class TrainingStats:

    def __init__(self, args) -> None:
        self.params = _parse_args(args)
        self.classes_to_exclude, self.classes_to_include = classes_to_exclude(args)
        self.pretrain = TrainingHistory()
        self.finetune = TrainingHistory()
        self.finetune2 = TrainingHistory()
        self.finetune3 = TrainingHistory()
        self.path = Path(args.path)
        self.qat = TrainingHistory()
        self.seed = args.seed
        self.device = device(args)
        self.dist_name = "euclidean" if args.loss.startswith('E') else "angular" if args.loss.startswith('A') else "manhattan"
        self.accuracies_all = {"mps" : {}, "qat" : {}, "int" : {}, "finetune" : {}, "pretrain" : {}}
        self.accuracies_inc = {"mps" : {}, "qat" : {}, "int" : {}, "finetune" : {}, "pretrain" : {}}
        self.f1_all = {"mps" : {}, "qat" : {}, "int" : {}, "finetune" : {}, "pretrain" : {}}
        self.f1_inc = {"mps" : {}, "qat" : {}, "int" : {}, "finetune" : {}, "pretrain" : {}}
        self.qinfo = {} # default value to be overriden later.
        self.memory: dict[str, int] = {} # same
    
    def save(self):
        path = self.path / "stats.json"
        stats_dict = {
            "params" : self.params,
            "classes_to_exclude" :  self.classes_to_exclude,
            "pretrain" : self.pretrain.to_dict(),
            "finetune" : self.finetune.to_dict(),
            "finetune2" : self.finetune2.to_dict(),  # optionally add support for additional finetunings
            "finetune3" : self.finetune3.to_dict(),  # optionally add support for additional finetunings
            "qat" : self.qat.to_dict(),
            "device" : str(self.device),
            "acc_all" : self.accuracies_all,
            "acc_inc" : self.accuracies_inc,
            "f1_all" : self.f1_all,
            "f1_inc" : self.f1_inc,
            "memory" : {k : int(v) for k, v in self.memory.items()},
        }
        
        with open(path, 'w') as f:
            json.dump(stats_dict, f)

def visualize_samples_by_class(dataset, samples_per_class=3, save_path: str=None):
    """
    Visualize multiple randomly sampled images per class.

    Args:
        dataset (torch.utils.data.Dataset): The dataset object containing images and labels.
        num_classes (int): Number of classes in the dataset.
        samples_per_class (int): Number of samples to display per class.
    """

    num_classes = len(dataset.labels.unique())

    # Dictionary to store multiple images per class
    class_samples = {class_id: [] for class_id in range(num_classes)}

    # Collect indices of samples for each class
    class_indices = {class_id: [] for class_id in range(num_classes)}
    for idx, (img, label) in enumerate(dataset):
        if isinstance(label, torch.Tensor):
            lbl = label.item()
        else:
            lbl = label
        class_indices[lbl].append(idx)

    # Randomly select samples_per_class samples per class
    for class_id in range(num_classes):
        if class_indices[class_id]:
            random_indices = random.sample(class_indices[class_id],
                                           min(samples_per_class, len(class_indices[class_id])))
            class_samples[class_id] = [dataset[idx][0] for idx in random_indices]

    # Plot the images in a grid
    _, axes = plt.subplots(samples_per_class, num_classes, figsize=(15, 5))
    for class_id in range(num_classes):
        for sample_idx in range(samples_per_class):
            ax = axes[sample_idx, class_id] if samples_per_class > 1 else axes[class_id]
            if sample_idx < len(class_samples[class_id]):
                # Convert the image tensor to numpy for visualization
                img = class_samples[class_id][sample_idx].squeeze().cpu().numpy()
                if img.shape[0] == 3:  # Handle (3, 16, 16) case
                    img = np.transpose(img, (1, 2, 0))
                    ax.imshow(img)
                else:  # Handle (1, 16, 16) or (16, 16) case
                    img = img.squeeze()
                    ax.imshow(img, cmap='hot')
                    ax.set_title(f"Class {dataset.classes[class_id]}")
            else:
                ax.set_title(f"Class {dataset.classes[class_id]}\nNot Found")
            ax.axis('off')

    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path)
    else:
        plt.show()


