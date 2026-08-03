import argparse
import os
import pathlib
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.training.constants import INPUT_HEIGHT, INPUT_WIDTH, POSE_CLASSES, GESTURE_CLASSES
from src.training.parse_args import device, classes_to_exclude as get_classes_to_exclude

class Backbone(nn.Module):
    """
    The backbone is the CNN used to compute the prototypes from the input IR.

    The architecture is:

    conv2d -> batchnorm -> conv2d -> batchnorm -> maxpool -> conv2d -> batchnorm -> maxpool -> fully connected.
    You can directly load one saved in a path using the load static method, it has to be called with the output of
    parse_args.parse_args()
    """

    def __init__(
        self,
        num_filters1: int,
        num_filters2: int,
        num_filters3: int,
        kernel_size: int,
        pool_size: int,
        dense_units: int,
        n_classes: int
    ):
        super().__init__()
        self.conv1 = nn.Conv2d(1, num_filters1, kernel_size=kernel_size, padding=0)
        self.bn1 = nn.BatchNorm2d(num_filters1)
        self.conv2 = nn.Conv2d(num_filters1, num_filters2, kernel_size=kernel_size, padding=0)
        self.bn2 = nn.BatchNorm2d(num_filters2)
        self.pool1 = nn.MaxPool2d(kernel_size=pool_size)
        self.conv3 = nn.Conv2d(num_filters2, num_filters3, kernel_size=kernel_size, padding=0)
        self.bn3 = nn.BatchNorm2d(num_filters3)
        self.pool2 = nn.MaxPool2d(kernel_size=pool_size)
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(
            num_filters3 * (
                ((INPUT_HEIGHT - 2 * (kernel_size - 1)) // pool_size - (kernel_size - 1)) // pool_size
            ) * (
                ((INPUT_WIDTH - 2 * (kernel_size - 1)) // pool_size - (kernel_size - 1)) // pool_size
                ),
            dense_units)

        self.dense_units = dense_units
        self.n_classes = n_classes

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool1(x)
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.pool2(x)
        x = self.flatten(x)
        x = self.fc1(x)
        return x
    
    @staticmethod
    def load(args: argparse.Namespace):
        backbone = Backbone(
            args.num_filters1, args.num_filters2, args.num_filters3,
            args.kernel_size, args.pool_size, args.prototype_size,
            len(GESTURE_CLASSES) if args.gesture else len(POSE_CLASSES)
        ).to(device=device(args))
        save_dir = pathlib.Path(args.path)
        if os.path.exists(save_dir / "backbone.pth"):
            print("Loading backbone from", save_dir / "backbone.pth")
            backbone.load_state_dict(torch.load(save_dir / "backbone.pth", weights_only=False))
        else:
            print("No backbone found in", save_dir / "backbone.pth")
        return backbone

class PoseModel(nn.Module):
    """
    The PoseModel is the backbone to which is added the traditional linear classifier using probabilities to classify inputs.
    Even if named PoseModel, it can work with any backbone.
    """
    def __init__(
        self,
        backbone: Backbone,
        dropout_rate: float,
        n_classes: int
    ):
        super(PoseModel, self).__init__()
        self.backbone = backbone
        self.dropout = nn.Dropout(dropout_rate)
        self.fc2 = nn.Linear(backbone.dense_units, n_classes)

        self.dense_units = backbone.dense_units
        self.n_classes = n_classes

    def forward(self, x):
        x = F.relu(self.backbone(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x
    
    def save(self, save_dir: pathlib.Path):
        torch.save(self.backbone.state_dict(), save_dir / "backbone.pth")
        torch.save(self.fc2.state_dict(), save_dir / "linear_classifier.pth")

    @staticmethod
    def load(args: argparse.Namespace):
        backbone = Backbone.load(args)
        classes_to_exclude, classes_to_include = get_classes_to_exclude(args)
        pose_model = PoseModel(backbone, args.dropout_rate, len(classes_to_include)).to(device=device(args))
        save_dir = pathlib.Path(args.path)
        if os.path.exists(save_dir / "linear_classifier.pth"):
            print(f"Loading classifier from {save_dir}/linear_classifier.pth")
            pose_model.fc2.load_state_dict(torch.load(save_dir / "linear_classifier.pth"))
        return pose_model
class NearestClassMean(nn.Module):
    """
    This is an implementation of the Nearest Class Mean algorithm for streaming learning.
    Algorithm mostly taken from https://github.com/tyler-hayes/Embedded-CL.
    The classifier can use one of the 3 distance (euclidean, angular, or manhattan) to classify the output of a NN, backbone
    by comparing with average representation: the prototypes.
    """

    def __init__(
        self,
        backbone: Backbone,
        proto_size: int,
        distance: Literal['euclidean', 'angular', 'manhattan'] = 'euclidean',
        n_classes: int = 5,
    ):
        super().__init__()

        # NCM parameters
        self.proto_shape = proto_size
        self.distance = distance
        self.backbone = backbone
        self.device = 'cpu'
        self.n_classes = n_classes

        # setup weights for NCM
        self.muK = torch.zeros((n_classes, self.proto_shape), device='cpu') # the prototypes
        self.cK = torch.zeros(n_classes, device='cpu') # the number of prototypes in each calss

    def to(self, device, *args, **kwargs):
        """Move the module and prototypes to the target device."""
        super().to(device, *args, **kwargs)
        self.muK = self.muK.to(device)
        self.cK = self.cK.to(device)
        self.device = device
        return self

    def forward(self, X):
        batch_x_feat = self.backbone(X.to(self.device))
        probas = self.predict(batch_x_feat, return_probas=True)
        return probas

    @torch.no_grad()
    def fit(self, x, y):
        """
        Fit the NCM model to a new sample (x,y).

        :param x: a torch tensor of the input data (must be a vector)
        :param y: a torch tensor of the input label
        :return: None
        """
        x = x.to(self.device)
        y = y.long().to(self.device)

        # make sure things are the right shape
        if len(x.shape) < 2:
            x = x.unsqueeze(0)
        if len(y.shape) == 0:
            y = y.unsqueeze(0)

        # update class means
        self.muK[y, :] += (x - self.muK[y, :]) / (self.cK[y] + 1).unsqueeze(1)
        self.cK[y] += 1

    @torch.no_grad()
    def find_dists(self, A, B):
        """
        Given a matrix of points A, return the distance

        :param A: N x d matrix of points
        :param B: M x d matrix of points for predictions
        :return: distances
        """
        M, d = B.shape
        B = torch.reshape(B, (M, 1, d))  # reshaping for broadcasting
        if self.distance == 'euclidean':
            square_sub = torch.mul(A - B, A - B)  # square all elements
            return torch.sum(square_sub, dim=2)
        elif self.distance == 'angular':
            A_norm = F.normalize(A, p=2, dim=1)  # Normalize A along feature axis
            B_norm = F.normalize(B, p=2, dim=2)  # Normalize B along feature axis
            return 1 - torch.sum(torch.mul(A_norm, B_norm), dim=2)  # angular distance: 1 - cosine similarity
        elif self.distance == "manhattan":
            return torch.sum(torch.abs(A-B), dim=2)
        else:
            raise NotImplementedError(f"{self.distance} isn't implemented, implement distances are 'angular', 'manhattan' and 'euclidean'")   

    def predict(self, X, return_probas=False):
        """
        Make predictions on test data X.

        :param X: a torch tensor that contains N data samples (N x d)
        :param return_probas: True if the user would like probabilities instead of predictions returned
        :return: the test predictions or probabilities
        """
        X = X.to(self.device)

        scores = -self.find_dists(self.muK, X)

        # mask off predictions for unseen classes
        not_visited_ix = torch.where(self.cK == 0)[0]
        min_col = torch.min(scores, dim=1)[0].unsqueeze(0) - 1
        scores[:, not_visited_ix] = min_col.tile(len(not_visited_ix)).reshape(
            len(not_visited_ix), len(X)).transpose(1, 0)  # mask off scores for unseen classes

        # return predictions or probabilities
        if not return_probas:
            return scores
        else:
            return torch.softmax(scores, dim=1)

    @torch.no_grad()
    def fit_batch(self, batch_x, batch_y):
        # fit NCM one example at a time
        for x, y in zip(batch_x, batch_y):
            self.fit(x, y.view(1,))

    @torch.no_grad()
    def train_(self, train_loader):
        # print('\nTraining on %d images.' % len(train_loader.dataset))

        for batch_x, batch_y in train_loader:
            batch_x_feat = self.backbone(batch_x.to(self.device))
            self.fit_batch(batch_x_feat, batch_y.to(self.device))

    def save(self, save_dir: pathlib.Path):
        """
        Save the model parameters to a torch file.

        :param save_path: the path where the model will be saved
        :param save_name: the name for the saved file
        :return:
        """
        # save model out
        torch.save({'muK' : self.muK.cpu(), 'cK' : self.cK.cpu(), 'distance' : self.distance}, save_dir / 'protos.pth')

    @staticmethod
    def load(args: pathlib.Path):
        """
        Load the model parameters into StreamingLDA object.

        :param save_path: the path where the model is saved
        :param save_name: the name of the saved file
        :return:
        """
        # load parameters
        save_dir = pathlib.Path(args.path)
        if os.path.exists(save_dir):
            backbone = Backbone.load(args)
            if os.path.exists(save_dir / 'protos.pth'):
                d = torch.load(save_dir / 'protos.pth')
                muK = d['muK']
                cK = d['cK']
                dist = d['distance']
            ncm = NearestClassMean(backbone, dist)
            ncm.muK = muK
            ncm.cK = cK

    def add_class(self):
        """Add a new class with an empty prototype."""
        self.muK = torch.concatenate([self.muK, torch.zeros(1, self.proto_shape)]).to(self.device)
        self.cK = torch.concatenate([self.muK, torch.zeros(1)]).to(self.device)
        self.n_classes += 1
