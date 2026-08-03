import torch
import torch.nn as nn
import torch.nn.functional as F
from src.training.constants import DEVICE
import itertools
import numpy as np

"""loss functions from https://github.com/mrusci/ondevice-learning-kws"""

def euclidean_dist(x, y):
    """Compute the euclidean distance between x and y."""
    # x: N x D
    # y: M x D
    n = x.size(0)
    m = y.size(0)
    d = x.size(1)
    assert d == y.size(1)

    x = x.unsqueeze(1).expand(n, m, d)
    y = y.unsqueeze(0).expand(n, m, d)

    return torch.pow(x - y, 2).sum(2)

def manhattan_dist(x, y):
    """Compute the manttan distance between x and y."""
    # x: N x D
    # y: M x D
    n = x.size(0)
    m = y.size(0)
    d = x.size(1)
    assert d == y.size(1)

    x = x.unsqueeze(1).expand(n, m, d)
    y = y.unsqueeze(0).expand(n, m, d)

    return torch.abs(x - y).sum(2)

class EuclideanPrototypicalLoss(nn.Module):
    """The Euclidean Prototypical Loss is similar to the cross entropy loss when using NCM. It uses Euclidean Distance"""
    def __init__(self, n_support: int, n_query: int, n_class: int, device: str):
        super(EuclideanPrototypicalLoss, self).__init__()
        self.n_support = n_support
        self.n_query = n_query
        self.n_class = n_class
        # compute targets
        self.target_inds = torch.arange(self.n_class, device=device).repeat_interleave(self.n_query)
        self.device = device

    def to(self, device, *args, **kwargs):
        super().to(device, *args, **kwargs)
        self.device = device

    def forward(self, y: torch.Tensor, labels):
        """
        Compute the loss.
        
        :param y: tensor: a batch of data. They must be organised such that the self.n_sample successive sample are of the same class.
        """

        # split support and query samples
        zq = y.view(self.n_class, self.n_query + self.n_support, *y.size()[1:])

        support_samples, query_samples = torch.split(zq, [self.n_support, self.n_query], dim=1)
        # compute protoptypes using support vectors
        support_proto = support_samples.mean(1)
        query_samples = query_samples.reshape(self.n_class*self.n_query, *query_samples.size()[2:])

        score = -euclidean_dist(query_samples, support_proto)
        log_p_y = F.log_softmax(score, dim=1)

        # compute loss
        return F.nll_loss(log_p_y, self.target_inds)

class ManhattanPrototypicalLoss(nn.Module):
    """The Manhattan Prototypical Loss is similar to the cross entropy loss when using NCM. It uses Manhattan Distance"""

    def __init__(self, n_support: int, n_query: int, n_class: int, device: str):
        super(ManhattanPrototypicalLoss, self).__init__()
        self.n_support = n_support
        self.n_query = n_query
        self.n_class = n_class
        # compute targets
        self.target_inds = torch.arange(self.n_class, device=device).repeat_interleave(self.n_query)
        self.device = device

    def to(self, device, *args, **kwargs):
        super().to(device, *args, **kwargs)
        self.device = device

    def forward(self, y: torch.Tensor, labels):
        """
        Compute the loss.
        
        :param y: tensor: a batch of data. They must be organised such that the self.n_sample successive sample are of the same class.
        """

        # split support and query samples
        zq = y.view(self.n_class, self.n_query + self.n_support, *y.size()[1:])

        support_samples, query_samples = torch.split(zq, [self.n_support, self.n_query], dim=1)
        # compute protoptypes using support vectors
        support_proto = support_samples.mean(1)
        query_samples = query_samples.reshape(self.n_class*self.n_query, *query_samples.size()[2:])

        score = -manhattan_dist(query_samples, support_proto)
        log_p_y = F.log_softmax(score, dim=1)

        # compute loss
        return F.nll_loss(log_p_y, self.target_inds)

class AngularPrototypeLoss(nn.Module):
    """The Manhattan Prototypical Loss is similar to the cross entropy loss when using NCM. It uses Angular Distance"""

    def __init__(self, n_support, n_query, n_class, margin: float=0, init_w=10.0, init_b=-5.0, device: str = DEVICE):
        super(AngularPrototypeLoss, self).__init__()
        self.n_support = n_support
        self.n_query = n_query
        self.n_class = n_class
        self.margin = margin
        self.w = nn.Parameter(torch.tensor(init_w))
        self.b = nn.Parameter(torch.tensor(init_b))
        self.device = device
        self.target_inds = torch.arange(self.n_class, device=device).repeat_interleave(self.n_query)

    def forward(self, y, labels):
        """
        Compute the loss.
        
        :param y: tensor: a batch of data. They must be organised such that the self.n_sample successive sample are of the same class.
        """

        # split support and query samples
        zq = y.view(self.n_class, self.n_query + self.n_support, *y.size()[1:])

        support_samples, query_samples = torch.split(zq, [self.n_support, self.n_query], dim=1)
        # compute protoptypes using support vectors
        support_proto = support_samples.mean(1)
        query_samples = query_samples.reshape(self.n_class*self.n_query, *query_samples.size()[2:])


        input = query_samples.unsqueeze(1).expand(self.n_class*self.n_query, self.n_class, query_samples.size(-1))
        score = F.cosine_similarity(input, support_proto, dim=2)
        if self.margin > 0:
            for cl in range(self.n_class):
                score[self.n_query*cl:self.n_query*cl+self.n_query,cl].add_(-self.margin)

        # apply learned scaling
        score = score * self.w + self.b

        # compute crossentropy loss
        log_p_y = F.log_softmax(score, dim=1)

        # compute negative log likelihood
        return F.nll_loss(log_p_y, self.target_inds)

def pair_euclidean_distance(vectors):
    squared_sum = vectors.pow(2).sum(dim=1)
    return -2 * vectors.mm(torch.t(vectors)) + squared_sum.view(1, -1) + squared_sum.view(-1, 1)

def pair_manhattan_distance(vectors):
    diff = vectors.unsqueeze(1) - vectors.unsqueeze(0) 
    return diff.abs().sum(dim=2)

def pair_cosine_distance(vectors):
    normalized_vectors = vectors / vectors.norm(dim=1, keepdim=True)
    return 1 -  normalized_vectors @ normalized_vectors.T

class TripletLoss(nn.Module):
    """Abstract class for all triplet loss with any distances."""

    def __init__(self, n_sample, n_classes, margin: float = 0):
        super(TripletLoss, self).__init__()

        self.margin = margin
        self.n_sample = n_sample
        self.n_classes = n_classes
        self.target_flat = torch.arange(self.n_classes, device=DEVICE).repeat_interleave(self.n_sample)
        self.device = 'cpu'

    def to(self, device, *args, **kwargs):
        super().to(device, *args, **kwargs)
        self.device = device
        return self
    
    def pair_distance(self, vectors):
        return NotImplemented

    def get_triplets(self, embeddings, labels):
        embeddings = embeddings.to(DEVICE)
        distance_matrix = self.pair_distance(embeddings).cpu().detach().numpy()

        labels = labels.cpu().data.numpy()
        triplets = []

        for label in set(labels):
            label_mask = (labels == label)
            label_indices = np.where(label_mask)[0]
            if len(label_indices) < 2:
                continue
            negative_indices = np.where(np.logical_not(label_mask))[0]
            anchor_positives = list(itertools.combinations(label_indices, 2))  # All anchor-positive pairs
            anchor_positives = np.array(anchor_positives)

            ap_distances = distance_matrix[anchor_positives[:, 0], anchor_positives[:, 1]]
            if isinstance(self.margin, torch.Tensor):
                margin = self.margin.item() # no need for it to be a torch parameter now, we only need the value to compute the losses
            else:
                margin = self.margin
            for anchor_positive, ap_distance in zip(anchor_positives, ap_distances):
                loss_values = ap_distance - distance_matrix[
                    np.array([anchor_positive[0]]), negative_indices] + margin
                hard_negatives = np.where(loss_values > 0)[0]
                hard_negative = np.random.choice(hard_negatives) if len(hard_negatives) > 0 else None
                if hard_negative is not None:
                    hard_negative = negative_indices[hard_negative]
                    triplets.append([anchor_positive[0], anchor_positive[1], hard_negative])

        if len(triplets) == 0:
            triplets.append([anchor_positive[0], anchor_positive[1], negative_indices[0]])

        triplets = np.array(triplets)

        return torch.IntTensor(triplets)

class EuclideanTripletLoss(TripletLoss):
    """
    Online Triplet loss from: https://github.com/roman-vygon/triplet_loss_kws
    """

    def pair_distance(self, vectors):
        return pair_euclidean_distance(vectors)

    def forward(self, y, labels):

        zq = y.view(self.n_classes * self.n_sample, *y.size()[1:])

        triplets = self.get_triplets(zq, self.target_flat).to(self.device)

        ap_distances = (zq[triplets[:, 0]] - zq[triplets[:, 1]]).pow(2).sum(1) 
        an_distances = (zq[triplets[:, 0]] - zq[triplets[:, 2]]).pow(2).sum(1)

        loss_val = F.relu(ap_distances - an_distances + self.margin).mean().to(self.device)
        return loss_val
    
class ManhattanTripletLoss(TripletLoss):
    """
    
    Adaptation using the manhattan distance

    """

    def pair_distance(self, vectors):
        return pair_manhattan_distance(vectors)

    def forward(self, y, labels):

        zq = y.view(self.n_classes * self.n_sample, *y.size()[1:])

        triplets = self.get_triplets(zq, self.target_flat).to(self.device)

        ap_distances = (zq[triplets[:, 0]] - zq[triplets[:, 1]]).abs().sum(1) 
        an_distances = (zq[triplets[:, 0]] - zq[triplets[:, 2]]).abs().sum(1)

        loss_val = F.relu(ap_distances - an_distances + self.margin).mean().to(self.device)
        return loss_val

class AngularTripletLoss(TripletLoss):
    """
    
    Adaptation using the angular distance

    """

    def pair_distance(self, vectors):
        return pair_cosine_distance(vectors)
    
    def forward(self, y, labels):

        zq = y.view(self.n_classes * self.n_sample, *y.size()[1:])
        triplets = self.get_triplets(zq, self.target_flat).to(self.device)

        # compute angular distance
        zq_norm = F.normalize(zq, p=2, dim=1)
        ap_distances = 1 - (zq_norm[triplets[:, 0]] * zq_norm[triplets[:, 1]]).sum(1)
        an_distances = 1 - (zq_norm[triplets[:, 0]] * zq_norm[triplets[:, 2]]).sum(1)

        loss_val = F.relu(ap_distances - an_distances + self.margin).mean().to(self.device)

        return loss_val
