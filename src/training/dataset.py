import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, Sampler, ConcatDataset, Subset
from src.training.constants import DEVICE, DATA_DIR_POSE, CALIBRATION_POSE_PATH_HAND, CALIBRATION_POSE_PATH_COVERED, DATA_DIR_GESTURE, CALIBRATION_GESTURE_PATH_COVERED, CALIBRATION_GESTURE_PATH_HAND
import bisect

class MultiChannelCSVDataset(Dataset):
    """
    A Dataset with multiple CSV channels. 
    """
    def __init__(
            self,
            root_dir = DATA_DIR_POSE,
            set_type = 'train',
            calibration_path_hand = CALIBRATION_POSE_PATH_HAND,
            calibration_path_covered = CALIBRATION_POSE_PATH_COVERED,
            window_length=1,
            transform=None,
            clip=True,
            signed=False,
            integer=False,
            classes_to_exclude = []
        ):
        """
        Args:
            root_dir (str): Root directory containing TRAIN, VAL, and TEST folders.
            set_type (str): One of 'train', 'val', or 'test'.
            window_length (int): Number of consecutive rows to form a multi-channel input.
            transform (callable, optional): Optional transform to be applied on a sample.
            calibration_path_hand, calibration_path_covered (str), the path towards the calibration data
            clip (bool): whether the data are clipped to 0, 255 or normalized using the calibration
            signed (bool): to obtain signed or unsigned inputs
            integer (bool): to force integer inputs or not
            classes_to_exclude: Iterable[str], the list of class names (folder names) that will not be opened
        """
        self.root_dir = root_dir
        self.set_type = set_type
        self.window_length = window_length
        self.transform = transform
        self.clip = clip
        self.signed = signed
        self.integer = integer

        self.data = []
        self.labels = []
        self.classes = []
        self.min_pixel_covered = None
        self.max_pixel_hand = None
        self._load_calibration(calibration_path_hand, calibration_path_covered)
        self._load_data(classes_to_exclude)

    def _load_calibration(self, calibration_path_hand, calibration_path_covered):
        covered = np.array(pd.read_csv(calibration_path_covered, header=None))
        hand = np.array(pd.read_csv(calibration_path_hand, header=None))
        self.min_pixel_covered = np.min(covered, axis=0)
        self.max_pixel_hand = np.max(hand, axis=0)

    def _normalize_row(self, value):
        """Normalize a single row based on calibration values."""
        if self.min_pixel_covered is not None and self.max_pixel_hand is not None:
            value = [
                    np.clip(value[i], self.min_pixel_covered[i], self.max_pixel_hand[i])
                    for i in range(len(value))
                    ]
            if self.signed:
                value = [
                        -1.0 + 2.0*((i - self.min_pixel_covered[n]) /
                        (self.max_pixel_hand[n] - self.min_pixel_covered[n])) * (127 if self.integer else 1)
                        for n, i in enumerate(value)
                        ]
                if self.integer:
                    value = [int(v- 127) for v in value]
                    if min(value) < -128:
                        print(min(value))
            else:
                value = [
                        (i - self.min_pixel_covered[n]) /
                        (self.max_pixel_hand[n] - self.min_pixel_covered[n]) * (255 if self.integer else 1)
                        for n, i in enumerate(value)
                        ]
                if self.integer:
                    value = [int(v) for v in value]
            return value

    def _creatematrix(self, array):
        data = [array[i:i+8] for i in range(0, len(array), 8)]
        matrix_1 = np.matrix(data[:16]).transpose()
        matrix_2 = np.matrix(data[16:]).transpose()
        return np.expand_dims(np.vstack((matrix_1, matrix_2)), 0)

    def _load_data(self, classes_to_exclude):
        set_dir = os.path.join(self.root_dir, self.set_type)
        classes = sorted(
            [
                _ for _ in os.listdir(set_dir) if
                os.path.isdir(os.path.join(set_dir, _))
                and not _ in classes_to_exclude
            ]
        )

        def format_data(row: pd.Series, integer: bool, signed: bool):
            row /= 255
            if signed:
                out = 2*row - 1.0
                if integer:
                    out = (out*127).round()
            else:
                out = row
                if integer:
                    out = (out*255).round()
            return out

        for class_name in classes:
            class_dir = os.path.join(set_dir, class_name)

            # Read and concatenate all CSV files in the class folder
            class_data = []
            for file in os.listdir(class_dir):
                if file.endswith('.csv'):
                    file_path = os.path.join(class_dir, file)
                    csv_data = pd.read_csv(file_path, header=None).values
                    if self.clip:
                        csv_data = [self._creatematrix(self._normalize_row(row)) for row in csv_data]
                    else:
                        csv_data = [self._creatematrix(format_data(row, self.integer, self.signed)) for row in csv_data]
                    class_data.extend(csv_data)

            if not class_data:
                continue

            self.classes.append(class_name)
            class_data = np.concatenate(class_data, axis=0)

            # eliminate first/last 10 frames
            images = class_data[10:-10, :, :]

            num_rows = images.shape[0]
            # Apply sliding window
            for i in range(num_rows - self.window_length + 1):
                window = images[i:i + self.window_length]
                self.data.append(window)
                self.labels.append(int(class_name[:2]))

        self.data = torch.tensor(np.stack(self.data), dtype=torch.float32).to(DEVICE)
        self.labels = torch.tensor(self.labels, dtype=torch.long).to(DEVICE)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx], self.labels[idx]

        if self.transform:
            sample = self.transform(sample)

        return sample

class BalancedBatchSampler(Sampler):
    """
    A balanced sampler to make batches with the same number of samples from each classes.
    """
    def __init__(self, labels: torch.Tensor, batch_size, randomize: bool = False):
        self.randomize = randomize
        self.labels = labels.cpu().numpy()
        self.batch_size = batch_size
        self.unique_labels = labels.unique().cpu().numpy()
        self.samples_per_class = batch_size // len(self.unique_labels)
        # Create indices for each class
        self.class_indices = {cls: np.where(self.labels == cls)[0] for cls in self.unique_labels}

    def __iter__(self):
        for cls in self.class_indices:
            np.random.shuffle(self.class_indices[cls])

        batches = []
        min_samples = min(len(indices) for indices in self.class_indices.values() if len(indices) != 0)
        for i in range(0, min_samples, self.samples_per_class):
            batch = []
            for cls in self.unique_labels:
                batch.extend(self.class_indices[cls][i:i+self.samples_per_class])
            if self.randomize:
                np.random.shuffle(batch)  # Shuffle within batch
            if len(batch) == self.batch_size: # we do not consider that last batches that do not have the exact number of each classes.
                batches.append(batch)

        return iter(batches)

    def __len__(self):
        return sum(len(indices) for indices in self.class_indices.values())
class FewShotSampler(Sampler):
    """A Sampler that will return only one batch of a fixed amount of data in each class."""

    def __init__(self, labels, N_shots, index_of_classes_to_return: list[int] = None, ):
        self.labels = labels.cpu().numpy()
        self.samples_per_class = N_shots
        if index_of_classes_to_return is None:
            index_of_classes_to_return = list(labels.cpu().unique().numpy())
        self.classes_to_return = index_of_classes_to_return
        # Create indices for each class
        self.class_indices = {cls: np.nonzero(self.labels == cls)[0] for cls in self.classes_to_return}

    def __iter__(self):

        batch = []
        for cls in self.classes_to_return:
            if len(self.class_indices[cls]):
                batch.extend(np.random.choice(self.class_indices[cls], self.samples_per_class, False))

        return iter([batch]) 

    def __len__(self):
        return len(self.classes_to_return)*self.samples_per_class
class DummyDS(Dataset):

    def __init__(self, data, labels) -> None:
        super().__init__()
        self.data = data
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]

class ConcatDatasetWithLabels(ConcatDataset):
    """Concatenated datasets with labels. Used to mix validation and training data."""
    def __init__(self, datasets: list[MultiChannelCSVDataset]):
        super().__init__(datasets)
        # Merge all label lists
        self.labels = []
        for d in datasets:
            self.labels.extend(d.labels)
        self.labels = torch.tensor(self.labels, device="cpu")

    def __getitem__(self, idx):
        # Handle iterable indexing (e.g., list, tuple, np.ndarray, torch.Tensor)
        if hasattr(idx, "__iter__") and not isinstance(idx, (str, bytes)):
            return torch.stack([self[i][0] for i in idx]), torch.stack([self[i][1] for i in idx]), 

        return super(ConcatDatasetWithLabels, self).__getitem__(idx)

def split_dataset_with_labels(dataset, train_ratio=0.8, seed=None):
    """
    Split a dataset into train/test subsets while keeping the `labels` field.
    Returns two custom Subset-like datasets that each have a `.labels` attribute.
    """
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)

    n = len(dataset)
    indices = torch.randperm(n).tolist()
    n_train = int(train_ratio * n)
    
    train_indices = indices[:n_train]
    val_indices = indices[n_train:]

    # Create subset views
    train_subset = Subset(dataset, train_indices)
    val_subset = Subset(dataset, val_indices)

    # Attach corresponding labels
    if hasattr(dataset, "labels"):
        train_subset.labels = [dataset.labels[i] for i in train_indices]
        val_subset.labels = [dataset.labels[i] for i in val_indices]

    return train_subset, val_subset

def load_dataset_pose(classes_to_exclude, integer=False, signed=False, mixed=False):
    """load the pose dataset."""

    train_ds = MultiChannelCSVDataset(set_type='train', classes_to_exclude=classes_to_exclude, signed=signed, integer=integer)
    val_ds = MultiChannelCSVDataset(set_type='val', classes_to_exclude=classes_to_exclude, signed=signed, integer=integer)
    if not mixed:
        return train_ds, val_ds
    else:
        train_ds1, val_ds1 = split_dataset_with_labels(train_ds, 0.8)
        train_ds2, val_ds2 = split_dataset_with_labels(val_ds, 0.2)

        train_dataset = ConcatDatasetWithLabels([train_ds1, train_ds2])
        val_dataset = ConcatDatasetWithLabels([val_ds1, val_ds2])

        return train_dataset, val_dataset

def load_dataset_gesture(classes_to_exclude, integer=False, signed=False, mixed=False):
    """Load the hand dataset."""

    train_ds = MultiChannelCSVDataset(root_dir = DATA_DIR_GESTURE, calibration_path_hand=CALIBRATION_GESTURE_PATH_HAND, calibration_path_covered=CALIBRATION_GESTURE_PATH_COVERED, set_type='train', classes_to_exclude=classes_to_exclude, signed=signed, integer=integer)
    val_ds = MultiChannelCSVDataset(root_dir = DATA_DIR_GESTURE, calibration_path_hand=CALIBRATION_GESTURE_PATH_HAND, calibration_path_covered=CALIBRATION_GESTURE_PATH_COVERED, set_type='val', classes_to_exclude=classes_to_exclude, signed=signed, integer=integer)
    if not mixed:
        return train_ds, val_ds
    else:
        train_ds1, val_ds1 = split_dataset_with_labels(train_ds, 0.8)
        train_ds2, val_ds2 = split_dataset_with_labels(val_ds, 0.2)

        train_dataset = ConcatDatasetWithLabels([train_ds1, train_ds2])
        val_dataset = ConcatDatasetWithLabels([val_ds1, val_ds2])

        return train_dataset, val_dataset
