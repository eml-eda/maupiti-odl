import os
import random

import numpy as np
import torch

seed = int(os.environ.get('SEED', 0))
print("Using seed", seed)
os.environ['PYTHONHASHSEED'] = str(seed)
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True)


import os
from pathlib import Path

from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset

from src.training.dataset import load_dataset_gesture, load_dataset_pose
from src.training.evaluate import evaluate
from src.training.model import Backbone, PoseModel
from src.training.parse_args import \
    classes_to_exclude as get_classes_to_exclude
from src.training.parse_args import device as get_device
from src.training.parse_args import parse_args
from src.training.pretrain import pretrain
from src.training.utils import TrainingStats

args = parse_args()
if not args.verbose:
    import warnings
    warnings.filterwarnings("ignore")

load_dataset = load_dataset_gesture if args.gesture else load_dataset_pose

device = get_device(args)
save_dir = Path(args.path)
classes_to_exclude, classes_to_include = get_classes_to_exclude(args)

train_ds_all, test_ds_all = load_dataset((), mixed=args.mixed)
if classes_to_exclude:
    train_ds, test_ds = load_dataset(classes_to_exclude, mixed=args.mixed)
else:
    train_ds, test_ds = train_ds_all, test_ds_all

stats = TrainingStats(args)
g = torch.Generator()
g.manual_seed(seed)
dl = DataLoader(train_ds_all, batch_size=1024, shuffle=True, generator=g)
for data, label in dl:
    break

data0 = data[0, :, :].reshape(1, 1, 16, 16).to(stats.device)


os.makedirs(stats.path, exist_ok=True)
# visualize_samples_by_class(train_ds_all, 5, 1, save_dir / "samples.pdf")
train_labels = [train_ds[i][1].cpu().item() for i in range(len(train_ds))]

train_idx, val_idx = train_test_split(
    np.arange(len(train_labels)),
    test_size=0.2,
    stratify=train_labels)

train_subset = Subset(train_ds, train_idx)
train_subset.labels = train_ds.labels[train_idx]
val_subset = Subset(train_ds, val_idx)
val_subset.labels = train_ds.labels[val_idx]

backbone = Backbone.load(args).to(device)
pm = PoseModel(backbone, args.dropout_rate, len(classes_to_include) + len(classes_to_exclude)).to(device)
backbone = pretrain(pm, args.num_epochs, args.patience, args.optimizer, args.lr, args.batch_size, args.verbose, train_subset, val_subset, stats).backbone
pm = pm.load(args)

test_acc = evaluate(pm, DataLoader(test_ds_all, args.batch_size), stats.device)[0]
print("Test accuracy: ", test_acc)

