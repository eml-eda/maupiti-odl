import os
import random

import numpy as np
import optuna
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
from src.training.evaluate import evaluate_N_shots
from src.training.finetune import finetune
from src.training.model import Backbone
from src.training.parse_args import \
    classes_to_exclude as get_classes_to_exclude
from src.training.parse_args import device as get_device
from src.training.parse_args import parse_args
from src.training.utils import TrainingStats


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# 1. Define an objective function to be maximized.
def objective(trial):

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
    train_labels = [train_ds[i][1].cpu().item() for i in range(len(train_ds))]

    train_idx, val_idx = train_test_split(
        np.arange(len(train_labels)),
        test_size=0.2,
        stratify=train_labels)

    train_subset = Subset(train_ds, train_idx)
    train_subset.labels = train_ds.labels[train_idx]
    val_subset = Subset(train_ds, val_idx)
    val_subset.labels = train_ds.labels[val_idx]


    args.num_filters1 = trial.suggest_categorical("num_filters1", [1, 2, 4, 8, 16, 32])
    args.num_filters2 = trial.suggest_categorical("num_filters2", [1, 2, 4, 8, 16, 32])
    args.num_filters3 = trial.suggest_categorical("num_filters3", [1, 2, 4, 8, 16, 32])
    args.kernel_size = trial.suggest_categorical("kernel_size", [1, 2, 3])
    args.pool_size = trial.suggest_categorical("pool_size", [1, 2])


    # pretrain
    backbone = Backbone.load(args).to(device)

    if not args.nofinetune:
        # finetune
        print("-----FINETUNING-----")
        backbone.train()
        backbone = finetune(
            backbone, args.num_epochs, args.patience, args.optimizer, args.lr,
            stats.path, args.verbose, train_subset, val_subset, stats, args.loss, args.margin,
            args.n_query, args.n_support, "backbone.pth", stats.finetune)

        if not args.no_eval:
            backbone.eval()
            print("-----EVALUATING FINETUNED BACKBONE-----")
            conf_mat_computed = False
            for N_shot in args.N_shots:
                evaluate_N_shots(
                    backbone, N_shot, train_ds, val_subset, classes_to_include, len(classes_to_include) + len(classes_to_exclude), device, stats.dist_name,
                    args.batch_size, args.prototype_size, stats.accuracies_inc["finetune"], stats.f1_inc["finetune"], True
                )
            for N_shot in args.N_shots:
                ncm = evaluate_N_shots(
                    backbone, N_shot, train_ds_all, val_subset, None, len(classes_to_include) + len(classes_to_exclude), device, stats.dist_name,
                    args.batch_size, args.prototype_size, stats.accuracies_all["finetune"], stats.f1_all["finetune"], False
                )
            import copy
            val_acc = copy.deepcopy(stats.accuracies_all["finetune"][N_shot])
            
            for N_shot in args.N_shots:
                evaluate_N_shots(
                    backbone, N_shot, train_ds_all, test_ds_all, None, len(classes_to_include) + len(classes_to_exclude), device, stats.dist_name,
                    args.batch_size, args.prototype_size, stats.accuracies_all["finetune"], stats.f1_all["finetune"], False
                )
            trial.set_user_attr("test_accuracy", stats.accuracies_all["finetune"][N_shot])
            trial.set_user_attr("test_f1", stats.f1_all["finetune"][N_shot])
    stats.save()


    return val_acc, count_parameters(backbone)

# 3. Create a study object and optimize the objective function.
study = optuna.create_study(
    directions=["maximize", "minimize"],
    storage="sqlite:///bayesian_optimization/experiments.db",
    load_if_exists=True,
    study_name="bayesian_optimization",
)
study.optimize(objective, n_trials=250)

fig = optuna.visualization.plot_pareto_front(study)
fig.write_html("pareto_front_bayesian_optimization.html")
