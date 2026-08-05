import json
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


import time
import os
import copy

from torch.utils.data import DataLoader, Subset
from torch import nn, optim
from sklearn.model_selection import train_test_split
from collections import Counter, defaultdict
from src.training.parse_args import parse_args, device as get_device, classes_to_exclude as get_classes_to_exclude
from src.training.dataset import load_dataset_gesture, load_dataset_pose, FewShotSampler
from src.training.utils import TrainingStats
from src.training.pretrain import pretrain
from src.training.evaluate import evaluate
from src.training.model import Backbone, PoseModel


@torch.no_grad()
def per_class_accuracy(model, dataloader, device=None):
    """
    Computes per-class accuracy.

    Args:
        model (torch.nn.Module): trained model
        dataloader (torch.utils.data.DataLoader): evaluation dataloader
        device (torch.device or str, optional): device for evaluation

    Returns:
        dict: {class_label: accuracy}
    """
    model.eval()

    if device is not None:
        model.to(device)

    correct_per_class = defaultdict(int)
    total_per_class = defaultdict(int)

    for inputs, targets in dataloader:
        if device is not None:
            inputs = inputs.to(device)
            targets = targets.to(device)

        outputs = model(inputs)
        preds = outputs.argmax(dim=1)

        for target, pred in zip(targets, preds):
            target = target.item()
            total_per_class[target] += 1
            if pred.item() == target:
                correct_per_class[target] += 1

    per_class_acc = {
        cls: (correct_per_class[cls] / total_per_class[cls], total_per_class[cls])
        for cls in total_per_class
    }

    return per_class_acc



def add_neuron(pm: PoseModel):
    old_fc = pm.fc2
    in_features = old_fc.in_features
    out_features = old_fc.out_features

    new_fc = nn.Linear(in_features, out_features + 1)

    with torch.no_grad():
        new_fc.weight[:-1] = old_fc.weight
        new_fc.bias[:-1] = old_fc.bias

    pm.fc2 = new_fc


def build_stage_train_loader(stage_idx, args, train_ds_all, classes_to_include, n_shot):
    all_labels = sorted(label.item() for label in train_ds_all.labels.cpu().unique())
    excluded_labels = [label for label in all_labels if label not in classes_to_include]

    if stage_idx > len(excluded_labels):
        raise ValueError(f"Requested stage {stage_idx} but only found {len(excluded_labels)} excluded classes")

    if args.replay:
        stage_classes = (*classes_to_include, *args.exclude[:stage_idx])
    else:
        stage_classes = [excluded_labels[stage_idx - 1]]

    return DataLoader(
        train_ds_all,
        batch_sampler=FewShotSampler(train_ds_all.labels.cpu(), n_shot, stage_classes),
    )


def validate_suffix_exclusions(classes_to_include, classes_to_exclude, requested_exclusions):
    if not classes_to_exclude:
        return

    expected = list(range(len(classes_to_include)))
    actual = list(classes_to_include)
    if actual != expected:
        raise ValueError(
            "train_replay.py only supports excluding a suffix of class indices "
            "because the initial classifier uses compact labels. "
            f"Received excluded classes {requested_exclusions}, leaving included class "
            f"indices {actual}. Use exclusions like -e 4 or -e 3 4, "
            "or add label remapping before using non-suffix exclusions."
        )


def configure_training_stage(pm, args):
    sanity_check = copy.copy(pm.backbone.conv1.weight[-1])
    add_neuron(pm)
    pm = pm.to(device)
    assert torch.equal(sanity_check, pm.backbone.conv1.weight[-1]), "Backbone weights have changed after adding a neuron!"

    gradient_mask_weights = None
    gradient_mask_bias = None

    if args.training_target == "all":
        params = pm.parameters()
        target_sanity = None
    elif args.training_target == "last_layer":
        params = pm.fc2.parameters()
        target_sanity = copy.copy(pm.backbone.fc1.weight[-1])
    elif args.training_target == "new_neuron":
        gradient_mask_weights = torch.zeros_like(pm.fc2.weight)
        gradient_mask_weights[-1] = 1.0
        gradient_mask_bias = torch.zeros_like(pm.fc2.bias)
        gradient_mask_bias[-1] = 1.0
        params = pm.fc2.parameters()
        target_sanity = copy.copy(pm.fc2.weight[-2])
    else:
        raise ValueError(f"Unsupported training target: {args.training_target}")

    criterion = nn.CrossEntropyLoss()
    if args.optimizer == "Adam":
        optimizer = optim.Adam(params, lr=args.lr)
    else:
        optimizer = optim.SGD(params, lr=args.lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.3, patience=10)

    return pm, criterion, optimizer, scheduler, gradient_mask_weights, gradient_mask_bias, target_sanity


def run_incremental_stage(pm, stage_num, history, train_loader, val_loader, test_all_loader, args, stats):
    pm, criterion, optimizer, scheduler, gradient_mask_weights, gradient_mask_bias, sanity_check = configure_training_stage(pm, args)

    print(f"=== {['SECOND', 'THIRD', 'FOURTH'][stage_num - 2]} TRAINING PHASE ===")
    label_counter = Counter()
    for _, labels in train_loader:
        label_counter.update(labels.cpu().tolist())
    print(f"- Training set: {label_counter}")
    with open(f"{args.path}/training_distribution_stage{stage_num}.json", "w") as fp:
        json.dump(label_counter, fp)

    label_counter = Counter()
    for _, labels in val_loader:
        label_counter.update(labels.cpu().tolist())
    print(f"- Validation set: {label_counter}")
    with open(f"{args.path}/val_distribution_stage{stage_num}.json", "w") as fp:
        json.dump(label_counter, fp)

    history.add(None, evaluate(pm, val_loader, stats.device)[0], evaluate(pm, train_loader, stats.device)[0])
    if args.verbose:
        print(f"Epoch  0/{args.num_epochs}, Train Acc: {history.train_acc[0]:.4f}, Val Acc: {history.val_acc[0]:.4f}")

    for epoch in range(1, args.num_epochs + 1):
        t0 = time.time()
        pm.train()
        running_loss = 0.0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(stats.device), labels.to(stats.device)
            optimizer.zero_grad()
            outputs = pm(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            if args.training_target == "new_neuron":
                pm.fc2.weight.grad = pm.fc2.weight.grad * gradient_mask_weights
                pm.fc2.bias.grad = pm.fc2.bias.grad * gradient_mask_bias
            optimizer.step()
            running_loss += loss.item()

        running_loss /= len(train_loader)

        train_acc = evaluate(pm, train_loader, stats.device)[0]
        val_acc = evaluate(pm, val_loader, stats.device)[0]
        scheduler.step(val_acc)
        dur = time.time() - t0
        if args.verbose:
            print(f"Epoch {str(epoch):>2}/{args.num_epochs}, Loss: {running_loss:.4f}, Train Acc: {train_acc:.4f}, Val Acc: {val_acc:.4f}, Epoch Duration: {dur:.2f} s, Learning Rate: {scheduler.get_last_lr()[-1]:.6f}")
        history.add(running_loss, val_acc, train_acc)

    if args.training_target == "last_layer":
        assert torch.equal(sanity_check, pm.backbone.fc1.weight[-1]), "Other weights have changed during fine-tuning!"
    elif args.training_target == "new_neuron":
        assert torch.equal(sanity_check, pm.fc2.weight[-2]), "Other weights have changed during fine-tuning!"

    with open(f"{args.path}/per_class_accuracy_stage{stage_num}.json", "w") as fp:
        json.dump(per_class_accuracy(pm, test_all_loader), fp)

    return pm


args = parse_args()
device = get_device(args)

load_dataset = load_dataset_gesture if args.gesture else load_dataset_pose
initial_classes_to_exclude, initial_classes_to_include = get_classes_to_exclude(args)
if len(initial_classes_to_exclude) > 3:
    raise ValueError("train_replay.py supports up to 3 excluded classes")
validate_suffix_exclusions(initial_classes_to_include, initial_classes_to_exclude, args.exclude)
train_ds_all, test_ds_all = load_dataset(())

for cexc, classes_to_exclude in enumerate([()]):
    for cls in classes_to_exclude:
        rank = cls[0:2]
        setattr(args, f"exclude{rank}", True)
    classes_to_exclude, classes_to_include = get_classes_to_exclude(args)
    if len(classes_to_exclude) > 3:
        raise ValueError("train_replay.py supports up to 3 excluded classes")
    validate_suffix_exclusions(classes_to_include, classes_to_exclude, args.exclude)
    train_ds, test_ds = load_dataset(classes_to_exclude)

    train_labels = [train_ds[i][1].cpu().item() for i in range(len(train_ds))]

    train_idx, val_idx = train_test_split(
        np.arange(len(train_labels)),
        random_state=seed,
        test_size=0.2,
        stratify=train_labels)

    train_subset = Subset(train_ds, train_idx)
    train_subset.labels = train_ds.labels[train_idx]
    val_subset = Subset(train_ds, val_idx)
    val_subset.labels = train_ds.labels[val_idx]

    initial_path = args.path

    for N_shot in args.N_shots:
        args.path = f"{initial_path}/run-seed{seed}-nshots{N_shot}-{args.training_target}-{'replay' if args.replay else 'no_replay'}-epochs{args.num_epochs}"
        stats = TrainingStats(args)
        os.makedirs(stats.path, exist_ok=True)

        backbone = Backbone.load(args).to(device)
        pm = PoseModel(backbone, args.dropout_rate, len(classes_to_include)).to(device)

        test_all_loader = DataLoader(test_ds_all, batch_size=args.batch_size, shuffle=False)
        val_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

        print("=== FIRST TRAINING PHASE ===")
        print(f"- Training set: {Counter([el.item() for el in train_subset.labels])}")
        with open(f"{args.path}/training_distribution_stage1.json", "w") as fp:
            json.dump(Counter([el.item() for el in train_subset.labels]), fp)
        print(f"- Validation set: {Counter([el.item() for el in val_subset.labels])}")
        with open(f"{args.path}/val_distribution_stage1.json", "w") as fp:
            json.dump(Counter([el.item() for el in val_subset.labels]), fp)
        pretrain(pm, args.num_epochs, args.patience, args.optimizer, args.lr, args.batch_size, args.verbose, train_subset, val_subset, stats)
        pm = PoseModel.load(args)

        with open(f"{args.path}/per_class_accuracy_stage1.json", "w") as fp:
            json.dump(per_class_accuracy(pm, test_all_loader), fp)

        stage_histories = {
            1: stats.finetune,
            2: stats.finetune2,
            3: stats.finetune3,
        }
        for stage_idx in range(1, len(classes_to_exclude) + 1):
            train_loader = build_stage_train_loader(stage_idx, args, train_ds_all, classes_to_include, N_shot)
            pm = run_incremental_stage(
                pm,
                stage_num=stage_idx + 1,
                history=stage_histories[stage_idx],
                train_loader=train_loader,
                val_loader=val_loader,
                test_all_loader=test_all_loader,
                args=args,
                stats=stats,
            )

        stats.save()
