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


from pathlib import Path
from copy import deepcopy
import os

from torch.utils.data import DataLoader, Subset

from src.training.parse_args import parse_args, device as get_device, classes_to_exclude as get_classes_to_exclude
from src.training.dataset import load_dataset_pose, load_dataset_gesture
from src.training.utils import TrainingStats
from src.training.pretrain import pretrain
from src.training.finetune import finetune
from src.training.evaluate import confusion_mat, evaluate_N_shots
from src.training.model import Backbone, PoseModel
from src.training.quantize import make_qinfo, quantize, integerize
from src.compiler.parser import parse_graph
from sklearn.model_selection import train_test_split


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

# pretrain
if not args.nopretrain:
    print("-----PRETRAINING-----")
    backbone = Backbone.load(args).to(device)
    pm = PoseModel(backbone, args.dropout_rate, len(classes_to_include) + len(classes_to_exclude)).to(device)
    print(pm.backbone.conv1.weight[-1])  # sanity check for reproducibility
    backbone = pretrain(pm, args.num_epochs, args.patience, args.optimizer, args.lr, args.batch_size, args.verbose, train_subset, val_subset, stats).backbone

    if not args.no_eval:
        backbone.eval()
        print("-----EVALUATING PRETRAINED BACKBONE-----")
        for N_shot in args.N_shots:
            evaluate_N_shots(
                backbone, N_shot, train_ds, test_ds, classes_to_include, len(classes_to_include) + len(classes_to_exclude), device, stats.dist_name,
                args.batch_size, args.prototype_size, stats.accuracies_inc["pretrain"], stats.f1_inc["pretrain"], True
            )
        for N_shot in args.N_shots:
            evaluate_N_shots(
                backbone, N_shot, train_ds_all, test_ds_all, None, len(classes_to_include) + len(classes_to_exclude), device, stats.dist_name,
                args.batch_size, args.prototype_size, stats.accuracies_all["pretrain"], stats.f1_all["pretrain"], False
            )

else:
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
                backbone, N_shot, train_ds, test_ds, classes_to_include, len(classes_to_include) + len(classes_to_exclude), device, stats.dist_name,
                args.batch_size, args.prototype_size, stats.accuracies_inc["finetune"], stats.f1_inc["finetune"], True
            )
        for N_shot in args.N_shots:
            ncm = evaluate_N_shots(
                backbone, N_shot, train_ds_all, test_ds_all, None, len(classes_to_include) + len(classes_to_exclude), device, stats.dist_name,
                args.batch_size, args.prototype_size, stats.accuracies_all["finetune"], stats.f1_all["finetune"], False
            )
            # Compute the confusion matrix with all shots.
            conf_mat_computed = True
            fig = confusion_mat(ncm, DataLoader(test_ds_all, args.batch_size), device, args.gesture)
            fig.savefig(stats.path / f"confusion_matrix_all_{N_shot}shots.pdf", bbox_inches="tight")
            fig.savefig(stats.path / f"confusion_matrix_all_{N_shot}shots.png", bbox_inches="tight")

elif args.nopretrain:
    backbone = Backbone.load(args).to(device)

print("-----QUANTIZING-----")
qinfo = make_qinfo(val_subset, backbone)

backbone.train()
quant_backbone = quantize(deepcopy(backbone), stats, qinfo).eval().to(device)
# evaluate the quantized backbone
quant_backbone.eval()

if not args.no_eval:
    backbone.eval()
    print("-----EVALUATING MPS-----")
    for N_shot in args.N_shots:
        evaluate_N_shots(
            quant_backbone, N_shot, train_ds, test_ds, classes_to_include, len(classes_to_include) + len(classes_to_exclude), device, stats.dist_name,
            args.batch_size, args.prototype_size, stats.accuracies_inc["mps"], stats.f1_inc["mps"], True
        )
    for N_shot in args.N_shots:
        evaluate_N_shots(
            quant_backbone, N_shot, train_ds_all, test_ds_all, None, len(classes_to_include) + len(classes_to_exclude), device, stats.dist_name,
            args.batch_size, args.prototype_size, stats.accuracies_all["mps"], stats.f1_all["mps"], False
        )

# QAT if args.QAT
if args.qat:
    print("-----QUANTIZATION AWARE FINETUNING-----")
    quant_backbone.train()
    quant_backbone = finetune(
        quant_backbone, args.num_epochs, args.patience, args.optimizer, args.lr,
        stats.path, args.verbose, train_subset, val_subset, stats, args.loss, args.margin,
        args.n_query, args.n_support, "qat_backbone.pth", stats.qat)

    if not args.no_eval:
        quant_backbone.eval()
        print("-----EVALUATING QATED BACKBONE-----")
        for N_shot in args.N_shots:
            evaluate_N_shots(
                quant_backbone, N_shot, train_ds, test_ds, classes_to_include, len(classes_to_include) + len(classes_to_exclude), device, stats.dist_name,
                args.batch_size, args.prototype_size, stats.accuracies_inc["qat"], stats.f1_inc["qat"], True
            )
        for N_shot in args.N_shots:
            evaluate_N_shots(
                quant_backbone, N_shot, train_ds_all, test_ds_all, None, len(classes_to_include) + len(classes_to_exclude), device, stats.dist_name,
                args.batch_size, args.prototype_size, stats.accuracies_all["qat"], stats.f1_all["qat"], False
            )

print("-----INTEGERIZING MODEL-----")

train_ds_all, test_ds_all = load_dataset((), True, True, mixed=args.mixed)
if classes_to_exclude == ():
    train_ds, test_ds = train_ds_all, test_ds_all
else:
    train_ds, test_ds = load_dataset(classes_to_exclude, True, True, mixed=args.mixed)

rmv = False
int_backbone, data_ = integerize(deepcopy(quant_backbone), test_ds_all, train_ds, stats, rmv, "dumped_features", 100, args.verbose)


if not args.no_eval:
    int_backbone.eval()
    print("-----EVALUATING FULL INT-----")
    for N_shot in args.N_shots:
        evaluate_N_shots(
            int_backbone, N_shot, train_ds, test_ds, classes_to_include, len(classes_to_include) + len(classes_to_exclude), device, stats.dist_name,
            args.batch_size, args.prototype_size, stats.accuracies_inc["int"], stats.f1_inc["int"], True
        )
    for N_shot in args.N_shots:
        evaluate_N_shots(
            int_backbone, N_shot, train_ds_all, test_ds_all, None, len(classes_to_include) + len(classes_to_exclude), device, stats.dist_name,
            args.batch_size, args.prototype_size, stats.accuracies_all["int"], stats.f1_all["int"], False
        )

float_activations = []
mps_activations = []
int_activations = []

def hook(module, out, name, lis):
    # print(name, module)
    try:
        scale_factor = (2**module.precision - 1) / (module.clip_val_sup.data[0] - module.clip_val_inf.data[0] + 1e-3)
        out /= scale_factor
    except AttributeError:
        try:
            out *= module.scale / 2**module.shift
        except AttributeError:
            pass
    lis.append((name, out.reshape(-1)[:10].tolist()))

for name, module in backbone.named_modules():
    module.register_forward_hook(lambda self, in_, out, name=name, lis=float_activations, module=module : hook(module, out, name, lis))

for name, module in quant_backbone.named_modules(): 
    module.register_forward_hook(lambda self, in_, out, name=name, lis=mps_activations, module=module : hook(module, out, name, lis))

for name, module in int_backbone.named_modules(): 
    module.register_forward_hook(lambda self, in_, out, name=name, lis=int_activations, module=module : hook(module, out, name, lis))

backbone(data0)
quant_backbone(data0)
int_backbone(data0*127)


import json
with open(stats.path / "float_activations.json", 'w') as f:
    json.dump(float_activations, f, indent=1)

with open(stats.path / "mps_activations.json", 'w') as f:
    json.dump(mps_activations, f, indent=1)

with open(stats.path / "int_activations.json", 'w') as f:
    json.dump(int_activations, f, indent=1)

print("Exporting to C.")


dist = stats.dist_name
if args.angalt and dist == "angular":
    dist = "angular2"
elif dist == "angular":
    dist = "angular1"

memory = parse_graph(
    stats.path,
    spike_template_dir="src/compiler/spike/templates",
    maupiti_template_dir="src/compiler/maupiti/templates",
    data_dir=stats.path / "dumped_features",
    spike_dir = stats.path / "spike",
    maupiti_dir = stats.path / "maupiti",
    dist=dist,
    calibration_dir="datasets/gesture/calibration_gesture"
)

stats.memory = memory

stats.save()

