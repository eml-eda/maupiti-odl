import argparse
from typing import Literal
from pathlib import Path
from datetime import datetime
from src.training.constants import *

def parse_args() -> argparse.Namespace:
    """Pars the arguments of the script."""

    argparser = argparse.ArgumentParser()
    argparser.add_argument("--verbose", "-v", action = 'store_true')
    argparser.add_argument('--exclude', '-e', default=[], nargs='+', type=int)
    argparser.add_argument('--num_epochs', type=int, default=100)
    argparser.add_argument('--patience', type=int, default=10)
    argparser.add_argument('--loss', '-l', default='ETL', choices=['EPL', 'APL', 'ATL', 'ETL', 'MPL', 'MTL'])
    argparser.add_argument('--margin', '-m',type=float, default=50.)
    argparser.add_argument('--nopretrain', '-np', action='store_true') # pretrain
    argparser.add_argument('--N_shots', default=[0], nargs='+', type=int)
    argparser.add_argument('--prototype_size', '-p', type=int, default=64)
    NOW = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    SAVE_DIR = Path("maupiti_models") / NOW
    argparser.add_argument('--path', default=SAVE_DIR, type=str)
    argparser.add_argument('--dropout_rate', type=float, default=DROPOUT_RATE)
    argparser.add_argument('--num_filters1', type=int, default=NUM_FILTERS1)
    argparser.add_argument('--num_filters2', type=int, default=NUM_FILTERS2)
    argparser.add_argument('--num_filters3', type=int, default=NUM_FILTERS3)
    argparser.add_argument('--seed', type=int, default=SEED)
    argparser.add_argument('--batch_size', type=int, default=BATCH_SIZE)
    argparser.add_argument('--kernel_size', type=int, default=KERNEL_SIZE)
    argparser.add_argument('--device', default='auto', choices=['cuda', 'cpu', 'auto'])
    argparser.add_argument('--pool_size', type=int, default=POOL_SIZE)
    argparser.add_argument('-qat', action='store_true') # quantize aware training
    argparser.add_argument('--optimizer', default="Adam", choices=['Adam', 'SGD'])
    argparser.add_argument('--lr', type=float, default=LR)
    argparser.add_argument('--n_query', type=int, default=N_QUERY)
    argparser.add_argument('--n_support', type=int, default=N_SUPPORT)
    argparser.add_argument('--nofinetune', '-nf', action='store_true') # finetune
    argparser.add_argument('--replay', action='store_true') # replay when replaying
    argparser.add_argument('--mixed', action='store_true') # mix dataset
    argparser.add_argument('--angalt', action='store_true') # alternative angular distance implementation
    argparser.add_argument('--gesture', action='store_true') # Pose dataset vs gesture dataset
    argparser.add_argument('--no_eval', '-nv', action='store_true') # skip evaluations
    argparser.add_argument("--cv_folds", type=int, default=0)
    argparser.add_argument("--training_target", type=str, choices=["all", "last_layer", "new_neuron"])

    args = argparser.parse_args()
    return args

def device(args: argparse.Namespace) -> Literal['cuda', 'cpu']:
    """Get the device specified from the script parameters."""
    device = args.device
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    return device

def classes_to_exclude(args: argparse.Namespace):
    """
    Get the classes to be excluded and included from the script parameters.
    
    Returns:
    - classes_to_exclude: tuple[str], the tuple of all excluded classes, named
    - classes_to_include: tuple[int], the tupl of all included classes, through their indices.
    """
    classes_to_exclude = []
    classes_to_include = []
    if args.gesture:
        cls_list = GESTURE_CLASSES
    else:
        cls_list = POSE_CLASSES
    for i, cls in enumerate(cls_list):
        rank = cls[0:2]
        if int(rank) in args.exclude:
            classes_to_exclude.append(cls)
        else:
            classes_to_include.append(i)
    return tuple(classes_to_exclude), tuple(classes_to_include)
