import random
import copy
import os
import torch
from torch.utils.data import DataLoader
from plinio.methods import MPS
from plinio.methods.mps import get_default_qinfo
from plinio.methods.mps.quant.backends import Backend, integerize_arch
from plinio.methods.mps.quant.backends.maupiti import MAUPITIExporter
from plinio.methods.mps.quant.quantizers.dummy import DummyQuantizer
from src.training.constants import *
from src.training.utils import TrainingStats
from src.training.model import Backbone, NearestClassMean
from src.training.dataset import MultiChannelCSVDataset
from src.training.dataset import FewShotSampler
import torch.nn.functional as F
SEED = 42

def make_qinfo(val_ds: torch.utils.data.Dataset = None, backbone: torch.nn.Module = None):
    """
    This function makes the qinfo dict for the backbone, by getting a batch of data through the forward pass and computing the maximum and minimum
    of the activation. This is used to set the clip_val parameters of the PACT quantizers.
    """
    qinfo = get_default_qinfo((8,), (8,))
    # qinfo['input_default']['quantizer'] = PACTActSigned
    # qinfo['input_default']['kwargs'] = {'init_clip_val_inf': -1.0, 'init_clip_val_sup': +1.0}
    if val_ds is not None and backbone is not None:

        val_loader_all = DataLoader(val_ds, 1024, True)

        for data, label in val_loader_all:
            break

        qinfo['input_1'] = copy.deepcopy(qinfo['input_default'])
        qinfo['input_1']['output'] = copy.deepcopy(qinfo['layer_default']['output'])
        qinfo['input_1']['output']['kwargs']['init_clip_val'] = data.abs().max().item()
        qinfo['input_1']['weight'] = copy.deepcopy(qinfo['layer_default']['weight'])
        qinfo['input_1']['bias'] = copy.deepcopy(qinfo['layer_default']['bias'])

        # ICI: hey, besoin d'un unsigned pactact et pas d'un pactact.

        act0 = F.relu(backbone._modules["bn1"](backbone._modules["conv1"](data))) # batchnorm(conv2d(input))

        qinfo['conv1'] = copy.deepcopy(qinfo['input_default'])
        qinfo['conv1']['output'] = copy.deepcopy(qinfo['layer_default']['output'])
        qinfo['conv1']['output']['kwargs']['init_clip_val'] = act0.max().item()
        qinfo['conv1']['weight'] = copy.deepcopy(qinfo['layer_default']['weight'])
        qinfo['conv1']['bias'] = copy.deepcopy(qinfo['layer_default']['bias'])

        act2 = F.relu(backbone._modules["bn2"](backbone._modules["conv2"](act0))) # batchnorm(conv2d(act0))
        qinfo['conv2'] = copy.deepcopy(qinfo['input_default'])
        qinfo['conv2']['output'] = copy.deepcopy(qinfo['layer_default']['output'])
        qinfo['conv2']['output']['kwargs']['init_clip_val'] = act2.max().item()
        qinfo['conv2']['weight'] = copy.deepcopy(qinfo['layer_default']['weight'])
        qinfo['conv2']['bias'] = copy.deepcopy(qinfo['layer_default']['bias'])

        act4 = backbone._modules["pool1"](act2) # maxpool(act2)
        act5 = F.relu(backbone._modules["bn3"](backbone._modules["conv3"](act4))) # batchnorm(conv2d(act4))
        qinfo['conv3'] = copy.deepcopy(qinfo['input_default'])
        qinfo['conv3']['output'] = copy.deepcopy(qinfo['layer_default']['output'])
        qinfo['conv3']['output']['kwargs']['init_clip_val'] = act5.max().item()
        qinfo['conv3']['weight'] = copy.deepcopy(qinfo['layer_default']['weight'])
        qinfo['conv3']['bias'] = copy.deepcopy(qinfo['layer_default']['bias'])

        act8 = backbone._modules["flatten"](backbone._modules["pool2"](act5)) # flatten(maxpool(act5))
        act9 = backbone._modules["fc1"](act8)
        qinfo['fc1'] = copy.deepcopy(qinfo['input_default'])
        qinfo['fc1']['output'] = copy.deepcopy(qinfo['layer_default']['output'])
        qinfo['fc1']['output']['kwargs']['init_clip_val'] = act9.max().item()
        qinfo['fc1']['weight'] = copy.deepcopy(qinfo['layer_default']['weight'])
        qinfo['fc1']['bias'] = copy.deepcopy(qinfo['layer_default']['bias'])

    return qinfo

def quantize(backbone: Backbone, stats: TrainingStats, qinfo: dict):
    """Turn the model into a MPS, ready for QAT."""
    
    # create a MPS() instance
    mps_model = MPS(copy.deepcopy(backbone), input_shape=(1, INPUT_WIDTH, INPUT_HEIGHT), qinfo=qinfo).to(stats.device)
    mps_model = copy.deepcopy(mps_model)
    quant_model = mps_model.export().to(stats.device)
    # in_quantizer = quant_model._modules['x_input_quantizer'].out_quantizer
    # in_quantizer.clip_val_inf.requires_grad = False
    # in_quantizer.clip_val_sup.requires_grad = False
    return quant_model

def integerize(
        quant_model: torch.nn.Module,
        val_ds_all: MultiChannelCSVDataset,
        train_ds: MultiChannelCSVDataset,
        stats: TrainingStats,
        remove_input_quantizer: bool = True, 
        export_path: str = "dump_features",
        test_samples = 100,
        verbose: bool = False,
    ) -> tuple[torch.nn.Module, torch.Tensor]:
    """Turn the model into a full integer version and export its features."""

    # convert the model to full-integer, compiler-compliant format
    full_int_model = integerize_arch(copy.deepcopy(quant_model), Backend.MAUPITI, backend_kwargs={'shift_pos': 16},
                                            remove_input_quantizer=remove_input_quantizer).to(stats.device)

    if not remove_input_quantizer:
        full_int_model._modules['x_input_quantizer'].out_quantizer = DummyQuantizer(8)

    # export to onnx (after making a copy of the model to avoid destroying it).
    single_batch_shape = (1, INPUT_HEIGHT, INPUT_WIDTH)
    exporter = MAUPITIExporter()

    # DUMP FEATURES FOR TESTING
    os.makedirs(f"{stats.path}/{export_path}", exist_ok=True)
    # look for a non-empty sample:
    classes: dict[int, list] = {}
    for i, sample in enumerate(val_ds_all):
        cl = int(sample[1])
        if cl in classes:
            classes[cl].append(i)
        else:
            classes[cl] = [i]
    idx = random.sample(classes[2], 1)

    val_dl = DataLoader(val_ds_all, batch_sampler=FewShotSampler(val_ds_all.labels, test_samples // len(val_ds_all.labels.unique())))
    for samples, labels in val_dl:
        break

    # compute the prototypes and evaluate the model on some samples.
    ncm = NearestClassMean(full_int_model, stats.params["model"]['prototype_size'], stats.dist_name, len(val_ds_all.labels.unique())).to(stats.device)
    ncm.train_(DataLoader(train_ds))
    preds = torch.argmax(ncm(samples), 1)
    labels: torch.Tensor
    if verbose: 
        print("preds:", preds, "expected:", labels)
    print(f"Correct: {(preds == labels).sum().item()}, Total: {len(preds)}")

    # export the model features to create the C files to be compiled.
    exporter.dump_features(
        full_int_model,
        val_ds_all[idx][0].to(stats.device),  # shape: (1, 1, 16, 16)
        ncm.muK.cpu(),  # shape: (5, 64)
        ncm.cK.cpu(),  # shape: (5,)
        samples,  # shape: (100, 1, 16, 16)
        labels,  # shape: (100,)
        f"{stats.path}/{export_path}"
    )

    # export to onnx.
    exporter.export(copy.deepcopy(full_int_model), single_batch_shape, stats.path)

    return full_int_model, val_ds_all[idx][0].to(stats.device)
