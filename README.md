# MAUPITI: On-Device Prototype-Based Learning on a Smart Infrared Sensor

This repository contains the training code used to study prototype-based
learning on the MAUPITI infrared sensors. Datasets are available in `./datasets`.

- baseline classifiers, run with `train_replay.py`;
- NCM classifiers, run with `train.py` directly or through the helper scripts.

## Environment Setup

Clone the repository:

```bash
git clone https://github.com/eml-eda/maupiti-odl.git
cd maupiti-odl
```

Create and activate a Python virtual environment from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The project also depends on the 
[PLiNIO](https://github.com/eml-eda/plinio) library. Install it in the same virtual
environment, for example by cloning it next to this repository:

```bash
cd ..
git clone https://github.com/eml-eda/plinio.git
cd maupiti-odl
python -m pip install -e ../plinio
```

## Datasets

The repository includes datasets for two tasks, namely pose and gesture recognition, at:

- `datasets/pose/dataset_pose`, used by default;
- `datasets/gesture/dataset_gesture`, selected with `--gesture`.


## Trainings

### Replay Baseline

Use `train_replay.py` to train the linear-classifier baseline with or without
replay. 

Useful replay options:

- `--training_target all`: update all model parameters during each stage.
- `--training_target last_layer`: update only the final classifier layer.
- `--training_target new_neuron`: update only the newly added classifier output.

An example script to launch the training of the baselines is provided at `scripts/launch_baselines.sh`

