from pathlib import Path
from datetime import datetime
import torch

# training constants
INPUT_HEIGHT = 16
INPUT_WIDTH = 16
DATA_DIR_POSE = Path("datasets/pose/dataset_pose").absolute()
DATA_DIR_GESTURE = Path("datasets/gesture/dataset_gesture").absolute()

NOW = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
SAVE_DIR = Path("maupiti_models") / NOW
CALIBRATION_POSE_PATH_COVERED = Path("datasets/pose/calibration_pose") / "output_covered.csv"
CALIBRATION_POSE_PATH_HAND = Path("datasets/pose/calibration_pose") / "output_hand.csv"
CALIBRATION_GESTURE_PATH_COVERED = Path("datasets/gesture/calibration_gesture") / "output_covered.csv"
CALIBRATION_GESTURE_PATH_HAND = Path("datasets/gesture/calibration_gesture") / "output_hand.csv"

VERBOSE = 1

N_CLASSES = 5
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
# DEVICE = "cpu"

# training parameters
DROPOUT_RATE = 0.44
LR = 0.01
NUM_FILTERS1 = 8
NUM_FILTERS2 = 8
NUM_FILTERS3= 8
KERNEL_SIZE = 3
POOL_SIZE = 2
DENSE_UNITS = 8
BATCH_SIZE = 64
OPITMIZE_NAME = "Adam" # or "SGD"
PATIENCE = 10

N_QUERY = 30
N_SUPPORT = 10

SEED = 42

GESTURE_CLASSES = ['00_fist', '01_horn', '02_index', '03_shaka', '04_thumbdown', '05_thumbup', '06_wristdown', '07_wristup', '08_open']
POSE_CLASSES = ['00_empty', '01_standing', '02_botharms', '03_rightarm', '04_leftarm']