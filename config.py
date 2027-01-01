from pathlib import Path
import torch


PROJECT_ROOT = Path(__file__).resolve().parent

DATASET_DIR = PROJECT_ROOT / "datasets"
CONTENT_DIR = DATASET_DIR / "content"
STYLE_DIR = DATASET_DIR / "style"

CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
LOG_DIR = PROJECT_ROOT / "logs"


# Image and training configuration
IMAGE_SIZE = 256
RESIZE_SIZE = 512

BATCH_SIZE = 8
LEARNING_RATE = 1e-4
EPOCHS = 10

# AdaIN configuration
ALPHA = 1.0

# VGG19 relu4_1 feature index
VGG_LAYER = 20

# Loss configuration
CONTENT_WEIGHT = 1.0
STYLE_WEIGHT = 10.0

# Runtime
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Deployment
APP_TITLE = "AdaIN Neural Style Transfer"

APP_DESCRIPTION = (
    "Transform your photographs using the artistic style "
    "of another image with Adaptive Instance Normalization."
)

