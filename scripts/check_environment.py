import sys
import platform
import torch
import torchvision
import gradio

print("=" * 55)
print("       AdaIN Neural Style Transfer")
print("       Environment Diagnostics")
print("=" * 55)

print(f"Python       : {sys.version.split()[0]}")
print(f"Platform     : {platform.platform()}")
print(f"PyTorch      : {torch.__version__}")
print(f"Torchvision  : {torchvision.__version__}")
print(f"Gradio       : {gradio.__version__}")

print("-" * 55)

if torch.cuda.is_available():
    print("CUDA         : Available")
    print(f"GPU          : {torch.cuda.get_device_name(0)}")
    print(f"VRAM         : {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
else:
    print("CUDA         : Not available")
    print("Runtime      : CPU")

print("-" * 55)

# Verify tensor operations
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tensor = torch.randn(1, 3, 256, 256).to(device)
print(f"Tensor test  : {tensor.shape}")
print(f"Device test  : {tensor.device}")

print("=" * 55)
print("Environment check completed successfully.")
