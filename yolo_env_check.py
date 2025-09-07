# yolo_env_check.py
import sys, subprocess, platform
import torch
import numpy as np

print("=== Python/OS ===")
print("Python:", sys.version)
print("OS:", platform.platform())

print("\n=== PyTorch ===")
print("torch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("CUDA device count:", torch.cuda.device_count())
    print("Current device:", torch.cuda.current_device())
    print("Device name:", torch.cuda.get_device_name(0))

print("\n=== NumPy ===")
print("numpy:", np.__version__)

print("\n=== nvidia-smi ===")
try:
    out = subprocess.check_output(["nvidia-smi"], stderr=subprocess.STDOUT, text=True, shell=True)
    print(out)
except Exception as e:
    print("nvidia-smi not found or failed:", e)

print("\nOK: 环境检查完成。若上方显示 CUDA available=True，即可进行训练。")
