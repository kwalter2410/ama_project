"""Environment check for the AMA project. Run: python check_env.py"""
import importlib
import platform
import sys

print(f"Python      : {sys.version.split()[0]}  ({sys.executable})")
print(f"OS          : {platform.platform()}")

# 1) PyTorch + GPU
import torch

print(f"torch       : {torch.__version__}  (built for CUDA {torch.version.cuda})")
cuda_ok = torch.cuda.is_available()
print(f"CUDA available: {cuda_ok}")
if cuda_ok:
    print(f"GPU         : {torch.cuda.get_device_name(0)}")
    vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"VRAM        : {vram:.1f} GB")
    # a small matrix product on the GPU, to make sure kernels actually run
    a = torch.randn(1000, 1000, device="cuda")
    print(f"GPU matmul  : OK (sum = {(a @ a).sum().item():.2f})")

# 2) Remaining libraries
for name in ["numpy", "pandas", "scipy", "sklearn", "xgboost", "lightgbm",
             "catboost", "optuna", "scikit_posthocs", "shap", "ucimlrepo",
             "matplotlib", "seaborn", "yaml", "tqdm"]:
    try:
        mod = importlib.import_module(name)
        print(f"{name:<16}: {getattr(mod, '__version__', 'ok')}")
    except Exception as e:  # noqa: BLE001
        print(f"{name:<16}: LỖI -> {e}")

# 3) Seed: two runs with the same seed must give the same numbers
torch.manual_seed(42)
x1 = torch.rand(3)
torch.manual_seed(42)
x2 = torch.rand(3)
print(f"Seed reproducible: {torch.equal(x1, x2)}")
