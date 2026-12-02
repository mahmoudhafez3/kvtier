"""Does this PyTorch build run on the node's GPU? Prints facts, exits non-zero on failure."""
import sys

import torch

print("torch", torch.__version__, "cuda", torch.version.cuda)
print("cuda available:", torch.cuda.is_available())
if not torch.cuda.is_available():
    sys.exit(2)
print("device:", torch.cuda.get_device_name(0), "capability", torch.cuda.get_device_capability(0))
print("compiled arch list:", torch.cuda.get_arch_list())
print("bf16 supported:", torch.cuda.is_bf16_supported())
x = torch.randn(2048, 2048, device="cuda", dtype=torch.float16)
y = (x @ x).float().sum().item()
print("fp16 matmul ok, checksum finite:", y == y)
p = torch.empty(1 << 30, dtype=torch.uint8, pin_memory=True)  # 1 GiB pinned: needs unlimited memlock
print("pinned 1 GiB ok:", p.is_pinned())
sys.exit(0)
