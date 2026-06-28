#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "numpy>=2.2.6",
#   "pytorch-triton-rocm>=2.1.0",
#   "torch==2.11+rocm7.2; sys_platform == 'linux'",
#   "triton-rocm>=3.0.0rc1",
# ]
#
# [tool.uv.sources]
# torch = [
#   { index = "pytorch-rocm", marker = "sys_platform == 'linux'" },
# ]
# pytorch-triton-rocm = [
#   { index = "pytorch-rocm", marker = "sys_platform == 'linux'" },
# ]
# triton-rocm = [
#   { index = "pytorch-rocm", marker = "sys_platform == 'linux'" },
# ]
#
# [[tool.uv.index]]
# name = "pytorch-rocm"
# url = "https://download.pytorch.org/whl/rocm7.2"
# explicit = true
# ///
import torch
import torch.nn.functional as F


def finite_report(name, tensor):
    finite = torch.isfinite(tensor)
    finite_count = finite.sum().item()
    nan_count = torch.isnan(tensor).sum().item()
    inf_count = torch.isinf(tensor).sum().item()
    print(
        f"{name}: shape={tuple(tensor.shape)} dtype={tensor.dtype}"
        f" device={tensor.device} finite={finite_count}/{tensor.numel()}"
        f" nan={nan_count} inf={inf_count}"
    )
    return finite_count == tensor.numel()


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.use_deterministic_algorithms(True)

    print(f"torch={torch.__version__}")
    print(f"torch.version.cuda={torch.version.cuda}")
    print(f"torch.version.hip={getattr(torch.version, 'hip', None)}")
    print(f"device={device}")
    if device.type == "cuda":
        print(f"gpu={torch.cuda.get_device_name(device)}")

    torch.manual_seed(1111)
    x = torch.randn(2048, 512, device=device, requires_grad=True)
    weight = torch.ones(512, device=device, requires_grad=True)
    bias = torch.zeros(512, device=device, requires_grad=True)

    y = F.layer_norm(x, (512,), weight, bias)

    torch.manual_seed(1112)
    y.backward(torch.randn_like(y))

    ok = finite_report("weight.grad", weight.grad)
    ok = finite_report("bias.grad", bias.grad) and ok
    if not ok:
        raise SystemExit("native layer_norm backward produced non-finite grads")


if __name__ == "__main__":
    main()
