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
import argparse

import torch
import torch.nn.functional as F


DTYPES = {
    "fp32": torch.float32,
    "float32": torch.float32,
    "fp16": torch.float16,
    "float16": torch.float16,
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
}


def manual_layer_norm(x, weight, bias, eps):
    x32 = x.float()
    mean = x32.mean(dim=-1, keepdim=True)
    centered = x32 - mean
    var = centered.square().mean(dim=-1, keepdim=True)
    y = centered * torch.rsqrt(var + eps)
    y = y * weight.float() + bias.float()
    return y.to(x.dtype)


def tensor_status(tensor):
    finite = torch.isfinite(tensor)
    finite_count = finite.sum().item()
    nan_count = torch.isnan(tensor).sum().item()
    inf_count = torch.isinf(tensor).sum().item()
    first_bad = "-"
    if finite_count != tensor.numel():
        first_bad = torch.nonzero(~finite.flatten(), as_tuple=False)[0].item()
    return finite_count, nan_count, inf_count, first_bad


def max_abs_diff(a, b):
    return (a.detach().float() - b.detach().float()).abs().max().item()


def make_tensor(rows, features, dtype, device, seed, source):
    torch.manual_seed(seed)
    if source == "cpu":
        return torch.randn(rows, features).to(device=device, dtype=dtype)
    return torch.randn(rows, features, device=device, dtype=dtype)


def compute_grads(args, rows, features, dtype_name, impl, source):
    dtype = DTYPES[dtype_name]
    x = make_tensor(rows, features, dtype, args.device, args.seed, source)
    grad_out = make_tensor(rows, features, dtype, args.device, args.seed + 1, source)
    x.requires_grad_()
    weight = torch.ones(features, device=args.device, dtype=dtype, requires_grad=True)
    bias = torch.zeros(features, device=args.device, dtype=dtype, requires_grad=True)

    if impl == "native":
        y = F.layer_norm(x, (features,), weight, bias, args.eps)
    else:
        y = manual_layer_norm(x, weight, bias, args.eps)
    y.backward(grad_out)
    if args.device.type == "cuda":
        torch.cuda.synchronize(args.device)
    return y, x.grad, weight.grad, bias.grad


def run_case(args, rows, features, dtype_name, impl, deterministic, source):
    torch.use_deterministic_algorithms(deterministic)

    y, x_grad, weight_grad, bias_grad = compute_grads(
        args, rows, features, dtype_name, impl, source)

    tensors = {
        "y": y,
        "x.grad": x_grad,
        "weight.grad": weight_grad,
        "bias.grad": bias_grad,
    }
    ok = True
    parts = []
    for name, tensor in tensors.items():
        finite_count, nan_count, inf_count, first_bad = tensor_status(tensor)
        ok = ok and finite_count == tensor.numel()
        parts.append(
            f"{name}={finite_count}/{tensor.numel()}"
            f" nan={nan_count} inf={inf_count} first_bad={first_bad}"
        )

    label = (
        f"rows={rows} features={features} dtype={dtype_name}"
        f" impl={impl} deterministic={deterministic}"
        f" rng={source}"
    )
    print(f"{'OK ' if ok else 'BAD'} {label} | " + " | ".join(parts))
    return ok


def run_compare(args, rows, features, dtype_name, deterministic, source):
    torch.use_deterministic_algorithms(deterministic)
    native = compute_grads(args, rows, features, dtype_name, "native", source)
    manual = compute_grads(args, rows, features, dtype_name, "manual", source)

    names = ("y", "x.grad", "weight.grad", "bias.grad")
    parts = [
        f"{name}_max_abs_diff={max_abs_diff(native_tensor, manual_tensor):.6g}"
        for name, native_tensor, manual_tensor in zip(names, native, manual)
    ]
    ok = True
    for native_tensor in native:
        ok = ok and torch.isfinite(native_tensor).all().item()
    for native_tensor, manual_tensor in zip(native, manual):
        ok = ok and torch.allclose(
            native_tensor.float(), manual_tensor.float(),
            rtol=args.compare_rtol, atol=args.compare_atol,
            equal_nan=False)

    label = (
        f"rows={rows} features={features} dtype={dtype_name}"
        f" deterministic={deterministic} rng={source}"
        f" rtol={args.compare_rtol:g} atol={args.compare_atol:g}"
    )
    print(f"{'OK ' if ok else 'BAD'} compare {label} | " + " | ".join(parts))
    return ok


def main():
    parser = argparse.ArgumentParser(
        description="ROCm LayerNorm backward diagnostic sweep")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--rows", nargs="+", type=int,
                        default=[1, 64, 128, 256, 512, 1024, 1536, 2048, 4096])
    parser.add_argument("--features", nargs="+", type=int,
                        default=[128, 256, 512, 1024])
    parser.add_argument("--dtype", nargs="+", default=["fp32"],
                        choices=sorted(DTYPES))
    parser.add_argument("--impl", nargs="+", default=["native", "manual"],
                        choices=["native", "manual"])
    parser.add_argument("--deterministic", nargs="+", default=["on"],
                        choices=["on", "off"])
    parser.add_argument("--rng", nargs="+", default=["device"],
                        choices=["device", "cpu"])
    parser.add_argument("--eps", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=1111)
    parser.add_argument("--compare", action="store_true",
                        help="compare native LayerNorm against manual LayerNorm")
    parser.add_argument("--compare_atol", type=float, default=1e-4)
    parser.add_argument("--compare_rtol", type=float, default=1e-4)
    args = parser.parse_args()
    args.device = torch.device(args.device)

    print(f"torch={torch.__version__}")
    print(f"torch.__file__={torch.__file__}")
    print(f"torch.version.git_version={torch.version.git_version}")
    print(f"torch.version.cuda={torch.version.cuda}")
    print(f"torch.version.hip={getattr(torch.version, 'hip', None)}")
    print(f"device={args.device}")
    if args.device.type == "cuda":
        print(f"gpu={torch.cuda.get_device_name(args.device)}")
        print(f"arch_list={torch.cuda.get_arch_list()}")
        props = torch.cuda.get_device_properties(args.device)
        print(f"device_properties={props}")

    all_ok = True
    for dtype_name in args.dtype:
        for deterministic_name in args.deterministic:
            deterministic = deterministic_name == "on"
            for source in args.rng:
                for rows in args.rows:
                    for features in args.features:
                        if args.compare:
                            case_ok = run_case(
                                args, rows, features, dtype_name, "native",
                                deterministic, source)
                            all_ok = case_ok and all_ok
                            case_ok = run_compare(
                                args, rows, features, dtype_name,
                                deterministic, source)
                            all_ok = case_ok and all_ok
                        else:
                            for impl in args.impl:
                                case_ok = run_case(
                                    args, rows, features, dtype_name, impl,
                                    deterministic, source)
                                all_ok = case_ok and all_ok

    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
