#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "pytorch-triton-rocm>=2.1.0; sys_platform == 'linux'",
#   "torch>=2.12.1",
#   "triton-rocm>=3.0.0rc1; sys_platform == 'linux'",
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
import os

import torch
import torch.nn.functional as F


def parse_dtype(name):
    dtypes = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }
    return dtypes[name]


def summarize(name, tensor):
    if tensor is None:
        print(f"{name}: None")
        return True
    with torch.no_grad():
        t = tensor.detach()
        msg = f"{name}: shape={tuple(t.shape)} dtype={t.dtype} device={t.device}"
        if t.numel() == 0:
            print(msg + " empty")
            return True
        if t.is_floating_point():
            finite = torch.isfinite(t)
            finite_count = finite.sum().item()
            nan_count = torch.isnan(t).sum().item()
            inf_count = torch.isinf(t).sum().item()
            msg += (
                f" finite={finite_count}/{t.numel()}"
                f" nan={nan_count} inf={inf_count}"
            )
            if finite_count:
                finite_t = t[finite].float()
                msg += (
                    f" min={finite_t.min().item():.6g}"
                    f" max={finite_t.max().item():.6g}"
                    f" mean={finite_t.mean().item():.6g}"
                )
            print(msg)
            return finite_count == t.numel()
        print(msg + f" min={t.min().item()} max={t.max().item()}")
        return True


def native_layer_norm(x, weight, bias, eps):
    return F.layer_norm(x, (x.size(-1),), weight, bias, eps)


def native_cast_layer_norm(x, weight, bias, eps):
    y = F.layer_norm(
        x.float(), (x.size(-1),),
        weight.float() if weight is not None else None,
        bias.float() if bias is not None else None,
        eps)
    return y.to(dtype=x.dtype)


def manual_layer_norm(x, weight, bias, eps):
    x32 = x.float()
    mean = x32.mean(dim=-1, keepdim=True)
    centered = x32 - mean
    var = centered.pow(2).mean(dim=-1, keepdim=True)
    y = centered * torch.rsqrt(var + eps)
    y = y * weight.float() + bias.float()
    return y.to(dtype=x.dtype)


def make_tensors(args, device, dtype):
    param_dtype = dtype if args.param_dtype == "same" else parse_dtype(args.param_dtype)
    torch.manual_seed(args.seed)
    x = torch.randn(
        args.seq_len, args.batch_size, args.d_model,
        device=device, dtype=torch.float32)
    x = (x * args.input_scale + args.input_offset).to(dtype).requires_grad_()
    weight = torch.empty(args.d_model, device=device, dtype=torch.float32)
    weight.normal_(1.0, args.weight_std)
    weight = weight.to(param_dtype).requires_grad_()
    bias = torch.zeros(args.d_model, device=device, dtype=param_dtype).requires_grad_()
    return x, weight, bias


def run_case(args, impl, loss_kind, device, dtype):
    x, weight, bias = make_tensors(args, device, dtype)
    layer_norms = {
        "native": native_layer_norm,
        "native_cast": native_cast_layer_norm,
        "manual": manual_layer_norm,
    }
    layer_norm = layer_norms[impl]

    print(
        f"\nCASE impl={impl} loss={loss_kind} dtype={dtype}"
        f" param_dtype={weight.dtype} loss_scale={args.loss_scale:g}")
    y = layer_norm(x, weight, bias, args.eps)
    forward_ok = summarize("forward y", y)

    if loss_kind == "gradout":
        torch.manual_seed(args.seed + 1)
        grad_out = torch.randn_like(y.float()) * args.grad_scale
        grad_out = grad_out * args.loss_scale
        torch.autograd.backward(y, grad_out.to(dtype=y.dtype))
        loss_ok = True
    else:
        torch.manual_seed(args.seed + 2)
        proj_weight = torch.empty(
            args.vocab_size, args.d_model, device=device, dtype=torch.float32)
        proj_weight.normal_(0.0, args.proj_std)
        proj_weight = proj_weight.to(dtype)
        logits = F.linear(y, proj_weight).float()
        target = torch.randint(
            0, args.vocab_size,
            (args.seq_len * args.batch_size,),
            device=device)
        log_prob = F.log_softmax(logits.reshape(-1, args.vocab_size), dim=-1)
        losses = F.nll_loss(log_prob, target, reduction="none")
        loss_ok = summarize("losses", losses)
        (losses.mean() * args.loss_scale).backward()
    if args.loss_scale != 1.0:
        if x.grad is not None:
            x.grad.div_(args.loss_scale)
        if weight.grad is not None:
            weight.grad.div_(args.loss_scale)
        if bias.grad is not None:
            bias.grad.div_(args.loss_scale)

    x_grad_ok = summarize("x.grad", x.grad)
    weight_grad_ok = summarize("weight.grad", weight.grad)
    bias_grad_ok = summarize("bias.grad", bias.grad)
    ok = forward_ok and loss_ok and x_grad_ok and weight_grad_ok and bias_grad_ok
    print(f"RESULT impl={impl} loss={loss_kind}: {'OK' if ok else 'BAD'}")
    return ok


def main():
    parser = argparse.ArgumentParser(
        description="Standalone ROCm/PyTorch LayerNorm backward NaN repro")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", default="float32",
                        choices=["float32", "fp32", "float16", "fp16", "bfloat16", "bf16"])
    parser.add_argument("--param_dtype", default="same",
                        choices=["same", "float32", "fp32", "float16", "fp16", "bfloat16", "bf16"],
                        help="dtype for LayerNorm weight/bias; 'same' matches --dtype")
    parser.add_argument("--seq_len", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--d_model", type=int, default=512)
    parser.add_argument("--vocab_size", type=int, default=16388)
    parser.add_argument("--eps", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=1111)
    parser.add_argument("--input_scale", type=float, default=1.0)
    parser.add_argument("--input_offset", type=float, default=0.0)
    parser.add_argument("--weight_std", type=float, default=0.02)
    parser.add_argument("--grad_scale", type=float, default=1e-3)
    parser.add_argument("--loss_scale", type=float, default=1.0)
    parser.add_argument("--proj_std", type=float, default=0.02)
    parser.add_argument("--impl", nargs="+", default=["native", "manual"],
                        choices=["native", "native_cast", "manual"])
    parser.add_argument("--loss", nargs="+", default=["gradout", "nll"],
                        choices=["gradout", "nll"])
    parser.add_argument("--no_deterministic", action="store_true")
    args = parser.parse_args()

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(not args.no_deterministic)

    device = torch.device(args.device)
    dtype = parse_dtype(args.dtype)

    print(f"torch={torch.__version__}")
    print(f"torch.version.cuda={torch.version.cuda}")
    print(f"torch.version.hip={getattr(torch.version, 'hip', None)}")
    print(f"device={device} dtype={dtype}")
    if device.type == "cuda":
        print(f"gpu={torch.cuda.get_device_name(device)}")

    all_ok = True
    for impl in args.impl:
        for loss_kind in args.loss:
            all_ok = run_case(args, impl, loss_kind, device, dtype) and all_ok

    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
