#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "apex; sys_platform == 'linux'",
#   "ninja; sys_platform == 'linux'",
#   "packaging",
#   "pytorch-triton-rocm>=2.1.0; sys_platform == 'linux'",
#   "setuptools",
#   "torch>=2.12.1",
#   "triton-rocm>=3.0.0rc1; sys_platform == 'linux'",
#   "wheel",
# ]
#
# [tool.uv.sources]
# apex = [
#   { git = "https://github.com/ROCm/apex.git", marker = "sys_platform == 'linux'" },
# ]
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
#
# [tool.uv.extra-build-dependencies]
# apex = ["ninja", "packaging", "setuptools", "torch", "wheel"]
# ///
import argparse
import os

import torch
import torch.nn as nn
import torch.nn.functional as F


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
        finite = torch.isfinite(t)
        finite_count = finite.sum().item()
        nan_count = torch.isnan(t).sum().item()
        inf_count = torch.isinf(t).sum().item()
        msg += f" finite={finite_count}/{t.numel()} nan={nan_count} inf={inf_count}"
        if finite_count:
            finite_t = t[finite].float()
            msg += (
                f" min={finite_t.min().item():.6g}"
                f" max={finite_t.max().item():.6g}"
                f" mean={finite_t.mean().item():.6g}"
            )
        print(msg)
        return finite_count == t.numel()


class ManualLayerNorm(nn.LayerNorm):
    def forward(self, inp):
        x = inp.float()
        mean = x.mean(dim=-1, keepdim=True)
        centered = x - mean
        var = centered.pow(2).mean(dim=-1, keepdim=True)
        out = centered * torch.rsqrt(var + self.eps)
        if self.weight is not None:
            out = out * self.weight.float()
        if self.bias is not None:
            out = out + self.bias.float()
        return out.type_as(inp)


class Block(nn.Module):
    def __init__(self, d_model, d_inner, impl):
        super().__init__()
        self.ff1 = nn.Linear(d_model, d_inner)
        self.ff2 = nn.Linear(d_inner, d_model)
        if impl == "native":
            self.layer_norm = nn.LayerNorm(d_model)
        elif impl == "manual":
            self.layer_norm = ManualLayerNorm(d_model)
        else:
            raise ValueError(impl)

    def forward(self, x):
        h = self.ff2(torch.relu(self.ff1(x)))
        return self.layer_norm(x + h)


class ReproModel(nn.Module):
    def __init__(self, vocab_size, d_model, d_inner, layers, impl):
        super().__init__()
        self.blocks = nn.ModuleList(
            [Block(d_model, d_inner, impl) for _ in range(layers)])
        self.out = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return self.out(x)


def init_weights(model, init_std):
    for module in model.modules():
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, 0.0, init_std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.normal_(module.weight, 1.0, init_std)
            nn.init.zeros_(module.bias)


def check_model(model, label, max_reports):
    ok = True
    reports = 0
    for name, param in model.named_parameters():
        for kind, tensor in (("param", param), ("grad", param.grad)):
            if tensor is None:
                continue
            with torch.no_grad():
                good = torch.isfinite(tensor).all().item()
            if good:
                continue
            ok = False
            if max_reports <= 0 or reports < max_reports:
                summarize(f"{label} {kind} {name}", tensor)
                reports += 1
    return ok


def main():
    parser = argparse.ArgumentParser(
        description="Small Apex AMP O2 LayerNorm backward NaN repro")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--impl", nargs="+", default=["native", "manual"],
                        choices=["native", "manual"])
    parser.add_argument("--seq_len", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--d_model", type=int, default=512)
    parser.add_argument("--d_inner", type=int, default=2048)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--vocab_size", type=int, default=16388)
    parser.add_argument("--init_std", type=float, default=0.013)
    parser.add_argument("--lr", type=float, default=7.9e-5)
    parser.add_argument("--adam_eps", type=float, default=1e-9)
    parser.add_argument("--seed", type=int, default=1111)
    parser.add_argument("--opt_level", default="O2")
    parser.add_argument("--no_apex", action="store_true")
    parser.add_argument("--fused_adam", action="store_true",
                        help="use apex.optimizers.FusedAdam instead of torch.optim.Adam")
    parser.add_argument("--max_reports", type=int, default=20)
    args = parser.parse_args()

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    device = torch.device(args.device)

    print(f"torch={torch.__version__}")
    print(f"torch.version.cuda={torch.version.cuda}")
    print(f"torch.version.hip={getattr(torch.version, 'hip', None)}")
    print(f"device={device}")
    if device.type == "cuda":
        print(f"gpu={torch.cuda.get_device_name(device)}")

    apex = None
    if not args.no_apex:
        import apex as apex_module
        apex = apex_module
        print(f"apex={apex}")

    all_ok = True
    for impl in args.impl:
        print(f"\nCASE impl={impl} apex={not args.no_apex} opt_level={args.opt_level}")
        torch.manual_seed(args.seed)
        model = ReproModel(
            args.vocab_size, args.d_model, args.d_inner, args.layers, impl).to(device)
        init_weights(model, args.init_std)
        if apex is not None and args.fused_adam:
            optimizer = apex.optimizers.FusedAdam(
                model.parameters(), lr=args.lr,
                betas=(0.0, 0.9999), eps=args.adam_eps)
        else:
            optimizer = torch.optim.Adam(
                model.parameters(), lr=args.lr,
                betas=(0.0, 0.9999), eps=args.adam_eps)
        if apex is not None:
            model, optimizer = apex.amp.initialize(
                model, optimizer, opt_level=args.opt_level)

        param = next(model.parameters())
        x = torch.randn(
            args.seq_len, args.batch_size, args.d_model,
            device=device, dtype=param.dtype)
        target = torch.randint(
            0, args.vocab_size,
            (args.seq_len * args.batch_size,),
            device=device)

        optimizer.zero_grad()
        logits = model(x)
        summarize("forward logits", logits)
        log_prob = F.log_softmax(
            logits.float().reshape(-1, args.vocab_size), dim=-1)
        losses = F.nll_loss(log_prob, target, reduction="none")
        summarize("losses", losses)
        loss = losses.mean().type_as(logits)
        if apex is not None:
            with apex.amp.scale_loss(loss, optimizer) as scaled_loss:
                scaled_loss.backward()
        else:
            loss.backward()

        ok = check_model(model, "after backward", args.max_reports)
        print(f"RESULT impl={impl}: {'OK' if ok else 'BAD'}")
        all_ok = ok and all_ok

    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
