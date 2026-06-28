#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "torch==2.12.1+rocm7.2; sys_platform == 'linux'",
#   "triton-rocm==3.7.1; sys_platform == 'linux'",
# ]
#
# [tool.uv.sources]
# torch = [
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
import torch.nn as nn
import torch.nn.functional as F


def summarize(name, tensor):
    t = tensor.detach()
    finite = torch.isfinite(t)
    finite_count = finite.sum().item()
    nan_count = torch.isnan(t).sum().item()
    inf_count = torch.isinf(t).sum().item()
    msg = (
        f"{name}: shape={tuple(t.shape)} dtype={t.dtype} device={t.device}"
        f" finite={finite_count}/{t.numel()} nan={nan_count} inf={inf_count}"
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


class ManualLayerNorm(nn.LayerNorm):
    def forward(self, x):
        x32 = x.float()
        mean = x32.mean(dim=-1, keepdim=True)
        centered = x32 - mean
        var = centered.square().mean(dim=-1, keepdim=True)
        y = centered * torch.rsqrt(var + self.eps)
        y = y * self.weight.float() + self.bias.float()
        return y.to(dtype=x.dtype)


def make_layer_norm(d_model, manual):
    return ManualLayerNorm(d_model) if manual else nn.LayerNorm(d_model)


def rel_shift(x):
    zero_pad = torch.zeros(
        (x.size(0), 1, *x.size()[2:]), device=x.device, dtype=x.dtype)
    x_padded = torch.cat([zero_pad, x], dim=1)
    x_padded = x_padded.view(x.size(1) + 1, x.size(0), *x.size()[2:])
    return x_padded[1:].view_as(x)


class TinyTxLBlock(nn.Module):
    def __init__(self, args, manual_layer_norm):
        super().__init__()
        self.n_head = args.n_head
        self.d_head = args.d_head
        self.scale = 1 / (args.d_head ** 0.5)
        self.r_bias_scale = (args.d_model ** 0.5) / self.scale

        self.q_net = nn.Linear(args.d_model, args.n_head * args.d_head, bias=False)
        self.kv_net = nn.Linear(args.d_model, 2 * args.n_head * args.d_head, bias=False)
        self.o_net = nn.Linear(args.n_head * args.d_head, args.d_model, bias=False)
        self.attn_layer_norm = make_layer_norm(args.d_model, manual_layer_norm)

        self.r_emb = nn.Parameter(torch.empty(args.seq_len, args.n_head, args.d_head))
        self.r_w_bias = nn.Parameter(torch.empty(args.n_head, args.d_head))
        self.r_bias = nn.Parameter(torch.empty(args.seq_len, args.n_head))

        self.ff1 = nn.Linear(args.d_model, args.d_inner)
        self.ff2 = nn.Linear(args.d_inner, args.d_model)
        self.ff_layer_norm = make_layer_norm(args.d_model, manual_layer_norm)

    def forward(self, w):
        qlen, bsz = w.shape[:2]
        klen = qlen

        q = self.q_net(w).view(qlen, bsz, self.n_head, self.d_head)
        k, v = torch.chunk(self.kv_net(w), 2, dim=-1)
        k = k.view(klen, bsz, self.n_head, self.d_head)
        v = v.view(klen, bsz, self.n_head, self.d_head)

        ac = torch.einsum("ibnd,jbnd->ijbn", q + self.r_w_bias[None], k)
        b = torch.einsum("ibnd,jnd->ijbn", q, self.r_emb)
        d = self.r_bias[None, :, None] * self.r_bias_scale
        attn_score = (ac + rel_shift(b + d)) * self.scale

        mask = torch.triu(
            w.new_ones(qlen, klen), diagonal=1).bool()[:, :, None, None]
        attn_prob = F.softmax(attn_score.masked_fill(mask, -float("inf")), dim=1)

        attn_vec = torch.einsum("ijbn,jbnd->ibnd", attn_prob, v)
        attn_vec = attn_vec.contiguous().view(qlen, bsz, self.n_head * self.d_head)
        x = self.attn_layer_norm(w + self.o_net(attn_vec))

        ff = self.ff2(F.relu(self.ff1(x)))
        return self.ff_layer_norm(x + ff)


class Repro(nn.Module):
    def __init__(self, args, manual_layer_norm):
        super().__init__()
        self.block = TinyTxLBlock(args, manual_layer_norm)
        self.out = nn.Linear(args.d_model, args.vocab_size)

    def forward(self, x):
        return self.out(self.block(x)[-1:])


def init_weights(model, init_std):
    for module in model.modules():
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, 0.0, init_std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.normal_(module.weight, 1.0, init_std)
            nn.init.zeros_(module.bias)
    for name, param in model.named_parameters():
        if name.endswith("r_emb") or name.endswith("r_w_bias"):
            nn.init.normal_(param, 0.0, init_std)
        elif name.endswith("r_bias"):
            nn.init.zeros_(param)


def run_case(args, manual_layer_norm):
    label = "manual LayerNorm" if manual_layer_norm else "native nn.LayerNorm"
    print(f"\nCASE {label}")
    torch.manual_seed(args.seed)

    model = Repro(args, manual_layer_norm).to(args.device)
    init_weights(model, args.init_std)

    x = torch.randn(
        args.seq_len, args.batch_size, args.d_model,
        device=args.device, dtype=torch.float32)
    target = torch.randint(
        0, args.vocab_size, (args.batch_size,), device=args.device)

    logits = model(x)
    log_prob = F.log_softmax(logits.reshape(-1, args.vocab_size), dim=-1)
    losses = F.nll_loss(log_prob, target, reduction="none")

    forward_ok = summarize("logits", logits)
    loss_ok = summarize("losses", losses)

    losses.mean().backward()

    grad_ok = True
    for name, param in model.named_parameters():
        if "layer_norm" in name and param.grad is not None:
            grad_ok = summarize(f"grad {name}", param.grad) and grad_ok

    ok = forward_ok and loss_ok and grad_ok
    print(f"RESULT {label}: {'OK' if ok else 'BAD'}")
    return ok


def main():
    parser = argparse.ArgumentParser(
        description="Minimal ROCm/PyTorch nn.LayerNorm backward NaN repro")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seq_len", type=int, default=32)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--d_model", type=int, default=512)
    parser.add_argument("--d_inner", type=int, default=2048)
    parser.add_argument("--n_head", type=int, default=8)
    parser.add_argument("--d_head", type=int, default=64)
    parser.add_argument("--vocab_size", type=int, default=16388)
    parser.add_argument("--init_std", type=float, default=0.013)
    parser.add_argument("--seed", type=int, default=1111)
    args = parser.parse_args()
    args.device = torch.device(args.device)

    torch.use_deterministic_algorithms(True)

    print(f"torch={torch.__version__}")
    print(f"torch.version.cuda={torch.version.cuda}")
    print(f"torch.version.hip={getattr(torch.version, 'hip', None)}")
    print(f"device={args.device}")
    if args.device.type == "cuda":
        print(f"gpu={torch.cuda.get_device_name(args.device)}")

    native_ok = run_case(args, manual_layer_norm=False)
    manual_ok = run_case(args, manual_layer_norm=True)

    if not native_ok and manual_ok:
        raise SystemExit("native nn.LayerNorm backward produced non-finite grads")
    if not native_ok or not manual_ok:
        raise SystemExit("unexpected non-finite result")


if __name__ == "__main__":
    main()
