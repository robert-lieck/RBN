"""
Timing of the batched particle inside pass
==========================================

Forward and forward+backward time per sequence of :func:`rbnet.neural.batched_inside` for random inputs, on CPU or GPU.
Run as ``python experiments/neural_rbn/neural_rbn_benchmark.py [--device cuda]``.
"""
import argparse
from time import perf_counter

import torch

from rbnet.neural import ParticleRBN, batched_inside


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--grad-checkpoint", action="store_true", help="gradient checkpointing per span length")
    parser.add_argument("--k", type=int, nargs="+", default=[32, 128])
    parser.add_argument("--dims", type=int, nargs="+", default=[3, 16])
    parser.add_argument("--configs", nargs="+", default=["8,128", "16,64", "25,32", "40,16"], help="n,batch_size")
    args = parser.parse_args()
    torch.manual_seed(0)
    dev = torch.device(args.device)
    for dim in args.dims:
        for K in args.k:
            model = ParticleRBN.neural(dim=dim, hidden=(64, 64), n_particles=K).to(dev)
            for config in args.configs:
                n, B = (int(v) for v in config.split(","))
                Y = torch.randn(B, n, dim, device=dev)
                try:
                    # warm-up (forward and backward)
                    batched_inside(model, Y[:1, :3], checkpoint=args.grad_checkpoint).sum().backward()
                    model.zero_grad(set_to_none=True)
                    if dev.type == "cuda":
                        torch.cuda.synchronize()
                    t = perf_counter()
                    ll = batched_inside(model, Y, checkpoint=args.grad_checkpoint)
                    if dev.type == "cuda":
                        torch.cuda.synchronize()
                    fwd = perf_counter() - t
                    t = perf_counter()
                    (-ll.sum()).backward()
                    if dev.type == "cuda":
                        torch.cuda.synchronize()
                    bwd = perf_counter() - t
                    print(f"device={args.device} dim={dim} K={K} n={n} B={B}: fwd {fwd * 1e3 / B:.2f} ms/seq, "
                          f"fwd+bwd {(fwd + bwd) * 1e3 / B:.2f} ms/seq", flush=True)
                except RuntimeError as e:  # e.g. out of memory
                    ll = None
                    print(f"device={args.device} dim={dim} K={K} n={n} B={B}: failed ({str(e)[:80]})", flush=True)
                del ll
                model.zero_grad(set_to_none=True)
                if dev.type == "cuda":
                    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
