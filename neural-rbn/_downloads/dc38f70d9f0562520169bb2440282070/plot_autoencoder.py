"""
Autoencoder RBN
===============

An autoencoder RBN is the special case of a neural RBN (:mod:`rbnet.neural`) with *deterministic* encoders and a
single particle per chart cell (:meth:`rbnet.neural.ParticleRBN.autoencoder`). Each chart cell holds one encoded point
and a weight given by the decoders (the forward model). Here we train one on a few short sequences from a hierarchical
process and trace back a tree.
"""

# %%
# Data: each node splits into a left child shifted down and a right child shifted up (plus noise), leaves are observed.
import torch

from rbnet.neural import ParticleRBN

torch.manual_seed(0)


def sample(x, depth):
    if depth == 0:
        return [x + 0.05 * torch.randn(1)]
    return sample(x - 1 + 0.1 * torch.randn(1), depth - 1) + sample(x + 1 + 0.1 * torch.randn(1), depth - 1)


data = [torch.stack(sample(torch.randn(1), 2)) for _ in range(20)]
print(data[0].flatten())

# %%
# Model and training: maximise the (point-approximated) log-likelihood end-to-end.
model = ParticleRBN.autoencoder(dim=1, hidden=(16,))
opt = torch.optim.Adam(model.parameters(), lr=1e-2)
for epoch in range(20):
    total = 0.
    for y in data:
        opt.zero_grad()
        ll = model.inside(y)
        (-ll).backward()
        opt.step()
        total += ll.item()
    if epoch % 5 == 0:
        print(f"epoch {epoch}: log-likelihood {total / len(data):.2f}")

# %%
# The encoded point and weight of the root cell, and the tree traced back from it.
print(model.inside(data[0]).item())
print(model.sample_tree())
