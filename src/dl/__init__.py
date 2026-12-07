"""Deep Learning (PhoBERT) branch. Submodules import torch lazily; this package does not."""

import os

# transformers>=5 with the `kernels` package fetches activation kernels from the Hugging Face
# Hub during forward passes; that hits API rate limits mid-training (HTTP 429 -> crash) and
# makes inference depend on the network. Default it off; an explicit user setting wins.
os.environ.setdefault("USE_HUB_KERNELS", "0")
