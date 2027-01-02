import numpy as np
import numpy.typing as npt
import torch


def load_tokens(path: str) -> np.memmap:
    """Memory-map a token .npy file: pages are read from disk only when get_batch touches them."""
    return np.load(path, mmap_mode="r")


def get_batch(x: npt.NDArray, batch_size: int, context_length: int, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    starts = np.random.randint(0, len(x) - context_length, size=batch_size)
    idx = starts[:, None] + np.arange(context_length + 1)  # (batch_size, context_length + 1)
    seqs = torch.from_numpy(x[idx].astype(np.int64)).to(device)
    return seqs[:, :-1], seqs[:, 1:]
