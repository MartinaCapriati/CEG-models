# Some functions for torch tensor array manipulations
import numpy as np
import pandas as pd
import torch

def seq_to_onehot(seq, alphabet='ACGT', background=None, dtype=np.int8):
    """Convert a DNA sequence string to a one-hot encoded numpy array.
    Args:
        seq (str, list, np.ndarray): input sequence
        alphabet (str): characters to one-hot encode
        background (float, optional): background frequency to fill non-alphabet positions
        dtype (data-type, optional): desired data-type for the one-hot array
    Returns:
        torch.Tensor: one-hot encoded array of shape (len(alphabet), len(seq))
    """
    onehot = np.ones((len(seq), len(alphabet)), dtype=dtype)
    if background is None:
        onehot *= 0
    else:
        onehot = onehot.astype(np.float32)
        onehot *= background
    if isinstance(seq, str):
        seq = np.array(list(seq))
    elif isinstance(seq, list):
        seq = np.array(seq)
    elif not isinstance(seq, np.ndarray):
        raise ValueError("seq must be str, list, or np.ndarray")
    oh = seq[:,None] == np.array(list(alphabet))[None,:]
    onehot[np.isin(seq, list(alphabet)),:] = oh[np.isin(seq, list(alphabet)),:]
    return torch.tensor(onehot)