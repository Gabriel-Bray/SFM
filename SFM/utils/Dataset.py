
"""
Dataset.py
==========

Lazy, torch-friendly wrappers around .h5 (HDF5) files.

Nothing is read from disk until it is indexed: each wrapper holds h5py pointers and
only pulls the requested slice, converting it to a float32 torch.Tensor on the way out.

Classes:
    - Field: lazy view of a single h5 key; indexing returns a float32 tensor of that slice
    - Stack: lazy view of several same-shaped h5 keys stacked on a new last (channel) axis
    - Dataset: torch Dataset wrapped around any .h5 file (inspect keys, fetch fields, save dicts)
    - DataloaderDataset: sliding-window dataset over a Stack, built for batched DataLoader use

Functions of Dataset:
    - keys: property, returns the keys of the .h5 file which are the "subdatasets" inside the file
    - stack: property, Stack over requested_keys
    - info(): prints each key, shape and dtype
    - getvar(key): returns a Field (lazy h5 pointer) to the specific subdataset
    - save(file, data_dict): staticmethod, writes every tensor / np.ndarray in data_dict to a new .h5 file, skips anything else

Globals:
    - debug: when True, prints the file and loader traffic

Example:
    >>> ds = Dataset("run.h5", requested_keys=("u", "v"))
    >>> ds.info()
    >>> u = ds.getvar("u")[0:10]                       # float32 tensor, reads only rows 0..9
    >>> Dataset.save("out.h5", {"u": u})
"""

import torch
import h5py
import numpy as np
from torch.utils.data import DataLoader, Dataset as TorchDataset

# --- Developer Debug Flags ---
debug: bool = False


class Field:
    """
    Lazy view of one h5 key: indexing reads only that slice and returns a float32 tensor.

    Args:
        h5_dataset (h5py.Dataset): open h5 dataset to wrap.

    Attributes:
        h5 (h5py.Dataset): the wrapped dataset. Any attribute not defined on Field
            (shape, dtype, chunks, attrs, ...) is forwarded to it.
    """

    def __init__(self, h5_dataset: h5py.Dataset):
        self.h5 = h5_dataset

    def __getitem__(self, idx):
        """
        Read a slice from disk.

        Args:
            idx: any index h5py accepts (int, slice, tuple of slices, sorted index list).

        Returns:
            torch.Tensor: float32 tensor holding just the requested slice.
        """
        return torch.as_tensor(self.h5[idx], dtype=torch.float32) # h5py reads just idx -> numpy -> tensor

    def __getattr__(self, name): # shape, dtype, chunks, attrs... fall through to h5py
        """Forward unknown attributes to the underlying h5py.Dataset."""
        return getattr(self.h5, name)

    def __len__(self):
        """Length of the first axis of the underlying dataset."""
        return len(self.h5)


class Stack:
    """
    Lazy view of several h5 keys stacked along a new last (channel) axis.
    Indexing reads only that slice from each key and returns one float32 tensor.

    Args:
        loaded_file (h5py.File): open h5 file holding the keys.
        keys (tuple): names of the keys to stack. Order sets the channel order.

    Attributes:
        keys (tuple): the stacked key names, in channel order.
        h5s (list[h5py.Dataset]): one h5 pointer per key.
        shapes (set[tuple]): set of the keys' shapes; must have exactly one entry.

    Raises:
        AssertionError: if the keys do not all share the same shape.
    """

    def __init__(self, loaded_file: h5py.File, keys: tuple):
        self.keys = tuple(keys)
        self.h5s  = [loaded_file[k] for k in self.keys]
        self.shapes = {d.shape for d in self.h5s}
        assert(len(self.shapes) == 1), f"[Stack]: every key must share a shape to stack, got {dict(zip(self.keys, (d.shape for d in self.h5s)))}"

    def __getitem__(self, idx):
        """
        Read the same slice from every key and stack them.

        Args:
            idx: any index h5py accepts (int, slice, tuple of slices, sorted index list).

        Returns:
            torch.Tensor: float32 tensor of shape [*slice_shape, len(keys)].
        """
        return torch.stack([torch.as_tensor(d[idx], dtype=torch.float32) for d in self.h5s], dim=-1) # h5py reads just idx -> numpy -> tensor

    def __len__(self):
        """Length of the first axis (shared by every key)."""
        return len(self.h5s[0])

    @property
    def shape(self) -> tuple:
        """tuple: full stacked shape, (*key_shape, len(keys))."""
        return (*self.h5s[0].shape, len(self.h5s))


class Dataset(TorchDataset):
    """
    torch Dataset wrapped around any .h5 file.

    Opens the file read-only on construction and keeps it open for the lifetime of the object.

    Args:
        path (str): path to the .h5 file.
        requested_keys (tuple): keys that must exist in the file; also the keys used by `stack`.

    Attributes:
        path (str): path to the .h5 file.
        requested_keys (tuple): keys checked on open and used by `stack`.
        file (h5py.File): the open, read-only h5 file.

    Raises:
        AssertionError: if the path is not an HDF5 file or a requested key is missing.
        AttributeError: if the file handle could not be created.
    """

    def __init__(self,
                 path : str,
                 requested_keys : tuple,
                ):

        self.path = path
        self.requested_keys = requested_keys

        # --- Check requested keys exist ---
        for key in requested_keys:
            assert(key in self.file.keys()), f"[Dataset]: key {key} not found in dataset!"

        # --- Open the file ---
        assert(h5py.is_hdf5(self.path)), f"[Dataset]: only h5 files are supported, could not open {self.path}"
        self.file = h5py.File(self.path, 'r')

        if self.file is None:
            raise AttributeError("[Dataset]: __init__ was unable to build self.file and returned None")

        if debug: print(f"[Dataset]: opened {self.path} | {len(self.file.keys())} keys")

    @property
    def keys(self):
        """h5py KeysViewHDF5: names of every top-level subdataset / group in the file."""
        if debug: print(f"[Dataset]: returning keys of {self.path}")
        return self.file.keys()

    @property
    def stack(self):
        """Stack: lazy stacked view of `requested_keys`, channel order matches the tuple."""
        Stack(self.file, self.requested_keys)

    def info(self):
        """
        Print the name, shape and dtype of every top-level key.
        Groups (and other non-dataset nodes) print their type instead of a shape.

        Returns:
            None
        """
        if debug: print(f"[Dataset]: printing info for {len(self.file.keys())} keys")
        for key in self.file.keys():
            node = self.file[key]
            if isinstance(node, h5py.Dataset):
                print(f"[Dataset]: key = {key} | shape = {node.shape} | dtype = {node.dtype}")
            else:
                print(f"[Dataset]: key = {key} | Type = {type(node)} (Not a shape-bearing dataset)")

    def getvar(self, key: str):
        """
        Get a lazy view of one key.

        Args:
            key (str): name of the subdataset in the file.

        Returns:
            Field: lazy view; index it to read a float32 tensor.

        Raises:
            KeyError: if the key is not in the file.
        """
        if debug: print(f"[Dataset]: returning h5 pointer to {key}")
        return Field(self.file[key])

    @staticmethod
    def save(file: str, data_dict: dict):
        """
        Write arrays to a new .h5 file, one key per entry. Overwrites `file` if it exists.

        Tensors are detached and moved to CPU before writing. Entries that are not a
        torch.Tensor or np.ndarray are skipped (logged when `debug` is True).

        Args:
            file (str): output .h5 path.
            data_dict (dict[str, torch.Tensor | np.ndarray]): key -> array to write.

        Returns:
            None
        """
        with h5py.File(file, mode = "w") as f:
            for key in data_dict.keys():
                if isinstance(data_dict[key], (np.ndarray, torch.Tensor)):
                    data = data_dict[key].detach().cpu().numpy() if isinstance(data_dict[key], torch.Tensor) else data_dict[key]
                    f.create_dataset(key, shape=data.shape, dtype=data.dtype, data=data)
                    if debug: print(f"[Dataset]: saving {key} to file {file} | shape = {data.shape} | dtype = {data.dtype}")
                else:
                    if debug: print(f"[Dataset]: failed to save {key} to file {file}, key was not tensor or np.array: {type(data_dict[key])}")


class DataloaderDataset(TorchDataset):
    """
    Sliding windows of length `sequence_length` over a Stack, along the first (time) axis.

    __getitem__ takes a *list* of window starts and returns the whole batch at once, so use it
    with a BatchSampler and `batch_size=None` on the DataLoader:

        >>> ds = DataloaderDataset("run.h5", ("u", "v"), sequence_length=16)
        >>> sampler = BatchSampler(RandomSampler(ds), batch_size=32, drop_last=False)
        >>> loader = DataLoader(ds, sampler=sampler, batch_size=None)

    Args:
        path (str): path to the .h5 file.
        keys (tuple): keys to stack as channels; all must share a shape.
        sequence_length (int): number of time steps per window.
        stream (bool): if False (default), read the whole Stack into memory once on init.
            If True, read each batch from disk on demand (for files too large for memory).
        device (str): device for the in-memory cache. Ignored when `stream` is True.

    Attributes:
        path (str): path to the .h5 file.
        keys (tuple): stacked keys, in channel order.
        sl (int): sequence (window) length.
        stream (bool): whether batches are read from disk.
        cache (torch.Tensor | None): full [T, ..., C] data when not streaming, else None.
    """

    def __init__(self, path: str, keys: tuple, sequence_length: int, stream: bool = False, device: str = "cpu"):
        self.path, self.keys, self.sl, self.stream = path, tuple(keys), sequence_length, stream
        self._stack = None                                            # opened lazily, once per worker
        self.cache  = None if stream else self.stack[:].to(device)    # [T, ..., C], one read, stays put

    @property
    def stack(self) -> Stack:
        """Stack: lazily opened on first access, so each DataLoader worker opens its own file handle."""
        if self._stack is None:
            self._stack = Stack(h5py.File(self.path, "r"), self.keys)
        return self._stack

    def __len__(self):
        """Number of valid window starts: T - sequence_length + 1."""
        return len(self.stack) - self.sl + 1

    def __getitem__(self, starts: list[int]):
        """
        Build a batch of windows from one contiguous read.

        Args:
            starts (list[int]): window start indices, each in [0, len(self)).

        Returns:
            torch.Tensor: float32 tensor of shape [B, sequence_length, ..., C], where
                B = len(starts) and C = len(keys). On `device` if cached, else CPU.
        """
        lo, hi = min(starts), max(starts) + self.sl
        block  = self.cache[lo:hi] if self.cache is not None else self.stack[lo:hi]   # one contiguous read
        idx    = torch.as_tensor(starts, device=block.device) - lo
        return block.unfold(0, self.sl, 1)[idx].movedim(-1, 1)                         # [B, seq, ..., C]
