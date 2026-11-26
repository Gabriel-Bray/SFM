
"""
SFMModel: the user facing wrapper that ties a dataset, a model and the training loop together.

Workflow:
    >>> sfm = SFMModel("SHRED")
    >>> sfm.dataset("run.h5", input_keys=("u",), output_keys=("u", "v"), sequence_length=50)
    >>> sfm.config(num_sensors=10, indexing_method="rand")      # output_size / seq_len / channels / device come from the dataset
    >>> sfm.set_losses(use_mse=True)                            # forwarded to the model
    >>> sfm.fit("runs/shred_01", epochs=500)
    >>> prediction, truth = sfm.generate()

Globals:
    - MODELS: {name: model class} of every model SFMModel can build
    - COMPILE_MODES: the torch.compile modes fit accepts
    - debug: when True, prints the dataset split and the filled in model arguments
"""

import inspect
import torch
from torch.utils.data import DataLoader, BatchSampler, SubsetRandomSampler

from SFM.models.regressive.SHRED import SHRED
from SFM.models.regressive.KutzSHRED import KutzSHRED
from SFM.models.regressive.VoronoiCNN import VoronoiCNN
from SFM.models.regressive.PerceiverIO import PerceiverIO
from SFM.models.regressive.Senseiver import Senseiver
from SFM.models.regressive.Transformer import EncoderDecoderTransformer, EncoderTransformer
from SFM.models.diffusion.DiffusionUNET import DiffusionUNET
from SFM.models.diffusion.DiffusionTransformer import DiffusionTransformer
from SFM.internal import train
from SFM.utils.utils import get_device, generate_test_dataset
from SFM.utils.Dataset import DataloaderDataset

# --- Developer Debug Flags ---
debug: bool = False

MODELS: dict = {
    "SHRED":                        SHRED,
    "KutzSHRED":                    KutzSHRED,
    "VoronoiCNN":                   VoronoiCNN,
    "PerceiverIO":                  PerceiverIO,
    "Senseiver":                    Senseiver,
    "EncoderDecoderTransformer":    EncoderDecoderTransformer,
    "EncoderTransformer":           EncoderTransformer,
    "DiffusionUNET":                DiffusionUNET,
    "DiffusionTransformer":         DiffusionTransformer,
}

COMPILE_MODES: tuple = ("default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs")


class SFMModel:
    """
    One model, one dataset, one training run. Call dataset -> config -> (set_losses) -> fit -> generate.
    Any attribute not defined here (set_losses, save, manual_sensor_pick, ...) is forwarded to the built model.
    """

    def __init__(self, model_name: str):
        """
        Input:
            model_name: a key of MODELS
        """
        assert(model_name in MODELS), f"[SFMModel]: unknown model {model_name}, pick one of {list(MODELS)}"

        self.model_name:  str  = model_name
        self.model_class: type = MODELS[model_name]
        self.device:      torch.device = get_device()

        self.model:          torch.nn.Module | None = None
        self.compiled_model: torch.nn.Module | None = None
        self.data_info:      dict = {}   # output_size / seq_len / in_channels / out_channels, filled by dataset

        self.train_dataloader:      DataLoader | None = None
        self.validation_dataloader: DataLoader | None = None
        self.test_dataloader:       DataLoader | None = None

        print(f"[SFMModel]: {model_name} selected, next call SFMModel.dataset(...) then SFMModel.config(...)")
        print(f"[SFMModel]: {model_name} arguments = {self.model_signature}")

    @property
    def model_signature(self) -> inspect.Signature:
        """Output: the signature of the selected model class, i.e. what config accepts."""
        return inspect.signature(self.model_class)

    def dataset(self,
                data_file:       str,
                input_keys:      tuple,
                output_keys:     tuple,
                sequence_length: int   = 50,
                batch_size:      int   = 64,
                split_ratio:     tuple = (0.7, 0.15, 0.15),
                stream:          bool  = False) -> "SFMModel":
        """
        Builds the train / validation / test dataloaders as three contiguous blocks of time (no window crosses a split).
        The channels are ordered input_keys first, so the sensors are channels [0, in_channels) of the target.

        Input:
            data_file: path to the .h5 file, every key shaped [time, x, y]
            input_keys: keys the sensors read, must be a subset of output_keys
            output_keys: keys the model reconstructs
            sequence_length: timesteps per window (the models' seq_len)
            batch_size: windows per batch
            split_ratio: (train, validation, test) fractions of the windows, must sum to 1
            stream: read every batch from disk instead of caching the whole file on the device
        Output:
            self, so calls can be chained
        """
        input_keys, output_keys = tuple(input_keys), tuple(output_keys)
        assert(set(input_keys) <= set(output_keys)), f"[SFMModel]: input_keys {input_keys} must be a subset of output_keys {output_keys}"
        assert(len(split_ratio) == 3 and abs(sum(split_ratio) - 1.0) < 1e-6), f"[SFMModel]: split_ratio must be 3 fractions summing to 1, got {split_ratio}"

        keys = input_keys + tuple(k for k in output_keys if k not in input_keys) # sensors are the leading channels
        data = DataloaderDataset(data_file, keys, sequence_length, stream=stream, device="cpu" if stream else self.device)

        shape = data.stack.shape # [time, x, y, channels]
        assert(len(shape) == 4), f"[SFMModel]: expected every key shaped [time, x, y], got stacked shape {shape}"

        # --- contiguous split of the window starts ---
        n_windows = len(data)
        n_train   = int(split_ratio[0] * n_windows)
        n_val     = int(split_ratio[1] * n_windows)
        starts    = list(range(n_windows))
        train_idx = starts[:n_train]
        val_idx   = starts[n_train + sequence_length : n_train + n_val]          # gap of one window so no frame is in two splits
        test_idx  = starts[n_train + n_val + sequence_length :]
        assert(train_idx and val_idx and test_idx), f"[SFMModel]: {n_windows} windows is too few for split {split_ratio} with sequence_length {sequence_length}"

        def _loader(idx: list, shuffle: bool) -> DataLoader:
            sampler = BatchSampler(SubsetRandomSampler(idx) if shuffle else idx, batch_size=batch_size, drop_last=False)
            return DataLoader(data, sampler=sampler, batch_size=None) # DataloaderDataset builds a whole batch per call

        self.train_dataloader      = _loader(train_idx, shuffle=True)
        self.validation_dataloader = _loader(val_idx,   shuffle=False)
        self.test_dataloader       = _loader(test_idx,  shuffle=False)

        self.data_info = dict(output_size  = (shape[1], shape[2]),
                              seq_len      = sequence_length,
                              in_channels  = len(input_keys),
                              out_channels = len(keys))

        print(f"[SFMModel]: data {data_file} | channels {keys} | windows train {len(train_idx)} / val {len(val_idx)} / test {len(test_idx)}")
        if debug: print(f"[SFMModel]: data_info = {self.data_info}")
        return self

    def config(self, **model_kwargs) -> "SFMModel":
        """
        Builds the model. output_size, seq_len, in_channels, out_channels and device are filled in from dataset
        when the model takes them and they are not given, anything given here wins.

        Input:
            model_kwargs: arguments of the model class, see SFMModel.model_signature
        Output:
            self, so calls can be chained
        """
        accepted = self.model_signature.parameters
        unknown  = set(model_kwargs) - set(accepted)
        assert(not unknown), f"[SFMModel]: {self.model_name} does not take {sorted(unknown)}, its arguments are {self.model_signature}"

        defaults = {**self.data_info, "device": self.device}
        kwargs   = {k: v for k, v in defaults.items() if k in accepted and k not in model_kwargs} | model_kwargs

        missing = [n for n, p in accepted.items() if p.default is inspect.Parameter.empty and n not in kwargs]
        assert(not missing), f"[SFMModel]: {self.model_name} still needs {missing} (call dataset(...) first to fill the data shaped ones)"

        if debug: print(f"[SFMModel]: building {self.model_name} with {kwargs}")
        self.model          = self.model_class(**kwargs).to(self.device)
        self.compiled_model = None
        return self

    def fit(self,
            run_folder:   str,
            epochs:       int  = 1000,
            patience:     int  = 50,
            compile:      bool = True,
            compile_mode: str  = "max-autotune",
            **train_kwargs) -> "SFMModel":
        """
        Trains the model with internal.train, the best weights (by validation loss) are loaded when it returns.

        Input:
            run_folder: folder for the checkpoint, the STOP file and the tensorboard logs
            epochs: maximum number of epochs
            patience: epochs without validation improvement before the early stop
            compile: run torch.compile on the model first
            compile_mode: one of COMPILE_MODES
            train_kwargs: forwarded to internal.train (optimizer, learning_rate, weight_decay, scheduler, use_awd, ...)
        Output:
            self, so calls can be chained
        """
        assert(self.model is not None), "[SFMModel]: call config(...) before fit"
        assert(self.train_dataloader is not None), "[SFMModel]: call dataset(...) before fit"
        assert(compile_mode in COMPILE_MODES), f"[SFMModel]: compile_mode must be one of {COMPILE_MODES}, got {compile_mode}"

        self.compiled_model = torch.compile(self.model, mode=compile_mode) if compile else self.model

        train(model             = self.compiled_model,
              uncompiled_model  = self.model,
              train_loader      = self.train_dataloader,
              validation_loader = self.validation_dataloader,
              run_folder_root   = run_folder,
              epochs            = epochs,
              patience          = patience,
              device            = self.device,
              **train_kwargs)
        return self

    def generate(self) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Runs the model over the test split (inference for diffusion models, forward otherwise).

        Output:
            (prediction, truth): both [timesteps, x, y, out_channels] on the cpu, in time order
        """
        assert(self.model is not None), "[SFMModel]: call config(...) (and fit) before generate"
        assert(self.test_dataloader is not None), "[SFMModel]: call dataset(...) before generate"

        model = self.compiled_model if self.compiled_model is not None else self.model
        return generate_test_dataset(model, self.test_dataloader, self.device)

    def __getattr__(self, name: str):
        """Forwards unknown attributes (set_losses, save, manual_sensor_pick, ...) to the built model."""
        model = self.__dict__.get("model") # __dict__ lookup, so a missing model can not recurse back into __getattr__
        if model is None:
            raise AttributeError(f"[SFMModel]: no attribute {name}, and no model built yet to forward it to (call config(...) first)")
        return getattr(model, name)

    def __repr__(self) -> str:
        return f"SFMModel({self.model_name}, device={self.device}, data={self.data_info or 'not set'})\n{self.model if self.model is not None else 'model not configured'}"
