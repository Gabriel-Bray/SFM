
"""
ModelClass: the abstract base every model inherits, holding the shared save / loss / reshape / normalisation / sensor sampling plumbing.

Loading a saved model:
    >>> from SFM.models.abstract import ModelClass
    >>> model = ModelClass.load("runs/shred_01")   # folder with model.pth + params.json (save) or checkpoint.pth (fit)

Globals:
    - debug: when True, prints save / indexing traffic and turns on autograd anomaly detection

Authors: text = Claude Opus 5 | code = Gabriel Bray
"""

import os
import json
import inspect
import torch
import numpy as np
from abc import ABC
from typing import Any, Literal
from SFM.losses.losses import losses

# --- Developer Debug Flags ---
debug = False
torch.autograd.set_detect_anomaly(debug)

class ModelClass(ABC, torch.nn.Module):
    """
    Abstract base of every model (an nn.Module). A subclass implements predict (or overrides forward), everything else is shared and losses can be overridden.
    """

    # class level defaults read by forward, a subclass overrides them as dataclass fields or ClassVars
    prediction_mode: str = "last"     # "last" supervises the final frame, "full" every frame
    index_seed: int | None = None     # seeds the "rand" sensor draw in forward, None draws fresh sensors every call

    def __init__(self):
        """The fixed sensor layout lives in the sensor_x_idx / sensor_y_idx buffers, set by static_sensor_pick / manual_sensor_pick."""
        super().__init__()
        self.extra_losses: dict[str, torch.Tensor] = {} # {name: scalar tensor}, refilled by predict every batch and cleared once losses reads it

        # the dataclass fields are already on self, so the running stats exist from construction. created lazily inside a compiled forward
        # they became cudagraph owned outputs and were overwritten on the next run ("accessing tensor output of CUDAGraphs that has been overwritten").
        # existing at construction also lets a fresh model load a saved state dict strictly
        if isinstance(getattr(self, "in_channels", None), int) and isinstance(getattr(self, "out_channels", None), int):
            self._register_running_stats(self.in_channels, self.out_channels)

    def _register_running_stats(self, in_channels: int, out_channels: int, device: torch.device | str | None = None) -> None:
        """Registers the input / output running mean and mean square buffers (identity stats) and the seen_batches counter."""
        self.register_buffer("input_running_mean",          torch.zeros(in_channels,  device=device))
        self.register_buffer("input_running_square_mean",   torch.ones(in_channels,   device=device))
        self.register_buffer("output_running_mean",         torch.zeros(out_channels, device=device))
        self.register_buffer("output_running_square_mean",  torch.ones(out_channels,  device=device))
        self.register_buffer("seen_batches",                torch.zeros((), dtype=torch.long, device=device))
        
    def __repr__(self) -> str:
        """Output: nn.Module's layer listing followed by the model's serialisable hyperparameters, as a str."""
        return f"{super().__repr__()} \n{self._get_self_params()}"

    def _get_self_params(self) -> dict[str, Any]:
        """
        Collects the json-serialisable attributes of the model (str / float / int / bool, containers of them and the cached sensor layout buffers) so a run can be reproduced.

        Output:
            {attribute name: value}
        """
        parameters: dict[str, Any] = {}

        def _recurse_filter(value):
            # acceptable
            if isinstance(value, (str, float, int, bool)):
                return True

            # keep looping 
            elif isinstance(value, (list, tuple)):
                for v in value:
                    if not _recurse_filter(v):
                        return False
                
                return True
            
            # keep looping 
            elif isinstance(value, dict):
                return _recurse_filter(list(value.values()))

            # kick out
            else:
                return False

        # the cached sensor layout, so the exact points are in the params json too
        for name in ("sensor_x_idx", "sensor_y_idx"):
            if name in self._buffers:
                parameters[name] = self._buffers[name].tolist()

        for name, value in vars(self).items():
            if isinstance(value, (str, float, int, bool)):
                parameters[name] = value
                
            elif isinstance(value, (list, tuple, dict)):
                if _recurse_filter(value):
                    parameters[name] = value

        if debug: print(f"[get_self_params]: collected = {list(parameters)}")
        return parameters

    def save(self, root_path: str) -> None:
        """
        Writes the state dict and hyperparameters as a matching model_{stamp}.pth / params_{stamp}.json pair.

        Input:
            root_path: folder to write into, created if missing
        Output:
            None
        """
        merged_params: dict[str, Any] = self._get_self_params()
        merged_params["_model_info"] = self.model_info() # what ModelClass.load rebuilds from

        os.makedirs(root_path, exist_ok=True)
        model_pth: str = os.path.join(root_path, f"model.pth")
        param_pth: str = os.path.join(root_path, f"params.json")

        with open(param_pth, "w") as f:
            json.dump(merged_params, f, indent=4)
        if debug: print(f"[save]: params = {param_pth}")

        torch.save(self.state_dict(), model_pth)
        if debug: print(f"[save]: model = {model_pth}")

    def model_info(self) -> dict[str, Any]:
        """
        Json safe recipe to rebuild the model: its class / module, the dataclass init fields and the picked losses.
        save() writes it into params.json and train() into checkpoint.pth, ModelClass.load reads it back.

        Output:
            {"class", "module", "init_kwargs", "tuple_kwargs", "skipped_kwargs", "loss_kwargs"}
        """
        import dataclasses
        kwargs, tuples, skipped = {}, [], []

        names = [f.name for f in dataclasses.fields(self) if f.init] if dataclasses.is_dataclass(self) else []
        for k in names:
            v = getattr(self, k)
            if isinstance(v, torch.device): v = str(v)
            if isinstance(v, tuple):
                tuples.append(k)
                v = list(v)
            try:
                json.dumps(v)
                kwargs[k] = v
            except TypeError:
                skipped.append(k) # pass these to load(**overrides)

        return {"class": type(self).__name__, "module": type(self).__module__, "init_kwargs": kwargs,
                "tuple_kwargs": tuples, "skipped_kwargs": skipped, "loss_kwargs": getattr(self, "loss_kwargs", None)}

    @classmethod
    def load(cls, path: str, device: torch.device | str | None = None, strict: bool = True, **overrides) -> "ModelClass":
        """
        Rebuilds a saved model and loads its weights, in eval mode with its losses and sensor layout restored.

        Input:
            path: a folder holding model.pth + params.json (from save) or checkpoint.pth (from train), or one of those .pth files
            device: where to build it, default get_device()
            strict: forwarded to load_state_dict
            overrides: replace / fill any init field (e.g. ones listed in skipped_kwargs)
        Output:
            the model. ModelClass.load picks the class from the saved info, SHRED.load(path) forces that class
            (needed for a params.json saved before model_info existed)
        """
        import importlib
        from SFM.utils.utils import get_device

        device = device if device is not None else get_device()

        if os.path.isdir(path):
            path = os.path.join(path, "model.pth") if os.path.isfile(os.path.join(path, "model.pth")) else os.path.join(path, "checkpoint.pth")
        assert(os.path.isfile(path)), f"[load]: no model file at {path}"

        blob       = torch.load(path, map_location=device, weights_only=False)
        state_dict = blob["model_state_dict"] if isinstance(blob, dict) and "model_state_dict" in blob else blob
        info       = blob.get("model_info") if isinstance(blob, dict) else None
        params     = None

        if info is None:
            sidecar = os.path.join(os.path.dirname(path), "params.json")
            if os.path.isfile(sidecar):
                with open(sidecar) as f: params = json.load(f)
                info = params.get("_model_info")

        # --- class ---
        if cls is not ModelClass:
            model_cls = cls
        else:
            assert(info is not None), f"[load]: {path} has no model_info (saved before it existed), call it on the class instead, e.g. SHRED.load(path)"
            model_cls = getattr(importlib.import_module(info["module"]), info["class"])

        # --- init kwargs ---
        accepted = inspect.signature(model_cls).parameters
        if info is not None:
            kwargs = dict(info["init_kwargs"])
            for k in info.get("tuple_kwargs", []):
                if k in kwargs: kwargs[k] = tuple(kwargs[k])
            loss_kwargs = info.get("loss_kwargs")
        else:
            assert(params is not None), f"[load]: {path} has no model_info and no params.json beside it, pass every init field as overrides"
            kwargs = {k: (tuple(v) if k == "output_size" else v) for k, v in params.items() if k in accepted}
            loss_kwargs = params.get("loss_kwargs")

        if "device" in accepted: kwargs["device"] = device
        kwargs.update(overrides)
        model = model_cls(**kwargs).to(device)

        # compiled models save under _orig_mod., and "manual" layouts only get their sensor buffers after construction
        state_dict = {k.removeprefix("_orig_mod."): v for k, v in state_dict.items()}
        if "sensor_x_idx" in state_dict and "sensor_x_idx" not in model._buffers:
            model._set_sensor_buffers(state_dict["sensor_x_idx"], state_dict["sensor_y_idx"])
        model.load_state_dict(state_dict, strict=strict)

        if loss_kwargs is not None: model.loss_kwargs = dict(loss_kwargs)

        print(f"[load]: {model_cls.__name__} from {path}")
        return model.eval()

    def set_losses(self, **loss_kwargs) -> None:
        """
        Picks the loss terms the model trains on, must be called before the first losses() call. The choice is stored in
        self.loss_kwargs, so it lands in params.json with the rest of the hyperparameters.

        Input:
            loss_kwargs: use_* switches of losses/losses.py, bool or weight (True = 1.0, False / 0.0 skips),
                         e.g. set_losses(use_mse=True, use_spectral=0.1). Terms left out keep losses()'s defaults.
        Output:
            None
        """
        valid = {k for k in inspect.signature(losses).parameters if k.startswith("use_")}
        unknown = set(loss_kwargs) - valid
        assert(not unknown), f"[set_losses]: unknown loss terms {sorted(unknown)}, pick from {sorted(valid)}"
        assert(all(isinstance(v, (bool, int, float)) for v in loss_kwargs.values())), "[set_losses]: every use_* must be a bool or a number"

        self.loss_kwargs: dict[str, bool | float] = dict(loss_kwargs)
        print(f"[{type(self).__name__}]: losses = {self.loss_kwargs or 'losses() defaults'}")
        print(f"[{type(self).__name__}]: model specific losses are added by writing {{'name': scalar tensor}} to self.extra_losses on every predict pass")

    def losses(self, output: torch.Tensor, target: torch.Tensor) -> tuple[list[torch.Tensor], list[str]]:
        """
        The training objective every model shares, handed off to losses/losses.py with the terms picked by set_losses
        plus whatever predict wrote to self.extra_losses this batch. Only override it when a model truly needs a different objective.

        Input:
            output / target: both [batch, x, y, out_channels], as returned by forward
        Output:
            (list of scalar loss tensors, list of matching names)
        """
        assert(hasattr(self, "loss_kwargs")), f"[{type(self).__name__}]: call model.set_losses(use_mse=..., ...) before training"

        extra, self.extra_losses = self.extra_losses, {} # consumed, so a term from an older batch (and its freed graph) is never reused
        return losses(output, target, extra_losses=extra, **self.loss_kwargs)

    @staticmethod
    def standard_output(out: torch.Tensor, output_size: tuple, out_channels: int):
        """
        Reshapes a prediction into the field layout every model returns.

        Input:
            out: any shape holding x * y * out_channels values per batch element
            output_size: (x, y)
            out_channels: number of channels
        Output:
            [batch, x, y, out_channels]
        """
        expected: int = output_size[0] * output_size[1] * out_channels
        assert(out[0].numel() == expected), f"[standard_output]: expected {expected} values per batch element got {out[0].numel()}"
        return out.reshape(-1, output_size[0], output_size[1], out_channels)

    @staticmethod
    def standard_input(inpt: torch.Tensor, output_size: tuple, sequence_length: int, out_channels: int):
        """
        Asserts a raw batch is exactly the window layout every model consumes.

        Input:
            inpt: [batch, sequence_length, x, y, out_channels]
            output_size: (x, y)
            sequence_length / out_channels: the sizes inpt must have
        Output:
            inpt, unchanged
        """
        expected: tuple = (sequence_length, output_size[0], output_size[1], out_channels)
        assert(inpt.ndim == 5), "[standard_input]: standard_input shaped [batch, sequence_length, x, y, channels]"
        assert(tuple(inpt.shape[1:]) == expected), f"[standard_input]: expected [batch, {', '.join(map(str, expected))}] got {list(inpt.shape)}"
        return inpt

    def update_running_stats(self, input: torch.Tensor, in_channels: int, out_channels: int, momentum: float):
        """
        EMA of the per channel sensor mean / mean square, the first batch gets weight 1.0 (seen_batches == 0) so the average starts at it.
        The buffers are registered in __init__, so torch.compile never traces a register_buffer.
        The output stats copy the first min(in_channels, out_channels) input channels, the rest stay identity (mean 0, std 1).

        Input:
            input: [batch, seq, num_sensors, in_channels]
            in_channels / out_channels: number of sensor / target channels
            momentum: weight of the new batch
        Output:
            None, the input_running_* / output_running_* buffers are updated in place
        """
        assert(input.ndim == 4) # [batch, sequence, num_sensors, channels]
        assert(input.shape[-1] == in_channels)

        # fallback for a model without int in_channels / out_channels at construction (eager only)
        if "seen_batches" not in self._buffers:
            self._register_running_stats(in_channels, out_channels, device=input.device)

        with torch.no_grad():
            # a tensor weight instead of a python branch on seen_batches keeps this one graph under torch.compile
            weight = torch.where(self.seen_batches == 0, 1.0, momentum).to(input.dtype)
            x = input.detach()

            self.input_running_mean.lerp_(torch.mean(x, dim=(0, 1, 2)), weight)
            self.input_running_square_mean.lerp_(torch.mean(x**2, dim=(0, 1, 2)), weight)
            self.seen_batches.add_(1)

            # output channels without a sensor keep mean 0 / std 1 (identity)
            k = min(in_channels, out_channels)
            self.output_running_mean[:k].copy_(self.input_running_mean[:k])
            self.output_running_square_mean[:k].copy_(self.input_running_square_mean[:k])

    @staticmethod
    def std(running_mean, running_square_mean, eps=1e-5) -> torch.Tensor:
        """
        Input:
            running_mean / running_square_mean: [channels]
            eps: floor of the variance
        Output:
            sqrt(mean square - mean^2) with the variance clamped at eps, [channels]
        """
        return (running_square_mean - running_mean ** 2).clamp_min(eps).sqrt()

    @property
    def input_mean(self) -> torch.Tensor:
        """Output: the running per channel mean of the sensors, [in_channels]."""
        return self.input_running_mean

    @property
    def input_std(self) -> torch.Tensor:
        """Output: the running per channel std of the sensors, [in_channels]."""
        return self.std(self.input_running_mean, self.input_running_square_mean)

    @property
    def output_mean(self) -> torch.Tensor:
        """Output: the running per channel mean of the target, [out_channels]."""
        return self.output_running_mean

    @property
    def output_std(self) -> torch.Tensor:
        """Output: the running per channel std of the target, [out_channels]."""
        return self.std(self.output_running_mean, self.output_running_square_mean)

    @staticmethod
    def normalise(x: torch.Tensor, mean: float | torch.Tensor, std: float | torch.Tensor, dim: int = -1) -> torch.Tensor:
        """
        (x - mean) / std along the last dim.

        Input:
            x: [..., channels]
            mean / std: [channels] tensors, or two floats
            dim: unused
        Output:
            x's shape. With float mean / std it returns (normalised, x.mean(), x.std())
        """
        if isinstance(mean, float) and isinstance(std, float): 
            return (x - mean) / std, x.mean(), x.std()
        else:
            assert(x.shape[-1] == mean.shape[0] == std.shape[0])
            assert(1 == mean.ndim == std.ndim)
            normalized = (x - mean.view(*tuple([1]*(x.ndim-1)), mean.shape[0])) / std.view(*tuple([1]*(x.ndim-1)), mean.shape[0])
            return normalized

    @staticmethod
    def denormalise(x: torch.Tensor, mean: float | torch.Tensor, std: float | torch.Tensor, dim: int = -1) -> torch.Tensor:
        """
        x * std + mean along the last dim, the inverse of normalise.

        Input:
            x: [..., channels]
            mean / std: [channels] tensors, or two floats
            dim: unused
        Output:
            x's shape
        """
        if isinstance(mean, float) and isinstance(std, float): 
            return x * std + mean
        else:
            assert(x.shape[-1] == mean.shape[0] == std.shape[0])
            assert(1 == mean.ndim == std.ndim)
            normalized = (x * std.view(*tuple([1]*(x.ndim-1)), mean.shape[0])) + mean.view(*tuple([1]*(x.ndim-1)), mean.shape[0])
            return normalized

    def static_sensor_pick(self, method: str, output_size: tuple, number_of_sensors: int, instep: int = 1, seed: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Fixed sensor layout, the same points for every batch element. Stores them in the sensor_x_idx / sensor_y_idx buffers that index reads.

        Input:
            method: "midline" / "top" / "bot" (evenly spaced along x at y = y // 2 / instep / y - instep) or "rand_const" (random distinct points)
            output_size: (x, y) grid size
            number_of_sensors: how many sensors to place
            instep: distance from the grid edge, must be >= 1 so x - instep and y - instep stay in bounds
            seed: seeds the "rand_const" draw, None uses the global numpy rng
        Output:
            x_idx, y_idx: [num_sensors] long tensors, also written to the buffers
        """
        x, y = output_size[0], output_size[1]
        assert(instep >= 1), "[static_sensor_pick]: instep must be >= 1"

        match method:
            case "midline":
                x_idx = torch.linspace(instep, x - instep, number_of_sensors).long()
                y_idx = torch.full((number_of_sensors,), y // 2, dtype=torch.long)
            case "top":
                x_idx = torch.linspace(instep, x - instep, number_of_sensors).long()
                y_idx = torch.full((number_of_sensors,), instep, dtype=torch.long)
            case "bot":
                x_idx = torch.linspace(instep, x - instep, number_of_sensors).long()
                y_idx = torch.full((number_of_sensors,), y - instep, dtype=torch.long)
            case "rand_const":
                rng = np.random.default_rng(seed) if seed is not None else np.random
                flat_idx = torch.from_numpy(rng.choice(x * y, number_of_sensors, replace=False)).long() # distinct grid points
                x_idx, y_idx = flat_idx // y, flat_idx % y
            case _:
                raise ValueError(f"[static_sensor_pick]: unknown method {method}")

        self._set_sensor_buffers(x_idx, y_idx)
        return x_idx, y_idx

    @staticmethod
    def random_sensor_pick(batch_size: int, output_size: tuple, number_of_sensors: int, generator: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        New random sensor points for every batch element.

        Input:
            batch_size: number of batch elements
            output_size: (x, y) grid size
            number_of_sensors: how many sensors per batch element
            generator: optional seeded torch.Generator for a repeatable draw (the global rng is left alone)
        Output:
            b_idx, x_idx, y_idx: [batch, num_sensors] long tensors, use as batch[b_idx, x_idx, y_idx] on a [batch, x, y, ...] tensor
        """
        x, y = output_size[0], output_size[1]

        flat_idx = torch.argsort(torch.randn((batch_size, x * y), generator=generator), dim=1)[:, :number_of_sensors] # distinct grid points, works when x or y < number_of_sensors
        x_idx, y_idx = flat_idx // y, flat_idx % y
        b_idx = torch.arange(batch_size)[:, None].expand(-1, number_of_sensors)
        return b_idx, x_idx, y_idx

    def manual_sensor_pick(self, sensors_pts: list | torch.Tensor, output_size: tuple) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Sensors at user given points. Stores them in the sensor_x_idx / sensor_y_idx buffers that index reads.

        Input:
            sensors_pts: [(x1, y1), (x2, y2), ...] or a [num_sensors, 2] tensor
            output_size: (x, y) grid size, used to bounds check the points
        Output:
            x_idx, y_idx: [num_sensors] long tensors, also written to the buffers
        """
        x, y = output_size[0], output_size[1]
        pts = torch.as_tensor(sensors_pts, dtype=torch.long)
        assert(pts.ndim == 2 and pts.shape[1] == 2), f"[manual_sensor_pick]: points must be [num_sensors, 2], got {tuple(pts.shape)}"

        x_idx, y_idx = pts[:, 0], pts[:, 1]
        assert(((0 <= x_idx) & (x_idx < x)).all() and ((0 <= y_idx) & (y_idx < y)).all()), f"[manual_sensor_pick]: points must be inside the {x}x{y} grid"

        self._set_sensor_buffers(x_idx, y_idx)
        return x_idx, y_idx

    def _set_sensor_buffers(self, x_idx: torch.Tensor, y_idx: torch.Tensor) -> None:
        """(Re)registers the sensor_x_idx / sensor_y_idx buffers, re-registered since the number of sensors can change. Persistent, so they are in state_dict."""
        device = self.sensor_x_idx.device if "sensor_x_idx" in self._buffers else x_idx.device # keep the device the model was moved to
        self.register_buffer("sensor_x_idx", x_idx.to(device))
        self.register_buffer("sensor_y_idx", y_idx.to(device))

    def index(self,
              batch: torch.Tensor,
              number_of_sensors: int,
              sensor_indexing: Literal["midline", "top", "bot", "rand", "rand_const", "manual"],
              channel_slice: slice = slice(None),
              seed: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Samples sensor readings from a batch. "rand" draws new points for every batch element on every call,
        every other mode only reads the sensor_x_idx / sensor_y_idx buffers, set beforehand by static_sensor_pick or manual_sensor_pick.

        Input:
            batch: [batch, seq_len, x, y, channels]
            number_of_sensors: how many sensors to sample
            sensor_indexing: "rand", or "midline" / "top" / "bot" / "rand_const" / "manual" (read from the buffers)
            channel_slice: the channels the sensors read
            seed: seeds the "rand" draw (local generator, the global rng is untouched)
        Output:
            sensors_vals: [batch, seq_len, num_sensors, ch]
            sensor_locs: [batch, num_sensors, 2] as (x, y) grid indices
        """
        options = ["midline", "top", "bot", "rand", "rand_const", "manual"]
        assert(sensor_indexing in options), f"[index]: selected sensor mode must be in {options}"

        b, x, y = batch.shape[0], batch.shape[2], batch.shape[3]

        if debug: print(f"[index]: input batch = {batch.shape}, sensor mode = {sensor_indexing}")

        if sensor_indexing == "rand":
            # a local generator, torch.manual_seed here reset the global rng every forward: identical dropout masks / diffusion noise every batch
            generator = torch.Generator().manual_seed(seed) if seed is not None else None
            b_idx, x_idx, y_idx = self.random_sensor_pick(b, (x, y), number_of_sensors, generator=generator)
            batch_perm = batch.permute(0, 2, 3, 1, 4) # [batch, x, y, seq_len, channels]
            sensors = batch_perm[b_idx, x_idx, y_idx][..., channel_slice].transpose(1, 2) # indexing gives [batch, num_sensors, seq_len, ch] -> [batch, seq_len, num_sensors, ch]
            locs = torch.stack([x_idx, y_idx], dim=-1)

        else:
            assert("sensor_x_idx" in self._buffers), f"[index]: \"{sensor_indexing}\" reads the cached sensors, call static_sensor_pick / manual_sensor_pick first"
            x_idx, y_idx = self.sensor_x_idx, self.sensor_y_idx

            sensors = batch[:, :, x_idx, y_idx, channel_slice] # [batch, seq_len, num_sensors, ch]
            locs = torch.stack([x_idx, y_idx], dim=-1).unsqueeze(0).expand(b, number_of_sensors, 2)

        locs = locs.to(batch.device)

        if debug: print(f"[index]: sensors = {sensors.shape}, locs = {locs.shape}")

        return sensors, locs

    def forward(self, batch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        The shared sensor -> field forward pass, the only method the training loop calls. Samples the sensors and, when normalize_outputs,
        normalises them with the running stats (updated in training only), then hands them to the subclass's predict(sensors_vals, sensors_locs).
        Expects the subclass to define output_size, seq_len, in_channels, out_channels, num_sensors, indexing_method, normalize_outputs, momentum.

        Input:
            batch: [batch, seq_len, x, y, out_channels]
        Output:
            (output, target): both [batch, x, y, out_channels], normalised in training, physical in eval.
            With prediction_mode "full" both are [batch, seq_len, x, y, out_channels] in training (and when not normalize_outputs), the last frame in eval.
        """
        self.extra_losses = {} # predict refills it for this batch
        batch = self.standard_input(batch, self.output_size, self.seq_len, self.out_channels)
        # [batch, seq, numsens, channels], [batch, numsens, 2]
        sensors_vals, sensors_locs = self.index(batch,
                                                number_of_sensors=self.num_sensors,
                                                sensor_indexing=self.indexing_method,
                                                channel_slice=slice(0, self.in_channels, None),
                                                seed=self.index_seed)

        target = batch if self.prediction_mode == "full" else batch[:, -1] # every frame supervised, or [batch, x, y, channels] the last timestep

        if not self.normalize_outputs:
            out = self.predict(sensors_vals, sensors_locs)
            return out, target

        # stats only move in training, but the sensors are normalised in both modes so eval sees the same input scale
        if self.training:
            self.update_running_stats(sensors_vals, self.in_channels, self.out_channels, self.momentum)

            if debug:
                print(f"[{type(self).__name__}]: momentum = {self.momentum}")
                print(f"[{type(self).__name__}]: input mean = {self.input_mean}, output mean = {self.output_mean}")
                print(f"[{type(self).__name__}]: input std = {self.input_std},   output std = {self.output_std}")

        sensors_vals = self.normalise(sensors_vals, self.input_mean, self.input_std, dim=-1)
        out = self.predict(sensors_vals, sensors_locs)

        if self.training:
            return out, self.normalise(target, self.output_mean, self.output_std, dim=-1) # loss in normalised space
        elif self.prediction_mode == "full":
            return self.denormalise(out, self.output_mean, self.output_std, dim=-1)[:, -1], target[:, -1] # physical units, last frame
        else:
            return self.denormalise(out, self.output_mean, self.output_std, dim=-1), target # physical units

    #! sudo abstract method
    def predict(self, sensors_vals: torch.Tensor, sensors_locs: torch.Tensor) -> torch.Tensor:
        """
        The model itself, called by forward. Models that override forward (e.g. diffusion) need not implement it.

        Input:
            sensors_vals: [batch, seq_len, num_sensors, in_channels]
            sensors_locs: [batch, num_sensors, 2]
        Output:
            [batch, x, y, out_channels] (or [batch, seq_len, x, y, out_channels] with prediction_mode "full")
        """
        raise NotImplementedError(f"[{type(self).__name__}]: implement predict, or override forward")

    @property
    def params_device(self):
        """Output: the torch.device the model's parameters live on."""
        return next(self.parameters()).device

if __name__ == "__main__":
    pass