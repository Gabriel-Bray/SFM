"""
DiffusionAbstract: shared v-prediction diffusion api (DDPM train / DDIM inference schedulers, sensor prep, losses), subclasses supply _forward and _inference.
DiffusionUNET: sensor conditioned diffusion with a transformer conditioner and a cross attention diffusers UNet2DConditionModel.

Globals:
    - debug: when True, turns on autograd anomaly detection
"""

import tqdm
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import UNet2DConditionModel, DDPMScheduler, DDIMScheduler
from SFM.models.transformer import Tokenizer
from SFM.models.abstract import ModelClass
from dataclasses import dataclass

# --- Developer Debug Flags ---
debug = False
torch.autograd.set_detect_anomaly(debug)

@dataclass(eq=False, repr=False) #! eq=False keeps nn.Module's hash, repr=False keeps ModelClass's repr
class DiffusionAbstract(ModelClass):
    """
    Shared v-prediction diffusion api. A subclass appends its own fields and implements _forward (training) and _inference (sampling).
    A dataclass whose fields are the arguments stored on self, the shared api is inherited from ModelClass (abstract.py).

    Fields:
        output_size: (x, y) of one snapshot
        num_sensors: number of sensors
        seq_len: timesteps in the sensor window
        in_channels: channels the sensors read
        out_channels: channels of the field the model outputs
        indexing_method: sensor layout handed to index (abstract.py)
        device: the device the model runs on
        num_train_timesteps: diffusion steps of the training schedule
        num_inference_timesteps: DDIM steps at inference
        dropout: dropout of the subclass's network
        tokenizer_mode: "sequence" or "point" sensor tokens (Tokenizer, transformer.py)
        momentum: momentum of the running stats
    """
    #! subclasses append their own fields after these, so every field past device needs a default
    output_size:             tuple[int, int]
    num_sensors:             int
    seq_len:                 int
    in_channels:             int
    out_channels:            int
    indexing_method:         str
    device:                  str
    num_train_timesteps:     int = 1000
    num_inference_timesteps: int = 50
    dropout:                 float = 0.1
    tokenizer_mode:          str = "sequence"
    momentum:                float = 0.05

    def __post_init__(self):
        """Builds the DDPM (training) and DDIM (inference) schedulers, linear betas and v-prediction."""
        super().__init__()
        assert(self.tokenizer_mode in ["sequence", "point"]), f"[{type(self).__name__}]: tokenizer_mode should be [sequence, point] got, {self.tokenizer_mode}!"

        # --- scheulers for standard inference ---
        sch_kwargs = dict(
            num_train_timesteps=self.num_train_timesteps,
            beta_schedule="linear",
            clip_sample=False,
        )

        self.ddpm_scheduler = DDPMScheduler(**sch_kwargs, prediction_type="v_prediction")
        self.ddim_scheduler = DDIMScheduler(**sch_kwargs, prediction_type="v_prediction")

    def forward(self, batch):
        """
        Samples the sensors and target (always normalised with the running stats, updated in training only) and predicts the velocity at a random timestep.

        Input:
            batch: [batch, seq_len, x, y, out_channels]
        Output:
            (v_pred, v_target): both [batch, x, y, out_channels], the loss lives in v space
        """
        condition, locations, normalized_target, _ = self.prepare(batch)
        v_pred, v_target = self._forward(condition, locations, normalized_target)
        return v_pred, v_target

    @torch.no_grad()
    def inference(self, batch, seed: int | None = None, eta: float = 0.0):
        """
        What generate_test_dataset calls, DDIM samples the field for a batch.

        Input:
            batch: [batch, seq_len, x, y, out_channels]
            seed: seeds the sampling noise, None uses the global rng
            eta: DDIM eta, 0.0 is deterministic
        Output:
            (output, target): both [batch, x, y, out_channels] in physical units
        """
        condition, locations, normalized_target, raw_target = self.prepare(batch)
        x, _ = self._inference(condition, locations, normalized_target, seed=seed, eta=eta)
        return self.denormalise(x, self.output_mean, self.output_std, dim=-1), raw_target # physical units

    def prepare(self, batch):
        """
        Samples the sensors and the target from a batch and normalises both with the running stats (updated in training only).

        Input:
            batch: [batch, seq_len, x, y, out_channels]
        Output:
            (sensors_vals, sensors_locs, target, raw_target): normalised sensors [batch, seq_len, num_sensors, in_channels], locations [batch, num_sensors, 2],
            normalised target and physical target, both [batch, x, y, out_channels]
        """
        batch        = self.standard_input(batch, self.output_size, self.seq_len, self.out_channels)
        
        return_dict  = self.index(batch, 
                                  self.num_sensors, 
                                  self.indexing_method, 
                                  True, 
                                  slice(0, self.in_channels, None))
        
        sensors_vals = return_dict["sensors_vals"]   # [batch, seq, numsens, channels]
        sensors_locs = return_dict["sensor_locs"]    # [batch, numsens, 2]
        raw_target   = return_dict["target"]         # [batch, x, y, channels]

        # stats only move in training, but the sensors are normalised in both modes so eval sees the same input scale
        if self.training:
            self.update_running_stats(sensors_vals, self.in_channels, self.out_channels, self.momentum)

        norm_sensors_vals   = self.normalise(sensors_vals, self.input_mean, self.input_std, dim=-1)
        norm_target         = self.normalise(raw_target, self.output_mean, self.output_std, dim=-1)
        
        return norm_sensors_vals, sensors_locs, norm_target, raw_target

    @staticmethod
    def pad_to_divisable(tensor: torch.Tensor, divisor: int):
        """
        Zero pads the last two dims up to a multiple of divisor.

        Input:
            tensor: [batch, c, x, y]
            divisor: the multiple to pad up to
        Output:
            (padded tensor [batch, c, row, col], (row, col), (padX, padY))
        """
        B, C, X, Y = tensor.shape
        Xnew  = -(-X // divisor) * divisor
        Ynew  = -(-Y // divisor) * divisor
        padX = Xnew - X
        padY = Ynew - Y

        return F.pad(tensor, (0, padY, 0, padX)), (Xnew, Ynew), (padX, padY)

