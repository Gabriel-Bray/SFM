"""
DiffusionUNET: sensor conditioned v-prediction diffusion, a transformer over the sensor tokens conditions a cross attention diffusers UNet2DConditionModel.

Globals:
    - debug: when True, turns on autograd anomaly detection

Authors: text = Claude Opus 5 | code = Gabriel Bray
"""

import tqdm
import torch
import torch.nn as nn
from diffusers import UNet2DConditionModel
from dataclasses import dataclass
from SFM.models.regressive.Transformer import Tokenizer
from SFM.models.diffusion.abstract import DiffusionAbstract

# --- Developer Debug Flags ---
debug = False
torch.autograd.set_detect_anomaly(debug)

@dataclass(eq=False, repr=False) #! eq=False keeps nn.Module's hash, repr=False keeps ModelClass's repr
class DiffusionUNET(DiffusionAbstract):
    """
    Sensor conditioned diffusion: a transformer over the sensor tokens conditions a cross attention diffusers UNet2DConditionModel.
    forward / inference / prepare come from DiffusionAbstract (abstract.py).

    Fields:
        DiffusionAbstract's fields come first (output_size ... momentum), dropout is the dropout of the UNet
        condition_transformer_d_model / _n_head / _layers / _dim_ffd: token width, heads, layers and feedforward width of the conditioner
    """
    # DiffusionAbstract's fields come first (output_size ... momentum)
    condition_transformer_d_model:  int = 128
    condition_transformer_n_head:   int = 4
    condition_transformer_layers:   int = 4
    condition_transformer_dim_ffd:  int = 256

    def __post_init__(self):
        """Builds the sensor Tokenizer + transformer conditioner and the cross attention UNet sized to output_size padded up to a multiple of 8."""
        super().__post_init__() # schedulers + ModelClass.__init__

        _, self.padded_size, _ = DiffusionUNET.pad_to_divisable(torch.zeros((1, 1, *self.output_size)), 8)

        self.tokenizer = Tokenizer(input_ch     = self.seq_len * self.in_channels if self.tokenizer_mode == "sequence" else self.in_channels,
                                   d_model      = self.condition_transformer_d_model,
                                   norm_to_max  = max(*self.output_size))

        self.condition_transformer = nn.TransformerEncoder(
            encoder_layer=nn.TransformerEncoderLayer(
                d_model         = self.condition_transformer_d_model,
                nhead           = self.condition_transformer_n_head,
                dim_feedforward = self.condition_transformer_dim_ffd,
                batch_first     = True,
            ),
            num_layers = self.condition_transformer_layers,
        )

        self.unet = UNet2DConditionModel(
            sample_size=self.padded_size,
            in_channels=self.out_channels,
            out_channels=self.out_channels,
            layers_per_block=2,
            block_out_channels=(32, 64, 128, 256),
            down_block_types=(
                "DownBlock2D",
                "CrossAttnDownBlock2D",
                "CrossAttnDownBlock2D",
                "CrossAttnDownBlock2D",
            ),
            up_block_types=(
                "CrossAttnUpBlock2D",
                "CrossAttnUpBlock2D",
                "CrossAttnUpBlock2D",
                "UpBlock2D",
            ),
            cross_attention_dim=self.condition_transformer_d_model,
            dropout=self.dropout,
        )

    def to_unet(self, x: torch.Tensor):
        """[batch, x, y, c] -> zero padded [batch, c, row, col]."""
        return DiffusionUNET.pad_to_divisable(x.permute(0, 3, 1, 2), 8)[0]

    def from_unet(self, x: torch.Tensor):
        """Zero padded [batch, c, row, col] -> [batch, x, y, c]."""
        return x[:, :, :self.output_size[0], :self.output_size[1]].permute(0, 2, 3, 1)

    def _model_pass(self, x, t, condition):
        """
        One UNet call, padding in and chopping out.

        Input:
            x: [batch, x, y, out_channels], the noisy field
            t: the timestep, one or [batch]
            condition: [batch, tokens, condition_transformer_d_model], the conditioner's output
        Output:
            [batch, x, y, out_channels]
        """
        return self.from_unet(self.unet(self.to_unet(x), t, condition).sample)

    def _forward(self,
                condition:  torch.Tensor,
                locations:  torch.Tensor,
                target:     torch.Tensor,
                ):
        """
        Noises the target at a random timestep and predicts its velocity.

        Input:
            condition: [batch, seq_len, num_sensors, in_channels], the normalised sensors
            locations: [batch, num_sensors, 2] as (x, y) grid indices
            target: [batch, x, y, out_channels], normalised
        Output:
            (v_pred, v_target): both [batch, x, y, out_channels]
        """

        assert(target.shape[1:] == (*self.output_size, self.out_channels))

        batch       = target.shape[0]
        device      = target.device
        noise       = torch.randn_like(target)
        timesteps   = torch.randint(0, self.ddpm_scheduler.config.num_train_timesteps, (batch,), device=device).long()

        ctx         = self.condition_transformer(self.tokenizer.sensor(condition, locations, mode=self.tokenizer_mode))

        noisy       = self.ddpm_scheduler.add_noise(target, noise, timesteps) # x_t = α·x₀ + σ·ε   (model input)

        v_target    = self.ddpm_scheduler.get_velocity(target, noise, timesteps) # v = α·ε − σ·x₀   (training target)

        with torch.autocast(str(self.device), dtype=torch.bfloat16):
            v_pred = self._model_pass(noisy, timesteps, ctx)

        v_pred = v_pred.float()

        return v_pred, v_target

    @torch.no_grad()
    def _inference(
        self,
        condition:     torch.Tensor,
        locations:     torch.Tensor,
        target:        torch.Tensor | None = None,
        seed:          int | None = None,
        eta:           float = 0.0,
    ) -> torch.Tensor:
        """
        DDIM samples a field from noise under the condition, keeping every step.

        Input:
            condition: [batch, seq_len, num_sensors, in_channels], the normalised sensors
            locations: [batch, num_sensors, 2] as (x, y) grid indices
            target: optional [batch, x, y, out_channels] normalised target, only used to record v_target in the history
            seed: seeds the sampling noise, None uses the global rng
            eta: DDIM eta, 0.0 is deterministic
        Output:
            (sample [batch, x, y, out_channels], history): history is a list of per step dicts (noisy, v_pred, v_target, prev_sample, pred_original_sample)
        """

        self.eval()

        history     = []
        batch_size  = condition.shape[0]
        generator   = torch.Generator(device=self.device).manual_seed(seed) if seed is not None else None # None -> global rng, a fresh unseeded Generator repeats the same noise every call

        self.ddim_scheduler.set_timesteps(self.num_inference_timesteps, device=self.device)

        ctx = self.condition_transformer(self.tokenizer.sensor(condition, locations, mode=self.tokenizer_mode))

        original_noise = torch.randn(batch_size, self.output_size[0], self.output_size[1], self.out_channels, device=self.device, generator=generator)
        x = original_noise

        for t in tqdm.tqdm(self.ddim_scheduler.timesteps, colour="green", desc="Sampling", leave=False):

            with torch.autocast(str(self.device), dtype=torch.bfloat16):
                v_pred = self._model_pass(x, t, ctx)

            v_pred = v_pred.float()

            stepped = self.ddim_scheduler.step(v_pred, t, x, generator=generator, eta=eta)

            if target is not None:
                v_target = self.ddpm_scheduler.get_velocity(target, original_noise, t)

            history.append({
                "noisy": x.cpu().detach(),
                "v_pred" : v_pred.cpu().detach(),
                "v_target" : v_target.cpu().detach() if target is not None else None,
                "prev_sample": stepped.prev_sample.cpu().detach(),
                "pred_original_sample": stepped.pred_original_sample.cpu().detach(),
            })

            x = stepped.prev_sample

        return x, history


if __name__ == "__main__":
    pass
