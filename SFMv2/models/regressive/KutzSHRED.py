"""
KutzSHRED: the reference pyshred SHRED (Kutz et al.), an lstm over the sensor window decoded by an mlp into the full field, wrapped in the shared forward / normalisation api.

Globals:
    - debug: when True, prints the running stats and turns on autograd anomaly detection

Authors: text = Claude Opus 5 | code = Gabriel Bray
"""

import torch
import pyshred as ps
from dataclasses import dataclass, field
from SFM.models.abstract import ModelClass

# --- Developer Debug Flags ---
debug = False
torch.autograd.set_detect_anomaly(debug)

@dataclass(eq=False, repr=False) #! eq=False keeps nn.Module's hash, repr=False keeps ModelClass's repr
class KutzSHRED(ModelClass):
    """
    The reference pyshred SHRED (Kutz et al.), lstm encoder + mlp decoder.
    A dataclass whose fields are the arguments stored on self, the shared api is inherited from ModelClass (abstract.py).

    Fields:
        output_size: (x, y) of one snapshot
        seq_len: timesteps in the sensor window
        num_sensors: number of sensors
        in_channels: channels the sensors read
        out_channels: channels of the field the model outputs
        indexing_method: sensor layout handed to index (abstract.py)
        device: the device the model runs on
        hidden_size: width of the lstm hidden state
        hidden_layers: stacked lstm layers
        dropout: dropout of the mlp decoder
        decoder_layer_sizes: hidden widths of the mlp decoder
        normalize_outputs: normalises the sensors and the target with the running stats
        momentum: momentum of the running stats
    """
    output_size:          tuple[int, int]
    seq_len:              int
    num_sensors:          int
    in_channels:          int
    out_channels:         int
    indexing_method:      str
    device:               torch.device | str
    hidden_size:          int = 256
    hidden_layers:        int = 1
    dropout:              float = 0.1
    decoder_layer_sizes:  list[int] = field(default_factory=lambda: [512, 1024])
    normalize_outputs:    bool = True
    momentum:             float = 0.05

    def __post_init__(self) -> None:
        """Builds the pyshred lstm (with layernorm) and mlp, and initialises them for num_sensors * in_channels inputs and a flattened field output."""
        super().__init__()

        self.flattened_output_size: int = self.output_size[0] * self.output_size[1] * self.out_channels

        self.lstm  = ps.LSTM(hidden_size=self.hidden_size, num_layers=self.hidden_layers, layer_norm=True)
        self.mlp   = ps.MLP(hidden_sizes=self.decoder_layer_sizes, dropout=self.dropout)
        self.model = ps.SHRED(self.lstm, self.mlp)

        self.model.sequence.initialize(input_size=self.num_sensors * self.in_channels, lags=self.seq_len, decoder_type=type(self.model.decoder).__name__)
        self.model.decoder.initialize(input_size=self.hidden_size, output_size=self.flattened_output_size)
        self.model.to(self.device)

    def forward(self, batch):
        """
        Samples the sensors and, when normalize_outputs, normalises them with the running stats (updated in training only).

        Input:
            batch: [batch, seq_len, x, y, out_channels]
        Output:
            (output, target): both [batch, x, y, out_channels], normalised in training, physical in eval
        """
        batch        = self.standard_input(batch, self.output_size, self.seq_len, self.out_channels)
        return_dict  = self.index(batch, self.num_sensors, self.indexing_method, return_locations=False, channel_slice=slice(0, self.in_channels, None))
        sensors_vals = return_dict["sensors_vals"]   # [batch, seq, numsens, channels]
        target       = return_dict["target"]         # [batch, x, y, channels]

        if not self.normalize_outputs:
            out = self.predict(sensors_vals)
            return out, target

        # stats only move in training, but the sensors are normalised in both modes so eval sees the same input scale
        if self.training:
            self.update_running_stats(sensors_vals, self.in_channels, self.out_channels, self.momentum)

            if debug:
                print(f"[{type(self).__name__}]: momentum = {self.momentum}")
                print(f"[KutzSHRED]: input mean = {self.input_mean}, output mean = {self.output_mean}")
                print(f"[KutzSHRED]: input std = {self.input_std}, output std = {self.output_std}")

        sensors_vals = self.normalise(sensors_vals, self.input_mean, self.input_std, dim=-1)
        out = self.predict(sensors_vals)

        if self.training:
            return out, self.normalise(target, self.output_mean, self.output_std, dim=-1) # loss in normalised space
        else:
            return self.denormalise(out, self.output_mean, self.output_std, dim=-1), target # physical units

    def predict(self, sensors_vals: torch.Tensor, sensors_locs: torch.Tensor | None = None) -> torch.Tensor:
        """
        Flattens the sensors per timestep and runs the pyshred lstm + mlp.

        Input:
            sensors_vals: [batch, seq, num_sensors, in_channels]
            sensors_locs: unused, kept for the shared predict signature
        Output:
            [batch, x, y, out_channels]
        """
        out = self.model(sensors_vals.flatten(2))   # [batch, seq, num_sensors * in_channels] -> [batch, x * y * out_channels]

        out = self.standard_output(out, self.output_size, self.out_channels)

        return out


if __name__ == "__main__":
    pass
