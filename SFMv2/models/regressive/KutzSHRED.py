"""
KutzSHRED: the reference pyshred SHRED (Kutz et al.), an lstm over the sensor window decoded by an mlp into the full field, wrapped in the shared forward / normalisation api.

Globals:
    - debug: when True, prints the running stats and turns on autograd anomaly detection

Authors: text = Claude Opus 5 | code = Gabriel Bray
"""

import torch
import pyshred as ps
from dataclasses import dataclass, field
from SFMv2.models.abstract import ModelClass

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
        if self.indexing_method not in ("rand", "manual"): self.static_sensor_pick(self.indexing_method, self.output_size, self.num_sensors) # fixed layouts live in the sensor buffers, "manual" needs model.manual_sensor_pick(pts, output_size) after construction

        self.flattened_output_size: int = self.output_size[0] * self.output_size[1] * self.out_channels

        self.lstm  = ps.LSTM(hidden_size=self.hidden_size, num_layers=self.hidden_layers, layer_norm=True)
        self.mlp   = ps.MLP(hidden_sizes=self.decoder_layer_sizes, dropout=self.dropout)
        self.model = ps.SHRED(self.lstm, self.mlp)

        self.model.sequence.initialize(input_size=self.num_sensors * self.in_channels, lags=self.seq_len, decoder_type=type(self.model.decoder).__name__)
        self.model.decoder.initialize(input_size=self.hidden_size, output_size=self.flattened_output_size)
        self.model.to(self.device)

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
