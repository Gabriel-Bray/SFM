"""
SHRED: simplified SHRED (Kutz et al.), a stacked lstm over the sensor window decoded by linear / relu / dropout blocks into the full field.
MambaMLP: the same model with a huggingface Mamba2Model encoder in place of the lstm.

Globals:
    - debug: when True, prints the running stats and turns on autograd anomaly detection

Authors: text = Claude Opus 5 | code = Gabriel Bray
"""

import torch
import torch.nn as nn
from typing import Any, ClassVar
from dataclasses import dataclass, field
from transformers import Mamba2Config, Mamba2Model
from SFM.models.abstract import ModelClass
from SFM.model_helpers.FourierEncoder import FourierEncoder

# --- Developer Debug Flags ---
debug = False
torch.autograd.set_detect_anomaly(debug)

@dataclass(eq=False, repr=False) #! eq=False keeps nn.Module's hash, repr=False keeps ModelClass's repr
class SHRED(ModelClass):
    """
    Simplified SHRED (Kutz et al.), lstm encoder + mlp decoder.
    A dataclass whose fields are the arguments stored on self, the shared api is inherited from ModelClass (abstract.py).

    Fields:
        output_size: (x, y) of one snapshot
        seq_len: timesteps in the sensor window
        num_sensors: number of sensors
        in_channels: channels the sensors read
        out_channels: channels of the field the model outputs
        indexing_method: sensor layout handed to index (abstract.py)
        device: the device the model runs on
        hidden_size: width of the encoder hidden state
        hidden_layers: stacked lstm / mamba2 layers
        dropout: dropout of the mlp decoder
        decoder_layer_sizes: hidden widths of the mlp decoder
        use_layernorm: layernorm on the encoder output before the decoder
        normalize_outputs: normalises the sensors and the target with the running stats
        momentum: momentum of the running stats
        locations_retrofit: appends a fourier embedding of each sensor location as an extra [seq_len] "sensor" series
        lstm_input_proj: linear projection of the sensors to hidden_size before the lstm
        prediction_mode: "last" decodes the final hidden state only, "full" decodes (and supervises) every timestep
        index_seed: ClassVar, seeds the "rand" sensor draw in forward (0 reuses the same draw every call, None draws fresh)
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
    decoder_layer_sizes:  list[int] = field(default_factory=lambda: [512, 2048])
    use_layernorm:        bool = True
    normalize_outputs:    bool = True
    momentum:             float = 0.05
    locations_retrofit:   bool = True
    lstm_input_proj:      bool = False
    prediction_mode:      str = "last"
    index_seed:           ClassVar[int | None] = 0 # forward reseeds the "rand" sensor draw every call

    def __post_init__(self) -> None:
        """Checks the fields, builds the optional location embedding, then the lstm encoder, the optional layernorm and the mlp decoder."""
        super().__init__()
        if self.indexing_method not in ("rand", "manual"): self.static_sensor_pick(self.indexing_method, self.output_size, self.num_sensors, seed=0) # fixed layouts live in the sensor buffers, "manual" needs model.manual_sensor_pick(pts, output_size) after construction

        assert(self.prediction_mode in ("last", "full")),              f"[SHRED]: prediction_mode should be [last, full] got {self.prediction_mode}"
        assert(not self.locations_retrofit or self.seq_len % 2 == 0),  f"[SHRED]: locations_retrofit embeds each location to a seq_len series, FourierEncoder needs it even, got {self.seq_len}"
        assert(self.in_channels <= self.out_channels),                 f"[SHRED]: sensors are sliced from the target channels, in_channels {self.in_channels} > out_channels {self.out_channels}"
        assert(len(self.decoder_layer_sizes) > 0),                      "[SHRED]: decoder_layer_sizes must have at least one layer"
       
        self.flattened_output_size: int = self.output_size[0] * self.output_size[1] * self.out_channels
        self.activation = nn.ReLU

        # each location's sinusoid is a [seq_len] series fed in as an extra "sensor", so retrofit doubles the sensor count
        self.num_tokens: int = self.num_sensors * (2 if self.locations_retrofit else 1)
        if self.locations_retrofit:
            self.positionalEmbeding = FourierEncoder(2, embed_dim=self.seq_len, norm_to_max=max(*self.output_size))

        # --- encoder ---
        self._init_lstm()

        # --- decoder ---
        if self.use_layernorm: self.layer_norm = nn.LayerNorm(self.hidden_size)
        self._init_mlp_decoder()

    def _init_lstm(self) -> None:
        """Builds the optional input projection and the stacked nn.LSTM encoder."""
        if self.lstm_input_proj:
            self.input_proj = nn.Linear(self.num_tokens * self.in_channels, self.hidden_size)

        _kwargs: dict[str, Any] = dict(
            input_size  = self.hidden_size if self.lstm_input_proj else self.num_tokens * self.in_channels,
            hidden_size = self.hidden_size,
            num_layers  = self.hidden_layers,
            batch_first = True,
        )
        self.encoder = nn.LSTM(**_kwargs)

    def _init_mlp_decoder(self) -> None:
        """Builds the linear / relu / dropout blocks widening the hidden state out to a flattened field."""
        decoder = nn.ModuleList()

        previous_layer_size = self.hidden_size
        for size in self.decoder_layer_sizes:
            decoder.append(nn.Linear(previous_layer_size, size))
            decoder.append(self.activation())
            decoder.append(nn.Dropout(self.dropout))
            previous_layer_size = size

        decoder.append(nn.Linear(self.decoder_layer_sizes[-1], self.flattened_output_size))
        self.decoder: nn.Sequential = nn.Sequential(*decoder)

    def predict(self, sensors_vals: torch.Tensor, sensors_locs: torch.Tensor | None = None) -> torch.Tensor:
        """
        Runs the (optionally projected) sensor window through the lstm and decodes the last layer's final hidden state, or every timestep's output.

        Input / Output: as ModelClass.predict (abstract.py)
        """
        # concat after normalisation so the sinusoid "sensors" stay out of the running stats
        if self.locations_retrofit:
            pos = self.positionalEmbeding(sensors_locs.float()).transpose(1, 2)                         # [B, numsens, seq] -> [B, seq, numsens]
            sensors_vals = torch.cat([sensors_vals, pos[..., None].expand_as(sensors_vals)], dim=2)     # [B, seq, 2*numsens, channels]

        inpt = sensors_vals.flatten(2)
        B    = inpt.shape[0]

        h_0 = torch.zeros(self.hidden_layers, B, self.hidden_size, device=inpt.device)
        c_0 = torch.zeros(self.hidden_layers, B, self.hidden_size, device=inpt.device)

        if self.lstm_input_proj:
            inpt = self.input_proj(inpt)

        seq_out, (h_out, _) = self.encoder(inpt, (h_0, c_0))    # seq_out [B, S, hidden], h_out [layers, B, hidden]
        hidden_vec = h_out[-1] if self.prediction_mode == "last" else seq_out

        if self.use_layernorm:
            hidden_vec = self.layer_norm(hidden_vec)

        out = self.decoder(hidden_vec)

        if self.prediction_mode == "last":
            return self.standard_output(out, self.output_size, self.out_channels)       # [B, x, y, C]
        else:
            return out.view(*hidden_vec.shape[:2], *self.output_size, self.out_channels) # [B, S, x, y, C]

    def __getattr__(self, name: str):
        """
        Aliases for the Kutz SHRED attribute names, every other name falls through to nn.Module (which holds the submodules).

        Input:
            name: "lstm" -> self.encoder, "layer{i}" -> the i-th linear of the decoder (i a single digit)
        Output:
            the aliased module, or whatever nn.Module.__getattr__ returns
        """
        if name == "lstm":
            return self.encoder
        if name[:-1] == "layer":
            return self.decoder[3*int(name[-1])]
        return super().__getattr__(name)

@dataclass(eq=False, repr=False) #! eq=False keeps nn.Module's hash, repr=False keeps ModelClass's repr
class MambaMLP(ModelClass):
    """
    SHRED with a mamba2 encoder: huggingface Mamba2Model encoder + mlp decoder.
    A dataclass whose fields are the arguments stored on self, the shared api is inherited from ModelClass (abstract.py).

    Fields:
        output_size: (x, y) of one snapshot
        seq_len: timesteps in the sensor window
        num_sensors: number of sensors
        in_channels: channels the sensors read
        out_channels: channels of the field the model outputs
        indexing_method: sensor layout handed to index (abstract.py)
        device: the device the model runs on
        hidden_size: width of the encoder hidden state
        hidden_layers: stacked mamba2 layers
        dropout: dropout of the mlp decoder
        decoder_layer_sizes: hidden widths of the mlp decoder
        use_layernorm: layernorm on the encoder output before the decoder
        normalize_outputs: normalises the sensors and the target with the running stats
        momentum: momentum of the running stats
        locations_retrofit: appends a fourier embedding of each sensor location as an extra [seq_len] "sensor" series
        prediction_mode: "last" decodes the final timestep only, "full" decodes (and supervises) every timestep
        index_seed: ClassVar, seeds the "rand" sensor draw in forward (None draws fresh sensors every call)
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
    decoder_layer_sizes:  list[int] = field(default_factory=lambda: [512, 2048])
    use_layernorm:        bool = True
    normalize_outputs:    bool = True
    momentum:             float = 0.05
    locations_retrofit:   bool = True
    prediction_mode:      str = "last"
    index_seed:           ClassVar[int | None] = None

    def __post_init__(self) -> None:
        """Checks the fields, builds the optional location embedding, then the mamba2 encoder, the optional layernorm and the mlp decoder."""
        super().__init__()
        
        assert(self.prediction_mode in ("last", "full")),              f"[MambaMLP]: prediction_mode should be [last, full] got {self.prediction_mode}"
        assert(not self.locations_retrofit or self.seq_len % 2 == 0),  f"[MambaMLP]: locations_retrofit embeds each location to a seq_len series, FourierEncoder needs it even, got {self.seq_len}"
        assert(self.in_channels <= self.out_channels),                 f"[MambaMLP]: sensors are sliced from the target channels, in_channels {self.in_channels} > out_channels {self.out_channels}"
        assert(len(self.decoder_layer_sizes) > 0),                      "[MambaMLP]: decoder_layer_sizes must have at least one layer"
       
        if self.indexing_method not in ("rand", "manual"): self.static_sensor_pick(self.indexing_method, self.output_size, self.num_sensors, seed=0) # fixed layouts live in the sensor buffers, "manual" needs model.manual_sensor_pick(pts, output_size) after construction

        self.flattened_output_size: int = self.output_size[0] * self.output_size[1] * self.out_channels
        self.activation = nn.ReLU

        # each location's sinusoid is a [seq_len] series fed in as an extra "sensor", so retrofit doubles the sensor count
        self.num_tokens: int = self.num_sensors * (2 if self.locations_retrofit else 1)
        
        if self.locations_retrofit:
            self.positionalEmbeding = FourierEncoder(2, embed_dim=self.seq_len, norm_to_max=max(*self.output_size))

        # --- encoder ---
        self._init_mamba2()

        # --- decoder ---
        if self.use_layernorm: 
            self.layer_norm = nn.LayerNorm(self.hidden_size)
        
        self._init_mlp_decoder()

    def _init_mamba2(self) -> None:
        """Builds the input projection (always on, mamba2 takes hidden_size embeddings) and the huggingface Mamba2Model encoder."""
        head_dim = 16                                   # any divisor of expand*hidden_size
        expand   = 2
        config = Mamba2Config(
            vocab_size         = 1,                     # unused, we feed inputs_embeds; keep tiny so no 32k embedding table is built
            hidden_size        = self.hidden_size,
            num_hidden_layers  = self.hidden_layers,
            expand             = expand,
            head_dim           = head_dim,
            num_heads          = expand * self.hidden_size // head_dim,
            state_size         = 256,
            n_groups           = 1,
            conv_kernel        = 4,
            chunk_size         = self.seq_len,          # one chunk covers the whole sensor window
            use_cache          = False,
            use_bias           = False,
            use_conv_bias      = True,
            residual_in_fp32   = True,
            rescale_prenorm_residual = False,
            tie_word_embeddings = False,
        )
        self.input_proj = nn.Linear(self.num_tokens * self.in_channels, self.hidden_size)
        self.encoder    = Mamba2Model(config)

    def _init_mlp_decoder(self) -> None:
        """Builds the linear / relu / dropout blocks widening the hidden state out to a flattened field."""
        decoder = nn.ModuleList()

        previous_layer_size = self.hidden_size
        for size in self.decoder_layer_sizes:
            decoder.append(nn.Linear(previous_layer_size, size))
            decoder.append(self.activation())
            decoder.append(nn.Dropout(self.dropout))
            previous_layer_size = size

        decoder.append(nn.Linear(self.decoder_layer_sizes[-1], self.flattened_output_size))
        self.decoder: nn.Sequential = nn.Sequential(*decoder)

    def predict(self, sensors_vals: torch.Tensor, sensors_locs: torch.Tensor | None = None) -> torch.Tensor:
        """
        Projects the sensor window to hidden_size, runs it through mamba2 and decodes the final timestep, or every timestep.

        Input / Output: as ModelClass.predict (abstract.py)
        """
        if self.locations_retrofit:
            pos = self.positionalEmbeding(sensors_locs.float()).transpose(1, 2)                                 # [B, numsens, seq] -> [B, seq, numsens]
            sensors_vals = torch.cat([sensors_vals, pos[..., None].expand_as(sensors_vals)], dim=2)     # [B, seq, 2*numsens, channels]

        inpt = sensors_vals.flatten(2)

        seq_out = self.encoder(inputs_embeds=self.input_proj(inpt), use_cache=False).last_hidden_state          # [B, S, hidden]
        hidden_vec = seq_out[:, -1] if self.prediction_mode == "last" else seq_out

        if self.use_layernorm:
            hidden_vec = self.layer_norm(hidden_vec)

        out = self.decoder(hidden_vec)

        if self.prediction_mode == "last":
            return self.standard_output(out, self.output_size, self.out_channels)                                # [B, x, y, C]
        else:
            return out.view(*hidden_vec.shape[:2], *self.output_size, self.out_channels)                         # [B, S, x, y, C]

