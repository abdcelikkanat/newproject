import os
import time
import math
import torch
import argparse
import numpy as np
from torch import device
from functools import partial
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader, BatchSampler, RandomSampler
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data.distributed import DistributedSampler
from src.utils import set_seed
from src.tokenizer import KmerTokenizer
from src.pairdataset import PairDataset
from src.windowdataset import WindowDataset
from src.halfdataset import HalfDataset


# Activations of the hidden layers: UncertainGen uses Sigmoid, SemiBin2 uses LeakyReLU. 'gelu' is the usual activation
# of the feedforward block of a transformer, and the default of AttentionModel.
ACTIVATIONS = {
    'sigmoid': torch.nn.Sigmoid, 'leaky_relu': torch.nn.LeakyReLU, 'gelu': torch.nn.GELU, 'relu': torch.nn.ReLU,
}

# The angular frequency of the highest rotary frequency band, in radians per token. With the k-mers numbered with
# stride 1 a token step is one base, so a period of p bases is 2*pi/p radians per token, and 2*pi/3 puts the band on the
# three base periodicity the genetic code induces in a coding region (see notes/attention_model.tex).
ROPE_F_MAX_CODON = 2. * math.pi / 3.


class Model(torch.nn.Module):
    def __init__(
            self, input_dim:int, out_dim:int=100, seed:int=0, num_layers:int=1, hidden_dim:int=512,
            activation:str="sigmoid"
    ):
        """
        Initialize the model
        Arguments:
            num_layers: Number of hidden layers of each encoder (SemiBin2 uses 2)
            hidden_dim: Size of each hidden layer (SemiBin2 uses 512)
            activation: Activation of the hidden layers, 'sigmoid' (UncertainGen) or 'leaky_relu' (SemiBin2)
        The defaults of 'num_layers', 'hidden_dim' and 'activation' give UncertainGen's architecture, so that the models
        saved before these arguments were added are loaded as they were trained.
        """
        super(Model, self).__init__()

        # Set the parameters
        self.__input_dim = input_dim
        self.__out_dim = out_dim
        self.__seed = seed
        self.__num_layers = num_layers
        self.__hidden_dim = hidden_dim
        self.__activation = activation

        assert num_layers >= 1, "The model needs at least one hidden layer!"
        assert activation in ACTIVATIONS, f"Unknown activation: {activation} (choose from {list(ACTIVATIONS)})"

        # Set the seed
        set_seed(self.__seed)

        # Define the layers
        self.mean_encoder = self.__build_encoder()
        self.cov_encoder = self.__build_encoder()

    def __build_encoder(self):
        """
        Hidden blocks of Linear, BatchNorm, activation and Dropout, followed by a linear output layer
        (the same as UncertainGen's encoders with the defaults, and as Semi_encoding_single of SemiBin2 with
        num_layers=2 and activation='leaky_relu')
        """
        layers, in_dim = [], self.__input_dim
        for _ in range(self.__num_layers):
            layers += [
                torch.nn.Linear(in_dim, self.__hidden_dim, dtype=torch.float),
                torch.nn.BatchNorm1d(self.__hidden_dim, dtype=torch.float),
                ACTIVATIONS[self.__activation](),
                torch.nn.Dropout(0.2),
            ]
            in_dim = self.__hidden_dim
        layers.append(torch.nn.Linear(in_dim, self.__out_dim, dtype=torch.float))

        return torch.nn.Sequential(*layers)

    def forward(self, input: torch.Tensor):
        """
        Forward pass
        """
        mean_embs, cov_embs = self.mean_encoder(input), torch.exp(self.cov_encoder(input))

        return (mean_embs, cov_embs)

    def get_input_dim(self):
        """
        Return the input dimension
        """
        return self.__input_dim

    def get_out_dim(self):
        """
        Return the output dimension
        """
        return self.__out_dim

    def get_seed(self):
        """
        Return the seed value
        """
        return self.__seed

    def get_num_layers(self):
        """
        Return the number of hidden layers
        """
        return self.__num_layers

    def get_hidden_dim(self):
        """
        Return the hidden layer size
        """
        return self.__hidden_dim

    def get_activation(self):
        """
        Return the activation of the hidden layers
        """
        return self.__activation

    def save(self, path:str, training_settings:dict=None):
        """
        Save the model as [kwargs, state_dict, training_settings]: Model(**kwargs) rebuilds the model, and
        training_settings records how it was trained, so that the evaluation can use the same settings (see load_model)
        """
        torch.save([
            {'input_dim': self.get_input_dim(), 'out_dim': self.get_out_dim(), 'seed': self.get_seed(),
             'num_layers': self.get_num_layers(), 'hidden_dim': self.get_hidden_dim(),
             'activation': self.get_activation()},
            self.state_dict(),
            training_settings if training_settings is not None else {},
        ], path)


class RotaryPositionalEmbedding(torch.nn.Module):
    def __init__(self, dim:int, max_positions:int, f_max:float, base:float):
        """
        Rotary positional embeddings (RoPE), rotating the coordinate pair i of the queries and the keys at position m by
        the angle m * theta_i, so that the attention score of two tokens depends on their positions only through the
        offset between them. A contig begins wherever the assembler cut it, so the absolute position of a k-mer in a
        window carries no biology, while the offset between two k-mers does (see notes/attention_model.tex).

        The frequencies are theta_i = f_max * base^(-2i/dim), which is the usual definition scaled by f_max. The scaling
        matters: with f_max = 1, the usual value, theta_0 = 1 radian per token whatever the base, so the shortest period
        the bands can hold is 2*pi, about 6.3 bases, and the three base periodicity of a coding region (2*pi/3, about
        2.09 radians per token) is out of reach. The base only sets how fast the bands decay from theta_0 towards 0, so
        it cannot be used in its place.
        Arguments:
            dim: Size of the head the rotation is applied to, which must be even
            max_positions: Number of positions to precompute the rotations of, i.e. the tokens of a window
            f_max: Angular frequency of the highest band, in radians per token (ROPE_F_MAX_CODON: the codon period)
            base: The bands decay geometrically by this factor over the head (see rope_base_for_window)
        """
        super(RotaryPositionalEmbedding, self).__init__()

        assert dim % 2 == 0, f"RoPE rotates pairs of coordinates, so the head size ({dim}) must be even!"
        assert f_max <= math.pi, (
            f"The highest rotary frequency ({f_max} radians per token) is above the Nyquist frequency of one token per "
            f"base (pi), so it cannot be told apart from a lower one."
        )

        # The angular frequency of each band, theta_i = f_max * base^(-2i/dim)
        frequencies = f_max * base ** (-torch.arange(0, dim, 2, dtype=torch.float) / dim)
        # The rotation angle of each band at each position. The two halves of a head are rotated together (the
        # convention of the usual implementations), so each angle is held twice.
        angles = torch.outer(torch.arange(max_positions, dtype=torch.float), frequencies)
        angles = torch.cat((angles, angles), dim=-1)

        # Shaped to broadcast over the batch and the heads of a tensor of shape B x heads x positions x dim. They are
        # not saved with the model, since they only depend on the arguments above, which are.
        self.register_buffer("cos", angles.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin", angles.sin()[None, None, :, :], persistent=False)

    @staticmethod
    def __rotate_half(x: torch.Tensor):
        """
        Turn the coordinate pairs of the last dimension by a quarter, i.e. map (x1, x2) to (-x2, x1) where x1 and x2 are
        its two halves
        """
        half = x.shape[-1] // 2

        return torch.cat((-x[..., half:], x[..., :half]), dim=-1)

    def forward(self, x: torch.Tensor):
        """
        Rotate the queries or the keys
        Arguments:
            x: A tensor of shape B x heads x positions x dim
        """
        positions = x.shape[-2]
        assert positions <= self.cos.shape[-2], \
            f"The rotations were precomputed for {self.cos.shape[-2]} positions, but {positions} are needed!"
        cos, sin = self.cos[:, :, :positions, :], self.sin[:, :, :positions, :]

        return x * cos + self.__rotate_half(x) * sin


def rope_base_for_window(token_num:int, f_max:float = ROPE_F_MAX_CODON, head_dim:int = 32):
    """
    Return the rotary base that spreads the frequency bands over a window, i.e. the one for which the lowest band
    completes about one turn over the 'token_num' tokens of the window. A band whose period is much longer than the
    window hardly turns over it and carries almost nothing, which is what the base of 10^4 of the language models would
    give here: with a window of 512 bases, more than half of the bands would have a period longer than the window.
    """
    assert token_num > 1, "A window of one token has no offsets to encode!"

    # Solve f_max * base^(-(head_dim - 2)/head_dim) = 2*pi/token_num for the base
    return (f_max * token_num / (2. * math.pi)) ** (head_dim / (head_dim - 2.))


class SelfAttention(torch.nn.Module):
    def __init__(self, d_model:int, num_heads:int, dropout:float, rope: RotaryPositionalEmbedding):
        """
        Multi-head self-attention, with the queries and the keys rotated by RoPE. The rotations are shared with the
        other blocks, since they only depend on the head size and the window.
        """
        super(SelfAttention, self).__init__()

        assert d_model % num_heads == 0, \
            f"The embedding size ({d_model}) must be a multiple of the number of heads ({num_heads})!"

        self.__num_heads = num_heads
        self.__head_dim = d_model // num_heads
        self.__dropout = dropout
        self.rope = rope
        self.qkv = torch.nn.Linear(d_model, 3 * d_model)
        self.out = torch.nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor, keep: torch.Tensor):
        """
        Arguments:
            x: The token representations, a tensor of shape B x L x d_model
            keep: Which tokens take part in the attention, a boolean tensor of shape B x L (False: UNK)
        """
        batch_size, token_num, _ = x.shape

        # Project to the queries, keys and values, and split them over the heads: B x heads x L x head_dim
        qkv = self.qkv(x).reshape(batch_size, token_num, 3, self.__num_heads, self.__head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        query, key, value = qkv[0], qkv[1], qkv[2]

        # Rotate the queries and the keys, so that their inner product depends on the offset between the two tokens
        query, key = self.rope(query), self.rope(key)

        # Let every token attend to the tokens that are not UNK. A boolean mask is True where attention is allowed.
        attention_mask = keep[:, None, None, :]
        output = torch.nn.functional.scaled_dot_product_attention(
            query, key, value, attn_mask=attention_mask, dropout_p=self.__dropout if self.training else 0.
        )

        # Concatenate the heads and project back
        output = output.transpose(1, 2).reshape(batch_size, token_num, -1)

        return self.out(output)


class TransformerBlock(torch.nn.Module):
    def __init__(self, d_model:int, num_heads:int, ffn_mult:int, dropout:float, activation:str,
                 rope: RotaryPositionalEmbedding):
        """
        A pre-norm transformer block: self-attention and a position-wise feedforward block, each over a residual
        connection and each reading a normalized input
        """
        super(TransformerBlock, self).__init__()

        self.norm_attention = torch.nn.LayerNorm(d_model)
        self.attention = SelfAttention(d_model=d_model, num_heads=num_heads, dropout=dropout, rope=rope)
        self.norm_ffn = torch.nn.LayerNorm(d_model)
        self.ffn = torch.nn.Sequential(
            torch.nn.Linear(d_model, ffn_mult * d_model),
            ACTIVATIONS[activation](),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(ffn_mult * d_model, d_model),
        )
        self.dropout = torch.nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, keep: torch.Tensor):
        x = x + self.dropout(self.attention(self.norm_attention(x), keep=keep))
        x = x + self.dropout(self.ffn(self.norm_ffn(x)))

        return x


class AttentionEncoder(torch.nn.Module):
    def __init__(
            self, vocab_size:int, out_dim:int, max_positions:int, num_layers:int, d_model:int, num_heads:int,
            ffn_mult:int, dropout:float, activation:str, rope_f_max:float, rope_base:float, unk_token_id:int,
    ):
        """
        The encoder of AttentionModel, which the arguments are documented on
        """
        super(AttentionEncoder, self).__init__()

        self.__unk_token_id = unk_token_id
        self.__num_layers = num_layers

        self.embedding = torch.nn.Embedding(vocab_size, d_model)
        rope = RotaryPositionalEmbedding(
            dim=d_model // num_heads, max_positions=max_positions, f_max=rope_f_max, base=rope_base
        )
        self.blocks = torch.nn.ModuleList([
            TransformerBlock(
                d_model=d_model, num_heads=num_heads, ffn_mult=ffn_mult, dropout=dropout, activation=activation,
                rope=rope,
            )
            for _ in range(num_layers)
        ])
        # The residual stream of a pre-norm transformer is normalized once more before it is read. With no block there
        # is no residual stream, and leaving the normalization out then keeps the pooled window exactly a linear map of
        # the k-mer profile (see the pooling below), which is what the reduction test checks.
        self.norm = torch.nn.LayerNorm(d_model) if num_layers > 0 else torch.nn.Identity()
        self.out = torch.nn.Linear(d_model, out_dim)

    def forward(self, tokens: torch.Tensor):
        """
        Arguments:
            tokens: The token ids of a batch of windows, a tensor of shape B x L
        Returns:
            One embedding per window, a tensor of shape B x out_dim
        """
        # The UNK tokens, i.e. the k-mers holding a non-standard nucleotide, are left out of the attention and of the
        # pooling. A window of nothing but UNK would leave every token with no token to attend to, which softmax cannot
        # normalize, so its first token is kept and the window is embedded as a window of UNK.
        keep = tokens != self.__unk_token_id
        fully_unknown = ~keep.any(dim=1)
        if bool(fully_unknown.any()):
            keep = keep.clone()
            keep[fully_unknown, 0] = True

        # Embed the tokens and run the blocks
        x = self.embedding(tokens)
        for block in self.blocks:
            x = block(x, keep=keep)
        x = self.norm(x)

        # Average over the tokens. Averaging is what makes the encoder a generalization of the k-mer profile model:
        # with no block, the average of the token embeddings is E^T f, a linear map of the normalized k-mer profile f,
        # so whatever the blocks add is what the arrangement of the k-mers carries over their counts.
        mask = keep.unsqueeze(-1).to(x.dtype)
        pooled = (x * mask).sum(dim=1) / mask.sum(dim=1)

        return self.out(pooled)


class AttentionModel(torch.nn.Module):
    def __init__(
            self, vocab_size:int, max_positions:int, out_dim:int=256, seed:int=0, num_layers:int=2, d_model:int=128,
            num_heads:int=4, ffn_mult:int=2, dropout:float=0.2, activation:str="gelu",
            rope_f_max:float=ROPE_F_MAX_CODON, rope_base:float=0., unk_token_id:int=None,
    ):
        """
        An attention encoder over the k-mers of a window, numbered with stride 1 and in their order
        (KmerTokenizer.encode_tokens), in place of the multilayer perceptron over their counts of Model. Only the mean
        encoder is built: the covariance encoder of UncertainGen is not used on this branch, so forward returns a tuple
        of one tensor, which is what the losses that do not read the covariance expect.
        Arguments:
            vocab_size: Number of token ids, i.e. the k-mers plus the UNK token (KmerTokenizer.get_vocab_size)
            max_positions: Number of tokens of a window, window_len - k + 1
            out_dim: Size of the embedding of a window
            seed: Seed of the parameter initialization
            num_layers: Number of transformer blocks (0: no block, see AttentionEncoder.norm)
            d_model: Size of the token embeddings
            num_heads: Number of attention heads. d_model must be a multiple of it, and the head size must be even
            ffn_mult: The feedforward block of a transformer widens d_model by this factor
            dropout: Dropout of the attention, the feedforward block and the residual connections
            activation: Activation of the feedforward block (see ACTIVATIONS)
            rope_f_max: Angular frequency of the highest rotary band (see RotaryPositionalEmbedding)
            rope_base: Decay of the rotary bands, or 0 to spread them over the window (see rope_base_for_window)
            unk_token_id: Id of the UNK token, which is left out of the attention and the pooling (None: vocab_size - 1,
                which is where KmerTokenizer puts it)
        """
        super(AttentionModel, self).__init__()

        # Set the parameters
        self.__vocab_size = vocab_size
        self.__max_positions = max_positions
        self.__out_dim = out_dim
        self.__seed = seed
        self.__num_layers = num_layers
        self.__d_model = d_model
        self.__num_heads = num_heads
        self.__ffn_mult = ffn_mult
        self.__dropout = dropout
        self.__activation = activation
        self.__rope_f_max = rope_f_max
        self.__unk_token_id = vocab_size - 1 if unk_token_id is None else unk_token_id

        assert num_layers >= 0, "The number of transformer blocks cannot be negative!"
        assert activation in ACTIVATIONS, f"Unknown activation: {activation} (choose from {list(ACTIVATIONS)})"
        assert 0 <= self.__unk_token_id < vocab_size, f"The UNK token id is outside the vocabulary of {vocab_size}!"

        # Resolve the rotary base, so that the value the model was built with is the one it is saved with
        self.__rope_base = rope_base if rope_base > 0 else rope_base_for_window(
            token_num=max_positions, f_max=rope_f_max, head_dim=d_model // num_heads
        )

        # Set the seed
        set_seed(self.__seed)

        # Define the layers. The encoder is named 'mean_encoder' as in Model, so that the training loop finds it.
        self.mean_encoder = AttentionEncoder(
            vocab_size=vocab_size, out_dim=out_dim, max_positions=max_positions, num_layers=num_layers,
            d_model=d_model, num_heads=num_heads, ffn_mult=ffn_mult, dropout=dropout, activation=activation,
            rope_f_max=rope_f_max, rope_base=self.__rope_base, unk_token_id=self.__unk_token_id,
        )

    def forward(self, input: torch.Tensor):
        """
        Forward pass
        Arguments:
            input: The token ids of a batch of windows, a tensor of shape B x L
        Returns:
            A tuple of one tensor, the embeddings of the windows
        """
        return (self.mean_encoder(input),)

    def get_vocab_size(self):
        return self.__vocab_size

    def get_max_positions(self):
        return self.__max_positions

    def get_out_dim(self):
        return self.__out_dim

    def get_seed(self):
        return self.__seed

    def get_num_layers(self):
        return self.__num_layers

    def get_d_model(self):
        return self.__d_model

    def get_num_heads(self):
        return self.__num_heads

    def get_ffn_mult(self):
        return self.__ffn_mult

    def get_dropout(self):
        return self.__dropout

    def get_activation(self):
        return self.__activation

    def get_rope_f_max(self):
        return self.__rope_f_max

    def get_rope_base(self):
        return self.__rope_base

    def get_unk_token_id(self):
        return self.__unk_token_id

    def save(self, path:str, training_settings:dict=None):
        """
        Save the model as [kwargs, state_dict, training_settings], as Model.save does. The settings record
        'architecture', which load_model reads to know which of the two to rebuild.
        """
        torch.save([
            {'vocab_size': self.get_vocab_size(), 'max_positions': self.get_max_positions(),
             'out_dim': self.get_out_dim(), 'seed': self.get_seed(), 'num_layers': self.get_num_layers(),
             'd_model': self.get_d_model(), 'num_heads': self.get_num_heads(), 'ffn_mult': self.get_ffn_mult(),
             'dropout': self.get_dropout(), 'activation': self.get_activation(),
             'rope_f_max': self.get_rope_f_max(), 'rope_base': self.get_rope_base(),
             'unk_token_id': self.get_unk_token_id()},
            self.state_dict(),
            {**(training_settings or {}), 'architecture': 'attention'},
        ], path)


class SpectralEncoder(torch.nn.Module):
    def __init__(
            self, vocab_size:int, out_dim:int, max_positions:int, d_model:int, num_layers:int, hidden_dim:int,
            activation:str, rope_f_max:float, rope_base:float, unk_token_id:int,
    ):
        """
        The encoder of SpectralModel, which the arguments are documented on
        """
        super(SpectralEncoder, self).__init__()

        assert d_model % 2 == 0, f"The rotations pair the coordinates, so d_model ({d_model}) must be even!"
        assert activation in ACTIVATIONS, f"Unknown activation: {activation} (choose from {list(ACTIVATIONS)})"

        self.__unk_token_id = unk_token_id
        self.__band_num = d_model // 2

        self.embedding = torch.nn.Embedding(vocab_size, d_model)
        # The rotations are applied to the whole token embedding, there being no heads to split it between, so the
        # bands are the d_model / 2 coordinate pairs
        self.rope = RotaryPositionalEmbedding(
            dim=d_model, max_positions=max_positions, f_max=rope_f_max, base=rope_base
        )
        # The head reads the band magnitudes. With no hidden layer it is affine, and an affine head commutes with the
        # average over the windows of a fragment, so embedding the windows and averaging gives exactly the fragment
        # embedding of the notes; a hidden layer breaks that, and the windows then have to be passed together.
        layers, in_dim = [], self.__band_num
        for _ in range(num_layers):
            layers += [
                torch.nn.Linear(in_dim, hidden_dim, dtype=torch.float),
                torch.nn.BatchNorm1d(hidden_dim, dtype=torch.float),
                ACTIVATIONS[activation](),
                torch.nn.Dropout(0.2),
            ]
            in_dim = hidden_dim
        layers.append(torch.nn.Linear(in_dim, out_dim, dtype=torch.float))
        self.out = torch.nn.Sequential(*layers)

    def band_magnitudes(self, tokens: torch.Tensor):
        """
        The magnitudes of the rotary bands of a batch of windows, i.e. |z_r| of the notes.

        Averaging the rotated token embeddings is the discrete Fourier transform of the embedding sequence at the band
        frequencies, so band r reports how much of projection r oscillates with the period of that band; with
        f_max = 2*pi/3 the first band is the three base periodicity of a coding region. The magnitude is taken because
        a shift of the window start turns the phase of every band but leaves the magnitudes alone, and a contig begins
        wherever the assembler cut it.
        Arguments:
            tokens: The token ids of a batch of windows, a tensor of shape B x L
        Returns:
            The band magnitudes, a tensor of shape B x (d_model / 2)
        """
        # The UNK tokens are left out of the average, while every other token keeps its own position: dropping one
        # from the sequence instead would shift all of the offsets after it and move the bands. A window of nothing
        # but UNK keeps its first token, so that the average is not divided by zero.
        keep = tokens != self.__unk_token_id
        fully_unknown = ~keep.any(dim=1)
        if bool(fully_unknown.any()):
            keep = keep.clone()
            keep[fully_unknown, 0] = True

        # Embed the tokens and rotate each of them by its position
        x = self.embedding(tokens)
        x = self.rope(x.unsqueeze(1)).squeeze(1)

        # Average over the tokens, then read the magnitude of each band out of the two halves it is held in
        mask = keep.unsqueeze(-1).to(x.dtype)
        z = (x * mask).sum(dim=1) / mask.sum(dim=1)
        half = self.__band_num

        return torch.sqrt(z[:, :half] ** 2 + z[:, half:] ** 2 + 1e-12)

    def forward(self, tokens: torch.Tensor):
        """
        Arguments:
            tokens: The token ids of a batch of windows (B x L), or of the windows of a batch of fragments
                (B x J x L), whose band magnitudes are averaged over the J windows before the head
        Returns:
            One embedding per window or per fragment, a tensor of shape B x out_dim
        """
        if tokens.dim() == 3:
            batch_num, window_num, token_num = tokens.shape
            magnitudes = self.band_magnitudes(tokens.reshape(batch_num * window_num, token_num))
            magnitudes = magnitudes.reshape(batch_num, window_num, -1)

            # A slot that a fragment does not fill is a window of nothing but UNK (HalfDataset pads the halves of a
            # batch to one width), which carries nothing and is left out of the average. A fragment whose windows are
            # all of that kind keeps its first one, so that the average is not divided by zero.
            used = (tokens != self.__unk_token_id).any(dim=-1)
            empty = ~used.any(dim=1)
            if bool(empty.any()):
                used = used.clone()
                used[empty, 0] = True
            weight = used.unsqueeze(-1).to(magnitudes.dtype)
            magnitudes = (magnitudes * weight).sum(dim=1) / weight.sum(dim=1)
        else:
            magnitudes = self.band_magnitudes(tokens)

        return self.out(magnitudes)


class SpectralModel(torch.nn.Module):
    def __init__(
            self, vocab_size:int, max_positions:int, out_dim:int=256, seed:int=0, num_layers:int=0, d_model:int=128,
            hidden_dim:int=512, activation:str="gelu", rope_f_max:float=ROPE_F_MAX_CODON, rope_base:float=0.,
            unk_token_id:int=None,
        ):
        """
        Rotary positional embeddings over the k-mers of a window without the attention mechanism: the token embeddings
        are rotated by their positions and averaged, which is their discrete Fourier transform at the band
        frequencies, and the band magnitudes are read by a head (see the notes of the papers repository).

        The average of the rotated embeddings costs O(L) in the tokens of a window against the O(L^2) of
        self-attention, and at a frequency of zero it is the mean of the token embeddings, i.e. the linear map of the
        k-mer profile the multilayer perceptron reads. The model is therefore the k-mer profile model extended by the
        order of the k-mers, and it is measured against it.

        Only the mean encoder is built, as for AttentionModel, so 'forward' returns a tuple of one tensor and the
        training needs --strategy mean_only.
        Arguments:
            vocab_size: Number of token ids, i.e. 4^k + 1 with the UNK token
            max_positions: Number of tokens of a window, i.e. window_len - k + 1
            out_dim: Size of the embedding
            seed: Seed of the initialization
            num_layers: Hidden layers of the head over the band magnitudes (0: an affine head, which commutes with the
                average over the windows of a fragment)
            d_model: Size of the token embeddings, holding d_model / 2 rotary bands
            hidden_dim: Size of the hidden layers of the head, used only if num_layers > 0
            activation: Activation of the hidden layers of the head
            rope_f_max: Angular frequency of the highest band in radians per token (ROPE_F_MAX_CODON: the codon period)
            rope_base: Decay of the bands (0: the base that spreads them over the window)
            unk_token_id: The token of the k-mers holding a non-standard nucleotide (None: the last one)
        """
        super(SpectralModel, self).__init__()

        self.__vocab_size = vocab_size
        self.__max_positions = max_positions
        self.__out_dim = out_dim
        self.__seed = seed
        self.__num_layers = num_layers
        self.__d_model = d_model
        self.__hidden_dim = hidden_dim
        self.__activation = activation
        self.__rope_f_max = rope_f_max
        self.__unk_token_id = vocab_size - 1 if unk_token_id is None else unk_token_id
        # The base that spreads the bands over the window, the rotations covering the whole token embedding here
        self.__rope_base = rope_base if rope_base > 0 else rope_base_for_window(
            token_num=max_positions, f_max=rope_f_max, head_dim=d_model
        )

        set_seed(self.__seed)

        # The encoder is named 'mean_encoder' as in Model, so that the training loop finds it
        self.mean_encoder = SpectralEncoder(
            vocab_size=vocab_size, out_dim=out_dim, max_positions=max_positions, d_model=d_model,
            num_layers=num_layers, hidden_dim=hidden_dim, activation=activation, rope_f_max=rope_f_max,
            rope_base=self.__rope_base, unk_token_id=self.__unk_token_id,
        )

    def forward(self, input: torch.Tensor):
        """
        Forward pass
        Arguments:
            input: The token ids of a batch of windows (B x L) or of fragments (B x J x L)
        Returns:
            A tuple of one tensor, the embeddings
        """
        return (self.mean_encoder(input),)

    def get_vocab_size(self):
        return self.__vocab_size

    def get_max_positions(self):
        return self.__max_positions

    def get_out_dim(self):
        return self.__out_dim

    def get_seed(self):
        return self.__seed

    def get_num_layers(self):
        return self.__num_layers

    def get_d_model(self):
        return self.__d_model

    def get_hidden_dim(self):
        return self.__hidden_dim

    def get_activation(self):
        return self.__activation

    def get_rope_f_max(self):
        return self.__rope_f_max

    def get_rope_base(self):
        return self.__rope_base

    def get_unk_token_id(self):
        return self.__unk_token_id

    def save(self, path:str, training_settings:dict=None):
        """
        Save the model as [kwargs, state_dict, training_settings], as Model.save does
        """
        torch.save([
            {'vocab_size': self.get_vocab_size(), 'max_positions': self.get_max_positions(),
             'out_dim': self.get_out_dim(), 'seed': self.get_seed(), 'num_layers': self.get_num_layers(),
             'd_model': self.get_d_model(), 'hidden_dim': self.get_hidden_dim(),
             'activation': self.get_activation(), 'rope_f_max': self.get_rope_f_max(),
             'rope_base': self.get_rope_base(), 'unk_token_id': self.get_unk_token_id()},
            self.state_dict(),
            {**(training_settings or {}), 'architecture': 'spectral'},
        ], path)


def period_band_edges(token_num:int, band_num:int):
    """
    Assign the frequency bins of a real Fourier transform of 'token_num' tokens to 'band_num' bands, the first holding
    the zero frequency alone and the rest covering the periods from two tokens up to the whole window, spaced
    geometrically in the period.

    A bin is a frequency of m / token_num cycles per token, i.e. a period of token_num / m tokens, so what a bin means
    depends on the length of the window: pooling by the period rather than by the bin index is what lets the bands of
    one model be read the same way whatever window it is given. The spacing is geometric in the period because the
    periods of interest are short and close together, the three bases of a codon above all, while the long periods
    carry little: a linear spacing would put most of its bands between a hundred bases and the window.

    The zero frequency is kept apart because it is the k-mer profile: the Fourier coefficient at a frequency of zero is
    the mean of the token embeddings, so with the k-mer tokens of this repository band 0 is the squared linear map of
    the k-mer frequency vector that the multilayer perceptron reads.
    Arguments:
        token_num: Number of tokens of a window, whose transform has token_num // 2 + 1 bins
        band_num: Number of bands, the first being the zero frequency
    Returns:
        The band of each bin, an array of shape (token_num // 2 + 1,) running from the long periods to the short, and
        the number of bins of each band, none of them zero
    """
    assert band_num >= 2, f"The first band is the zero frequency, so band_num ({band_num}) must be at least two!"
    bin_num = token_num // 2 + 1
    assert band_num <= bin_num, (
        f"A window of {token_num} tokens has {bin_num} frequency bins, which cannot fill {band_num} bands: lengthen "
        f"the window or lower the number of bands."
    )

    # The periods of the bins above zero, from the whole window down to two tokens
    bins = np.arange(1, bin_num)
    periods = token_num / bins
    # Where each bin falls between the longest period and the shortest, on a logarithmic scale and counted from the
    # long end, so that a band is an interval of this position and band 1 holds the longest periods
    log_min, log_max = np.log(periods.min()), np.log(periods.max())
    position = (log_max - np.log(periods)) / max(log_max - log_min, 1e-12)

    # The bins the bands start at. A band is a run of neighbouring bins, so the bands are an ordered partition and the
    # cuts are where the geometric edges fall. The bins are evenly spaced in the frequency, so they thin out as the
    # period grows and a band of the long periods can fall between two of them: each cut is therefore held far enough
    # from both ends to leave every band, before it and after it, a bin of its own. The bands of the long periods are
    # then one bin each and only the short periods are really spaced geometrically, which is where the spacing is
    # wanted; no band is empty, and every band keeps its place in the order.
    cuts = np.searchsorted(position, np.arange(band_num - 1) / (band_num - 1), side='left')
    for band in range(band_num - 1):
        lowest = band if band == 0 else max(band, cuts[band - 1] + 1)
        cuts[band] = min(max(cuts[band], lowest), len(bins) - (band_num - 1 - band))

    band_of_bin = np.concatenate([[0], 1 + np.searchsorted(cuts, np.arange(len(bins)), side='right') - 1])

    return band_of_bin, np.bincount(band_of_bin, minlength=band_num)


class FourierEncoder(torch.nn.Module):
    def __init__(
            self, vocab_size:int, out_dim:int, max_positions:int, d_model:int, num_layers:int, hidden_dim:int,
            activation:str, band_num:int, unk_token_id:int,
    ):
        """
        The encoder of FourierModel, whose arguments are documented on
        """
        super(FourierEncoder, self).__init__()

        assert activation in ACTIVATIONS, f"Unknown activation: {activation} (choose from {list(ACTIVATIONS)})"

        self.__unk_token_id = unk_token_id
        self.__band_num = band_num
        self.__d_model = d_model

        self.embedding = torch.nn.Embedding(vocab_size, d_model)

        # The matrix that pools the power of the bins into the bands, each row averaging the bins of one band. It is
        # held as a matrix rather than a scatter so that the pooling is one matrix product, and as a buffer so that it
        # is saved and moved with the model.
        band_of_bin, counts = period_band_edges(token_num=max_positions, band_num=band_num)
        pooling = torch.zeros(band_num, len(band_of_bin), dtype=torch.float)
        pooling[torch.from_numpy(band_of_bin), torch.arange(len(band_of_bin))] = 1.
        pooling = pooling / torch.from_numpy(counts).to(torch.float).clamp(min=1).unsqueeze(1)
        self.register_buffer('pooling', pooling)

        # The head reads the pooled power of every band and channel. With no hidden layer it is affine, and an affine
        # head commutes with the average over the windows of a fragment, so embedding the windows and averaging gives
        # exactly the fragment embedding; a hidden layer breaks that, and the windows then have to be passed together.
        layers, in_dim = [], band_num * d_model
        for _ in range(num_layers):
            layers += [
                torch.nn.Linear(in_dim, hidden_dim, dtype=torch.float),
                torch.nn.BatchNorm1d(hidden_dim, dtype=torch.float),
                ACTIVATIONS[activation](),
                torch.nn.Dropout(0.2),
            ]
            in_dim = hidden_dim
        layers.append(torch.nn.Linear(in_dim, out_dim, dtype=torch.float))
        self.out = torch.nn.Sequential(*layers)

    def band_power(self, tokens: torch.Tensor):
        """
        The pooled Fourier power spectrum of a batch of windows, i.e. H of the notes, flattened over the bands and the
        channels.

        The tokens are embedded into a multivariate signal, one channel per coordinate of the embedding, transformed
        along the window independently per channel, and the squared magnitude of each bin is averaged into its band.
        The power spectrum is the Fourier transform of the autocorrelation of the signal, so band b reports how
        strongly channel j repeats itself at the periods of that band, and it does not change when the window is
        shifted: a contig begins wherever the assembler cut it.
        Arguments:
            tokens: The token ids of a batch of windows, a tensor of shape B x L
        Returns:
            The pooled power, a tensor of shape B x (band_num * d_model)
        """
        # A k-mer holding a non-standard nucleotide carries nothing, so it is given the zero vector, which adds nothing
        # to the transform while every other token keeps its own position: dropping one from the sequence instead would
        # shift all of the offsets after it and move the bands. The power is divided by the number of tokens that are
        # really there rather than by the length of the window, so that a padded window reports the same power as the
        # sequence it holds; a window of nothing but padding reports zero.
        known = (tokens != self.__unk_token_id)
        x = self.embedding(tokens) * known.unsqueeze(-1).to(torch.float)

        # The discrete Fourier transform along the window, per channel, and its power
        spectrum = torch.fft.rfft(x, dim=1)
        power = spectrum.real ** 2 + spectrum.imag ** 2
        power = power / known.sum(dim=1).clamp(min=1).to(power.dtype).unsqueeze(-1).unsqueeze(-1)

        # Average the power of the bins of each band, and flatten the bands and the channels for the head
        pooled = torch.matmul(self.pooling, power)

        return pooled.reshape(pooled.shape[0], self.__band_num * self.__d_model)

    def forward(self, tokens: torch.Tensor):
        """
        Arguments:
            tokens: The token ids of a batch of windows (B x L), or of the windows of a batch of fragments
                (B x J x L), whose pooled power is averaged over the J windows before the head
        Returns:
            One embedding per window or per fragment, a tensor of shape B x out_dim
        """
        if tokens.dim() == 3:
            batch_num, window_num, token_num = tokens.shape
            power = self.band_power(tokens.reshape(batch_num * window_num, token_num))
            power = power.reshape(batch_num, window_num, -1)

            # A slot that a fragment does not fill is a window of nothing but UNK (HalfDataset pads the halves of a
            # batch to one width), which carries nothing and is left out of the average. A fragment whose windows are
            # all of that kind keeps its first one, so that the average is not divided by zero. Averaging the power of
            # the windows of a fragment is Welch's estimate of the power spectrum of the fragment.
            used = (tokens != self.__unk_token_id).any(dim=-1)
            empty = ~used.any(dim=1)
            if bool(empty.any()):
                used = used.clone()
                used[empty, 0] = True
            weight = used.unsqueeze(-1).to(power.dtype)
            power = (power * weight).sum(dim=1) / weight.sum(dim=1)
        else:
            power = self.band_power(tokens)

        return self.out(power)


class FourierModel(torch.nn.Module):
    def __init__(
            self, vocab_size:int, max_positions:int, out_dim:int=256, seed:int=0, num_layers:int=0, d_model:int=128,
            hidden_dim:int=512, activation:str="gelu", band_num:int=32, unk_token_id:int=None,
        ):
        """
        The k-mers of a window as a learnable multivariate discrete signal, read through its Fourier power spectrum:
        the token embeddings are transformed along the window, one channel per coordinate, and the squared magnitudes
        are pooled into bands of the period and read by a head (see the notes of the papers repository).

        This is SpectralModel with the whole transform in place of a few rotary bands: SpectralModel averages the
        rotated token embeddings, which is the Fourier coefficient at one frequency per band, while this model takes
        every frequency and pools the power into bands. With a frequency of zero, band 0, the coefficient is the mean
        of the token embeddings, i.e. the linear map of the k-mer profile the multilayer perceptron reads, so this
        model too extends the k-mer profile model by the order of the k-mers.

        The power discards the phase, which buys more than the shift invariance it is taken for: the power spectrum is
        the transform of the autocorrelation, so the model reads the embedded sequence only through the k-mer pairs at
        each separation, and two windows with the same pair statistics, a window and its reverse among them, are given
        the same embedding. Whether that costs anything is what the runs are to tell; with k-mer tokens of k bases the
        pairs are of k-mers, so the k-mer profile is still there in band 0, which is not so with single nucleotides
        (--k 1), where no band recovers a profile longer than one base.

        Only the mean encoder is built, as for SpectralModel, so 'forward' returns a tuple of one tensor and the
        training needs --strategy mean_only.
        Arguments:
            vocab_size: Number of token ids, i.e. 4^k + 1 with the UNK token
            max_positions: Number of tokens of a window, i.e. window_len - k + 1
            out_dim: Size of the embedding
            seed: Seed of the initialization
            num_layers: Hidden layers of the head over the pooled power (0: an affine head, which commutes with the
                average over the windows of a fragment)
            d_model: Size of the token embeddings, i.e. the channels of the signal
            hidden_dim: Size of the hidden layers of the head, used only if num_layers > 0
            activation: Activation of the hidden layers of the head
            band_num: Number of frequency bands the power is pooled into, the first being the zero frequency. The
                bands must be narrow enough to resolve the codon period: over a window of 512 bases a periodic
                sequence stands out from the same tokens shuffled by 1.9x with 8 bands, 4.5x with 16, 7.4x with 32 and
                17.7x with 64, the band around three bases covering 2.00-4.39, 2.91-4.17, 2.88-3.42 and 2.86-3.10
                tokens; 32 is the default as the first that holds the band near three
            unk_token_id: The token of the k-mers holding a non-standard nucleotide (None: the last one)
        """
        super(FourierModel, self).__init__()

        self.__vocab_size = vocab_size
        self.__max_positions = max_positions
        self.__out_dim = out_dim
        self.__seed = seed
        self.__num_layers = num_layers
        self.__d_model = d_model
        self.__hidden_dim = hidden_dim
        self.__activation = activation
        self.__band_num = band_num
        self.__unk_token_id = vocab_size - 1 if unk_token_id is None else unk_token_id

        set_seed(self.__seed)

        # The encoder is named 'mean_encoder' as in Model, so that the training loop finds it
        self.mean_encoder = FourierEncoder(
            vocab_size=vocab_size, out_dim=out_dim, max_positions=max_positions, d_model=d_model,
            num_layers=num_layers, hidden_dim=hidden_dim, activation=activation, band_num=band_num,
            unk_token_id=self.__unk_token_id,
        )

    def forward(self, input: torch.Tensor):
        """
        Forward pass
        Arguments:
            input: The token ids of a batch of windows (B x L) or of fragments (B x J x L)
        Returns:
            A tuple of one tensor, the embeddings
        """
        return (self.mean_encoder(input),)

    def get_vocab_size(self):
        return self.__vocab_size

    def get_max_positions(self):
        return self.__max_positions

    def get_out_dim(self):
        return self.__out_dim

    def get_seed(self):
        return self.__seed

    def get_num_layers(self):
        return self.__num_layers

    def get_d_model(self):
        return self.__d_model

    def get_hidden_dim(self):
        return self.__hidden_dim

    def get_activation(self):
        return self.__activation

    def get_band_num(self):
        return self.__band_num

    def get_unk_token_id(self):
        return self.__unk_token_id

    def save(self, path:str, training_settings:dict=None):
        """
        Save the model as [kwargs, state_dict, training_settings], as Model.save does
        """
        torch.save([
            {'vocab_size': self.get_vocab_size(), 'max_positions': self.get_max_positions(),
             'out_dim': self.get_out_dim(), 'seed': self.get_seed(), 'num_layers': self.get_num_layers(),
             'd_model': self.get_d_model(), 'hidden_dim': self.get_hidden_dim(),
             'activation': self.get_activation(), 'band_num': self.get_band_num(),
             'unk_token_id': self.get_unk_token_id()},
            self.state_dict(),
            {**(training_settings or {}), 'architecture': 'fourier'},
        ], path)


# The architectures a saved model can hold. The models saved before this fall back to 'mlp', the only one there was.
ARCHITECTURES = {'mlp': Model, 'attention': AttentionModel, 'spectral': SpectralModel, 'fourier': FourierModel}

# The architectures that read a window as a sequence of tokens, so that the contigs are cut into windows for training
# and for binning instead of being counted into one k-mer profile each
WINDOW_ARCHITECTURES = ('attention', 'spectral', 'fourier')

# The architectures whose positive pair can be the two halves of a contig, each read through windows of it, rather than
# two single windows: those that pool over the windows of a fragment
HALF_ARCHITECTURES = ('spectral', 'fourier')


def embed_sequence_windows(model, tokenizer: KmerTokenizer, seq: str, window_len: int, device=None):
    """
    Embed a sequence with an encoder that reads windows of one length (AttentionModel or SpectralModel), while the
    binning needs one embedding per contig: the sequence is cut into windows of 'window_len' bases, as in training,
    and the embeddings of the windows are averaged.

    For AttentionModel the encoder is thus trained on single windows and applied to an average over them, which is
    worth keeping in mind when reporting the results (see notes/attention_model.tex). For SpectralModel with an affine
    head (num_layers=0) there is no such asymmetry: the head commutes with the average, so averaging the window
    embeddings is exactly the fragment embedding, the average of the band magnitudes read by the head.

    The bases that do not fill a window are split between the two ends of the sequence, as WindowDataset does. A
    sequence shorter than one window is read as a single window padded with UNK tokens, which the encoder leaves out of
    the attention and of the pooling, so the padding does not move the embedding.
    Arguments:
        model: An AttentionModel
        tokenizer: The KmerTokenizer the model was trained with
        seq: An upper-case DNA sequence
        window_len: Length of a window in bases, the one the model was trained with
    Returns:
        The embedding of the sequence, a tensor of shape 1 x out_dim
    """
    token_num = window_len - tokenizer.get_k() + 1
    window_num = len(seq) // window_len

    if window_num == 0:
        # Shorter than one window: pad the tokens of the whole sequence with UNK
        tokens = tokenizer.encode_tokens(seq)[:token_num]
        window = np.full(token_num, tokenizer.get_unk_token_id(), dtype=np.int64)
        window[:len(tokens)] = tokens
        windows = window[None, :]
    else:
        start = (len(seq) - window_num * window_len) // 2
        windows = np.stack([
            tokenizer.encode_tokens(seq[start + i * window_len:start + (i + 1) * window_len])
            for i in range(window_num)
        ])

    windows = torch.from_numpy(windows).to(torch.long)
    if device is not None:
        windows = windows.to(device)

    # Average the embeddings of the windows, keeping the batch dimension of one sequence
    return model.forward(windows)[0].mean(dim=0, keepdim=True)


def load_model(path:str):
    """
    Load a model saved by Model.save
    Returns:
        The model, and the settings it was trained with: k, kmer_counting_method, kmer_pseudocount, loss_name,
        strategy, sampling, and distance, the distance to bin with ('mahalanobis' if the covariance encoder was trained,
        'l2' otherwise). The models saved before the settings were recorded give an empty dictionary.
        'architecture' says which model was saved, 'mlp' (Model) or 'attention' (AttentionModel); the models saved
        before AttentionModel was added do not record it, and are the multilayer perceptron.
    """
    saved = torch.load(path, map_location=torch.device("cpu"))
    kwargs, state_dict = saved[0], saved[1]
    training_settings = saved[2] if len(saved) > 2 else {}

    architecture = training_settings.get('architecture', 'mlp')
    assert architecture in ARCHITECTURES, \
        f"Unknown architecture in {path}: {architecture} (known: {list(ARCHITECTURES)})"

    model = ARCHITECTURES[architecture](**kwargs)
    model.load_state_dict(state_dict)

    return model, training_settings


def loss_func(
        left_embs: torch.Tensor, right_embs: torch.Tensor, labels: torch.Tensor,
        loss_name:str = "mahalanobis", threshold: float = 1.0, include_cov: bool = False,
):
    """
    Definition of the loss functions
    """

    if loss_name == "l2":

        left_mean, right_mean = left_embs[0], right_embs[0]

        squared_dist = torch.norm(left_mean - right_mean, dim=1) ** 2
        output = labels * squared_dist - (1 - labels) * torch.log(1 - torch.exp(-squared_dist) + 1e-6)
        return output.mean()

    elif loss_name == "bern_hinge_squared":

        left_mean, right_mean = left_embs[0], right_embs[0]

        # This loss is the function used in SemiBin2 implementation
        dist = torch.norm(left_mean - right_mean, p=2, dim=1)
        squared_dist = torch.square(dist)
        squared_margin = torch.square(torch.nn.functional.relu(1 - dist))
        output = labels * squared_dist + (1 - labels) * squared_margin

        return output.mean()

    elif loss_name == "mahalanobis":

        # Only the mean embeddings are read unless the covariance is included, so that the models that have no
        # covariance encoder (AttentionModel, whose forward returns a tuple of one tensor) can be trained with this
        # loss as well
        left_mean, right_mean = left_embs[0], right_embs[0]

        # Compute the term (m_i - m_j)^2
        squared_diff = (left_mean - right_mean) ** 2

        if not include_cov:

            # Compute the log expectation
            log_expectation = -squared_diff.sum(dim=1) / 4.

        else:

            left_cov, right_cov = left_embs[1], right_embs[1]

            # Compute the term (m_i - m_j)^2 / (s_i + s_j)
            squared_diff = squared_diff / (left_cov + right_cov)

            # Compute the log expectation
            log_expectation = -squared_diff.sum(dim=1) / 1.

        output = -labels * log_expectation - (1 - labels) * torch.log(
            1 - torch.exp(torch.nn.functional.threshold(log_expectation, -threshold, 0)) + 1e-6)
        return output.mean()

    else:
        raise ValueError(f"Unknown loss function name: {loss_name}")


def set_encoder_modes(model, mean_training: bool, cov_training: bool):
    """
    Put the encoders in the training or the evaluation mode. AttentionModel only has a mean encoder, so the mode of the
    covariance encoder is set only if there is one.
    """
    model.mean_encoder.train(mean_training)
    if hasattr(model, 'cov_encoder'):
        model.cov_encoder.train(cov_training)


def in_batch_pairs(left_embs, right_embs, neg_per_pos: int, generator: torch.Generator = None):
    """
    Build the pairs of a batch out of the embeddings already computed, instead of encoding a fragment again for every
    negative pair it takes part in.

    The loss reads embeddings only, so the B fragments on each side of a batch of B positive pairs give B positive
    pairs and up to B*(B-1) negative ones at the cost of 2B encodings. Encoding dominates here, a fragment being the
    windows it is cut into, so this is what makes a large 'neg_sample_per_pos' affordable: it no longer multiplies
    the work of an epoch, it only adds rows to the loss. The dataset must then give positive pairs only.

    The embeddings are gathered rather than recomputed, so a fragment used by several pairs is one node of the graph
    and the gradients of its uses are summed, which is the point.
    Arguments:
        left_embs: The embeddings of the left fragments, a tuple as the models return (B x out_dim each)
        right_embs: The embeddings of the right fragments, the same
        neg_per_pos: Negative pairs per positive pair. A negative pair takes its two fragments from two different
            pairs of the batch, so at most B-1 of them are available and the count is capped there.
        generator: Generator of the negative pairs
    Returns:
        The left and the right embeddings of the pairs, and their labels (1: positive, 0: negative)
    """
    batch_num = left_embs[0].shape[0]
    assert batch_num > 1, "In-batch negative pairs need a batch of at least two positive pairs!"

    # The positive pairs: the two fragments of one pair
    left_indices = torch.arange(batch_num, device=left_embs[0].device)
    right_indices = left_indices

    negative_num = min(neg_per_pos, batch_num - 1)
    if negative_num > 0:
        # For each left fragment, 'negative_num' right fragments of the other pairs: an offset of 1 or more wrapped
        # around, as PairDataset draws its 'semibin2' negatives, so that a pair is never matched with itself
        left_negative = left_indices.repeat_interleave(negative_num)
        offsets = torch.randint(
            batch_num - 1, (batch_num * negative_num,), generator=generator, device=left_embs[0].device
        )
        right_negative = (left_negative + 1 + offsets) % batch_num

        left_indices = torch.cat((left_indices, left_negative))
        right_indices = torch.cat((right_indices, right_negative))

    labels = torch.cat((
        torch.ones(batch_num, device=left_embs[0].device),
        torch.zeros(batch_num * negative_num, device=left_embs[0].device),
    ))

    return (
        tuple(emb[left_indices] for emb in left_embs),
        tuple(emb[right_indices] for emb in right_embs),
        labels,
    )


def train_batch(model, criterion, optimizer, left_kmers: torch.Tensor, right_kmers: torch.Tensor, labels: torch.Tensor,
                in_batch_neg: int = 0, generator: torch.Generator = None):
    # Zero your gradients since PyTorch accumulates gradients on subsequent backward passes.
    optimizer.zero_grad()

    # Get the embeddings
    left_embs = model.forward(left_kmers)
    right_embs = model.forward(right_kmers)

    # The negative pairs are built out of these embeddings rather than encoded again, the dataset having given
    # positive pairs only (see in_batch_pairs)
    if in_batch_neg > 0:
        left_embs, right_embs, labels = in_batch_pairs(
            left_embs, right_embs, neg_per_pos=in_batch_neg, generator=generator
        )

    # Compute the loss and backpropagate
    batch_loss = criterion(left_embs, right_embs, labels)
    batch_loss.backward()

    # Update the model parameters
    optimizer.step()

    return batch_loss

def train_single_epoch(device, model, criterion, optimizer, data_loader, in_batch_neg: int = 0,
                       generator: torch.Generator = None):

    epoch_loss = 0.
    for data in data_loader:

        left_kmers, right_kmers, labels = data
        # A dataset of fragments (HalfDataset) gives the windows of each one, B x J x L, which the encoder averages
        # over itself: only the features or the windows of a dataset of single fragments are flattened to B x L
        left_kmers = (left_kmers if left_kmers.dim() == 3 else left_kmers.reshape(-1, left_kmers.shape[-1])).to(device)
        right_kmers = (
            right_kmers if right_kmers.dim() == 3 else right_kmers.reshape(-1, right_kmers.shape[-1])
        ).to(device)
        labels = labels.reshape(-1).to(device)

        # Run the training for the current batch
        batch_loss = train_batch(
            model=model, criterion=criterion, optimizer=optimizer,
            left_kmers=left_kmers, right_kmers=right_kmers, labels=labels,
            in_batch_neg=in_batch_neg, generator=generator,
        )

        # Get the epoch loss for reporting (as a number, so that the computation graphs of the batches are not kept)
        epoch_loss += batch_loss.item()

    # Get the average epoch loss
    average_epoch_loss = epoch_loss / len(data_loader)

    return average_epoch_loss

def train(
        device, distributed, model, strategy, lr, loss_name, loss_threshold, data_loader, epoch_num: int, save_every:int,
        output_path, summary_writer, lr_decay: float = 1.0, training_settings: dict = None,
        in_batch_neg: int = 0, seed: int = 0,
):
    # Check the strategy name
    assert strategy in ["sequential", "mean_only", "cov_only", "together"], f"Unknown strategy name: {strategy}"
    assert not distributed, "Distributed training is currently not supported."
    # Only the mahalanobis loss uses the covariance encoder, so the other losses can only train the mean encoder.
    # (With 'sequential', the covariance stage would have nothing to learn, and backward() would fail since the mean
    # encoder is frozen then.)
    if loss_name != "mahalanobis" and strategy != "mean_only":
        raise ValueError(
            f"The '{strategy}' strategy trains the variance (covariance) encoder, but the '{loss_name}' loss cannot be "
            f"used to train it, since it only uses the mean embeddings. Use the 'mean_only' strategy, or the "
            f"'mahalanobis' loss."
        )

    # Whether the dataset draws new pairs at each epoch: 'semibin2' sampling does, as SemiBin2 does, and WindowDataset
    # also draws the windows of the positive pairs again
    resample_negatives = data_loader.dataset.resamples_pairs_each_epoch()

    # The generator of the in-batch negative pairs, if they are used (see in_batch_pairs)
    negative_generator = torch.Generator(device=device).manual_seed(seed) if in_batch_neg > 0 else None

    def make_scheduler(optimizer):
        # Multiply the learning rate by lr_decay after each epoch (SemiBin2: 0.9, 1.0: no decay).
        # The decay restarts when the sequential strategy switches to the covariance parameters.
        if lr_decay != 1.0:
            return torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=lr_decay)
        return None

    def get_training_settings():
        # The settings saved with the model. The covariance encoder is used for binning only once it is trained, so the
        # checkpoints of the first half of the sequential strategy are binned with the L2 distance.
        return {**(training_settings or {}), 'distance': 'mahalanobis' if include_cov else 'l2'}

    ### Define the optimizer
    # At the beginning, we will not train the standard deviation parameters if the strategy is "sequential" or "mean_only"
    include_cov = False if strategy in ["sequential", "mean_only"] else True
    # Get the model parameters to train
    model_params = []
    for name, param in model.named_parameters():
        if 'cov' in name and (strategy in ["sequential", "mean_only"]):
            param.requires_grad = False
        elif 'mean' in name and strategy in ["cov_only"]:
            param.requires_grad = False
        else:
            model_params.append(param)

    ### Define the loss function.
    # Since we won't train the cov weights at the beginning, we will not include them in the loss function
    criterion = partial(loss_func, loss_name=loss_name, threshold=loss_threshold, include_cov=include_cov)
    # Define the optimizer
    optimizer = torch.optim.Adam(model_params, lr=lr)
    scheduler = make_scheduler(optimizer)

    ### Start training
    print(f"+ Training started.")

    # Set the correct training/evaluation modes
    if strategy in ["mean_only", "sequential"]:
        set_encoder_modes(model, mean_training=True, cov_training=False)
    elif strategy == "cov_only":
        set_encoder_modes(model, mean_training=False, cov_training=True)
    elif strategy == "together":
        set_encoder_modes(model, mean_training=True, cov_training=True)
    else:
        raise ValueError(f"Unknown strategy name: {strategy}")

    for current_epoch in range(epoch_num):

        # Set the epoch for the sampler
        if distributed:
            data_loader.sampler.sampler.set_epoch(current_epoch)

        # For the second half of the training, we will also train the std weights if the strategy is "sequential"
        if (current_epoch + 1) > epoch_num * (1. / 2) and include_cov == False and strategy == "sequential":

            # # Set the gradient of the std weights to True
            std_params = []
            for name, param in model.named_parameters():
                param.requires_grad = False
                if 'cov' in name:
                    param.requires_grad = True
                    std_params.append(param)

            # Set the include_std to True
            include_cov = True
            # Define the optimizer
            optimizer = torch.optim.Adam(std_params, lr=lr)
            scheduler = make_scheduler(optimizer)
            # Define the loss function
            criterion = partial(loss_func, threshold=loss_threshold, loss_name=loss_name, include_cov=include_cov)
            if (distributed and device == 0) or (not distributed):
                print(f"   - Only the covariance parameters are included in the optimizer now! (lr = {lr})")

            # Set the correct model modes
            set_encoder_modes(model, mean_training=False, cov_training=True)


        # Draw new negative pairs. The first epoch uses the ones drawn when the dataset was built, as in SemiBin2.
        if resample_negatives and current_epoch > 0:
            data_loader.dataset.resample_negatives()

        # Run the training for the current epoch
        init_time = time.time()
        loss = train_single_epoch(
            device=device, model=model, criterion=criterion, optimizer=optimizer, data_loader=data_loader,
            in_batch_neg=in_batch_neg, generator=negative_generator,
        )
        if scheduler is not None:
            scheduler.step()
        loss_time = time.time() - init_time
        if distributed:
            if device == 0:
                if summary_writer is not None:
                    summary_writer.add_scalar('Loss/train', loss, current_epoch)
                    summary_writer.add_scalar('Time/epoch', loss_time, current_epoch)
                print(f"\t- Epoch: {current_epoch+1}/{epoch_num} - Loss: {loss} ({loss_time:.2f} secs)")
        else:
            if summary_writer is not None:
                summary_writer.add_scalar('Loss/train', loss, current_epoch)
                summary_writer.add_scalar('Time/epoch', loss_time, current_epoch)
            print(f"\t- Epoch: {current_epoch+1}/{epoch_num} - Loss: {loss} ({loss_time:.2f} secs)")

        ## Save the checkpoint if necessary
        if save_every > 0 and (current_epoch + 1) % save_every == 0:

            # Get the folder path of the output file and define the checkpoint path
            checkpoint_path = os.path.join(output_path+f".epoch_{current_epoch+1}.checkpoint")
            if distributed:
                if device == 0:
                    # Get the target folder path and if it does not exist, create it
                    if not os.path.exists(os.path.dirname(output_path)):
                        os.makedirs(os.path.dirname(output_path))

                    model.module.save(checkpoint_path, get_training_settings())
            else:
                # Get the target folder path and if it does not exist, create it
                if not os.path.exists(os.path.dirname(output_path)):
                    os.makedirs(os.path.dirname(output_path))

                model.save(checkpoint_path, get_training_settings())

    if distributed:
        if device == 0:
            model.module.save(output_path, get_training_settings())
            print(f"Model saved to {output_path}")
    else:
        model.save(output_path, get_training_settings())
        print(f"+ Model saved to {output_path}")
    print(f"\t- Completed (Device {device}).")


def build_model(architecture:str, training_dataset, out_dim:int, seed:int, num_layers:int, hidden_dim:int,
                activation:str, d_model:int, num_heads:int, ffn_mult:int, dropout:float, rope_f_max:float,
                rope_base:float, band_num:int = 32):
    """
    Build the model the architecture asks for, over the features or the windows of the dataset
    """
    if architecture == 'attention':
        return AttentionModel(
            vocab_size=training_dataset.get_vocab_size(), max_positions=training_dataset.get_token_num(),
            out_dim=out_dim, seed=seed, num_layers=num_layers, d_model=d_model, num_heads=num_heads,
            ffn_mult=ffn_mult, dropout=dropout, activation=activation, rope_f_max=rope_f_max, rope_base=rope_base,
            unk_token_id=training_dataset.get_vocab_size() - 1,
        )

    if architecture == 'spectral':
        return SpectralModel(
            vocab_size=training_dataset.get_vocab_size(), max_positions=training_dataset.get_token_num(),
            out_dim=out_dim, seed=seed, num_layers=num_layers, d_model=d_model, hidden_dim=hidden_dim,
            activation=activation, rope_f_max=rope_f_max, rope_base=rope_base,
            unk_token_id=training_dataset.get_vocab_size() - 1,
        )

    if architecture == 'fourier':
        return FourierModel(
            vocab_size=training_dataset.get_vocab_size(), max_positions=training_dataset.get_token_num(),
            out_dim=out_dim, seed=seed, num_layers=num_layers, d_model=d_model, hidden_dim=hidden_dim,
            activation=activation, band_num=band_num,
            unk_token_id=training_dataset.get_vocab_size() - 1,
        )

    return Model(
        input_dim=training_dataset.get_input_feature_dim(), out_dim=out_dim, seed=seed, num_layers=num_layers,
        hidden_dim=hidden_dim, activation=activation,
    )


def main_worker(
        device, world_size, distributed:bool, training_dataset: PairDataset, output_path: str, checkpoint: str,
        out_dim: int, strategy: str, lr:float, epoch_num:int, batch_size:int, loss_name: str, loss_threshold:float,
        save_every: int, log_dir:str, seed: int, num_layers: int = 1, hidden_dim: int = 512,
        activation: str = "sigmoid", lr_decay: float = 1.0, drop_last_batch: bool = False, training_settings: dict = None,
        architecture: str = "mlp", d_model: int = 128, num_heads: int = 4, ffn_mult: int = 2, dropout: float = 0.2,
        rope_f_max: float = ROPE_F_MAX_CODON, rope_base: float = 0., in_batch_neg: int = 0, band_num: int = 32,
):
    ### Initialize the device
    if distributed:
        # Set the environment variables for distributed training if not already set
        if "MASTER_ADDR" not in os.environ:
            os.environ["MASTER_ADDR"] = "localhost"
        if "MASTER_PORT" not in os.environ:
            os.environ["MASTER_PORT"] = "12355"
        print(f"+ Device: {device} | MASTER_ADDR: {os.environ['MASTER_ADDR']} | MASTER_PORT: {os.environ['MASTER_PORT']}")
        torch.cuda.set_device(device)
        torch.distributed.init_process_group(backend='nccl', rank=device, world_size=world_size)

    # Define a DataLoader that iterates through batches of data. Each batch is fetched with one call of
    # PairDataset.__getitem__ with the list of its pair indices, instead of one call per pair: the batches are the same
    # as with DataLoader(batch_size=batch_size, shuffle=True), which builds the same samplers internally.
    pair_sampler = DistributedSampler(training_dataset) if distributed else RandomSampler(training_dataset)
    training_loader = DataLoader(
        training_dataset, batch_size=None, pin_memory=True,
        # SemiBin2 drops the last incomplete batch
        sampler=BatchSampler(pair_sampler, batch_size=batch_size, drop_last=drop_last_batch),
    )

    ### Define the model
    model = build_model(
        architecture=architecture, training_dataset=training_dataset, out_dim=out_dim, seed=seed,
        num_layers=num_layers, hidden_dim=hidden_dim, activation=activation, d_model=d_model, num_heads=num_heads,
        ffn_mult=ffn_mult, dropout=dropout, rope_f_max=rope_f_max, rope_base=rope_base, band_num=band_num,
    )
    if checkpoint != "":
        print(f"+ Loading the model from the checkpoint: {checkpoint}")
        # Load the model from the checkpoint
        model, _ = load_model(checkpoint)

    # Move the model to the device
    if distributed:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        model = DistributedDataParallel(model.to(f"cuda:{device}"), device_ids=[device], find_unused_parameters=True)
    else:
        model.to(device)

    ### Define the log writer
    summary_writer = None
    if log_dir != "":
        summary_writer = SummaryWriter(log_dir=log_dir)

    ### Train the model
    train(
        device=device, distributed=distributed, model=model, strategy=strategy, lr=lr, loss_name=loss_name,
        loss_threshold=loss_threshold, data_loader=training_loader, epoch_num=epoch_num, save_every=save_every,
        output_path=output_path, summary_writer=summary_writer, lr_decay=lr_decay,
        training_settings=training_settings, in_batch_neg=in_batch_neg, seed=seed,
    )

    # Close the summary writer
    if summary_writer is not None:
        summary_writer.close()

    # Terminate the processes
    if distributed:
        # Wait for all processes to complete
        torch.distributed.barrier()
        # Release the distributed training resources
        torch.distributed.destroy_process_group()


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='Train the model')
    parser.add_argument(
        '--input', type=str, help='Input DNA sequences file', required=True
    )
    parser.add_argument(
        '--input_type', type=str, help='Input file type (fasta, kmer)', required=False, default='fasta'
    )
    parser.add_argument(
        '--output', type=str, help='Model file path to save', required=True
    )
    parser.add_argument(
        '--checkpoint', type=str, default="", help='Checkpoint file path to load'
    )
    parser.add_argument(
        '--k', type=int, default=4, help='k value'
    )
    parser.add_argument(
        '--tokenizer_method', type=str, default="uncanonical", help="Tokenizer method ('canonical', 'uncanonical'). SemiBin2: canonical"
    )
    parser.add_argument(
        '--out_dim', type=int, default=256, help='Output dimension value (SemiBin2: 100)'
    )
    parser.add_argument(
        '--neg_sample_per_pos', type=int, default=200, help='Negative samples count per positive'
    )
    parser.add_argument(
        '--max_seq_num', type=int, default=100000, help='Number of contigs to sample randomly from the file (0: all). It cannot be larger than the number of '
             'contigs in the file. SemiBin2: 0'
    )
    parser.add_argument(
        '--epoch', type=int, default=50, help='Epoch number (SemiBin2: 15)'
    )
    parser.add_argument(
        '--lr', type=float, default=0.001, help='Learning rate'
    )
    parser.add_argument(
        '--lr_decay', type=float, default=1.0,
        help='Factor multiplying the learning rate after each epoch (1.0: no decay). SemiBin2: 0.9'
    )
    parser.add_argument(
        '--loss_name', type=str, default="mahalanobis",
        help='Loss function (l2, bern_hinge_squared, mahalanobis). SemiBin2: bern_hinge_squared'
    )
    parser.add_argument(
        '--loss_threshold', type=float, default=1.0, help='Loss threshold value'
    )
    parser.add_argument(
        '--strategy', type=str, default="sequential",
        help='Learning starting strategy (sequential, mean_only, cov_only, together). The strategies other than '
             'mean_only train the covariance encoder, so they need the mahalanobis loss. SemiBin2: mean_only'
    )
    parser.add_argument(
        '--sampling', type=str, default="default",
        help="Pair sampling (default, semibin2). 'semibin2' follows SemiBin2's self-supervised training: only the "
             "contigs above the positive pair threshold are split into positive pairs, and the negatives are pairs of "
             "whole contigs drawn again at each epoch"
    )
    parser.add_argument(
        '--kmer_pseudocount', type=float, default=0.,
        help='Value added to every k-mer count before normalizing. SemiBin2: 1e-5'
    )
    parser.add_argument(
        '--min_contig_len', type=int, default=0,
        help="Contigs shorter than this are not used (0: all contigs). SemiBin2's --min-len: 1000 or 2500 bp"
    )
    parser.add_argument(
        '--num_layers', type=int, default=None,
        help="Number of hidden layers of the encoders, of transformer blocks with --architecture attention, or of "
             "hidden layers of the head over the band magnitudes with --architecture spectral "
             "(default: 1, UncertainGen; SemiBin2: 2; attention: 2; spectral: 0, an affine head)"
    )
    parser.add_argument(
        '--hidden_dim', type=int, default=512, help='Size of the hidden layers (SemiBin2: 512). Not used by --architecture attention'
    )
    parser.add_argument(
        '--activation', type=str, default=None,
        help="Activation of the hidden layers, or of the feedforward block with --architecture attention "
             "(sigmoid, leaky_relu, gelu, relu). Default: sigmoid (UncertainGen; SemiBin2: leaky_relu), "
             "or gelu for the attention encoder"
    )

    ### The attention encoder (see notes/attention_model.tex)
    parser.add_argument(
        '--architecture', type=str, default="mlp",
        help="Encoder to train: 'mlp' (UncertainGen, a multilayer perceptron over the k-mer counts), 'attention' "
             "(a transformer over the k-mers of a window, numbered with stride 1 and kept in their order) or "
             "'spectral' (the same rotary embeddings without the attention: the token embeddings are rotated by "
             "their positions and averaged, which is their Fourier transform at the band frequencies, and the band "
             "magnitudes are read by a head; O(L) in the window instead of O(L^2)) or 'fourier' (the whole Fourier "
             "transform instead of a few rotary bands: the token embeddings are a multivariate signal along the "
             "window, one channel each, and the power of every frequency is pooled into bands of the period and read "
             "by a head). The three window architectures need --tokenizer_method uncanonical and --strategy mean_only"
    )
    parser.add_argument(
        '--window_len', type=int, default=512,
        help="--architecture attention: length in bases of the windows the contigs are cut into. A contig gives one "
             "positive pair per two windows, so only the contigs of at least twice this length are used"
    )
    parser.add_argument(
        '--pairing', type=str, default=None,
        help="What a positive pair is, for the encoders that read windows: 'window' pairs a single window of a "
             "contig with another single window of it (the only one --architecture attention supports), 'half' "
             "pairs the two halves of a contig as the k-mer profile model does, each half read through its windows. "
             "Default: 'half' for --architecture spectral, 'window' for attention"
    )
    parser.add_argument(
        '--windows_per_half', type=int, default=32,
        help="--pairing half: the most windows a half is read through, drawn again at each epoch, one from each of "
             "that many equal blocks of the half (0: every window, which pads every half in a batch to the longest "
             "and is far slower). The default of 32 is 16384 bases, above the median half of these assemblies"
    )
    parser.add_argument(
        '--in_batch_negatives', type=int, default=None,
        help="Build the negative pairs out of the embeddings of a batch instead of encoding a fragment again for "
             "every negative pair it takes part in (0: no, 1: yes). The dataset then gives positive pairs only, and "
             "--neg_sample_per_pos becomes the negatives drawn per positive inside a batch, capped at --batch_size "
             "minus one. Default: on with --pairing half, where encoding a fragment is the whole cost, off otherwise"
    )
    parser.add_argument(
        '--d_model', type=int, default=128,
        help='--architecture attention or spectral: size of the token embeddings (spectral holds d_model / 2 bands)'
    )
    parser.add_argument(
        '--band_num', type=int, default=32,
        help="--architecture fourier: number of frequency bands the power spectrum is pooled into. Band 0 is the zero "
             "frequency, i.e. the k-mer profile, and the rest cover the periods from two tokens up to the window, "
             "spaced geometrically in the period so that the short periods, the codon above all, are resolved. Too "
             "few bands average the codon period away with its neighbours: over a window of 512 bases the band around "
             "three bases covers 2.00-4.39 tokens with 8 bands against 2.88-3.42 with 32"
    )
    parser.add_argument(
        '--num_heads', type=int, default=4,
        help='--architecture attention: number of attention heads. d_model must be a multiple of it, and the head size even'
    )
    parser.add_argument(
        '--ffn_mult', type=int, default=2,
        help='--architecture attention: the feedforward block of a transformer widens d_model by this factor'
    )
    parser.add_argument(
        '--dropout', type=float, default=0.2, help='--architecture attention: dropout of the transformer blocks'
    )
    parser.add_argument(
        '--rope_f_max', type=float, default=ROPE_F_MAX_CODON,
        help="--architecture attention: angular frequency of the highest rotary band, in radians per token. The default "
             "2*pi/3 puts it on the three base periodicity of a coding region; 1.0 gives the usual RoPE, whose bands "
             "cannot reach that period"
    )
    parser.add_argument(
        '--rope_base', type=float, default=0.,
        help="--architecture attention: decay of the rotary bands over a head (0: spread them over the window, which "
             "is about 240 for a window of 512 bases and a head of 32; the 10^4 of the language models would leave "
             "more than half of the bands with a period longer than the window)"
    )

    parser.add_argument(
        '--batch_size', type=int, default=100000, help='Batch size (0: no batch). SemiBin2: 2048'
    )
    parser.add_argument(
        '--drop_last_batch', type=int, default=0, help='Drop the last incomplete batch of each epoch (0: no, 1: yes). SemiBin2: 1'
    )
    parser.add_argument(
        '--save_every', type=int, default=5, help='Save checkpoint every x epochs (0 for no checkpoint)'
    )
    parser.add_argument(
        '--distributed', type=int, default=0, help='Use distributed training (0: no, 1: yes)'
    )
    parser.add_argument(
        '--device', type=str, default='cpu', help='Device to use (cpu, mps or gpu)'
    )
    parser.add_argument(
        '--log_dir', type=str, default="", help='Path directory to save the log file'
    )
    parser.add_argument(
        '--seed', type=int, default=1, help='Seed for random number generator'
    )

    args = parser.parse_args()

    ### Resolve and check the architecture dependent arguments
    assert args.architecture in ARCHITECTURES, \
        f"Unknown architecture: {args.architecture} (choose from {list(ARCHITECTURES)})"
    # The defaults of 'num_layers' and 'activation' depend on the architecture: UncertainGen's one hidden sigmoid layer
    # for the multilayer perceptron, and the usual two blocks with a GELU feedforward for the attention encoder
    if args.num_layers is None:
        # The spectral head is affine by default, so that it commutes with the average over the windows of a contig
        args.num_layers = {'attention': 2, 'spectral': 0, 'fourier': 0}.get(args.architecture, 1)
    if args.activation is None:
        args.activation = 'sigmoid' if args.architecture == 'mlp' else 'gelu'
    if args.pairing is None:
        args.pairing = 'half' if args.architecture in HALF_ARCHITECTURES else 'window'
    assert args.pairing in ('window', 'half'), f"Unknown pairing: {args.pairing} (choose from 'window', 'half')"
    if args.in_batch_negatives is None:
        args.in_batch_negatives = 1 if args.pairing == 'half' else 0
    if args.in_batch_negatives:
        assert args.batch_size > 1, "--in_batch_negatives needs a batch of at least two positive pairs"
        if args.neg_sample_per_pos > args.batch_size - 1:
            print(f"\t- Warning: --neg_sample_per_pos {args.neg_sample_per_pos} is above --batch_size minus one, so "
                  f"only {args.batch_size - 1} negative pairs per positive are available inside a batch. Raise "
                  f"--batch_size to reach the asked count.")
    if args.pairing == 'half':
        # AttentionEncoder reads one window at a time, and self-attention over a whole half does not fit in memory,
        # which is what the spectral encoder was written for
        assert args.architecture in HALF_ARCHITECTURES, (
            f"--pairing half needs --architecture {' or '.join(HALF_ARCHITECTURES)}, not {args.architecture}: only "
            f"those encoders read the "
            f"windows of a fragment together."
        )
    if args.architecture in WINDOW_ARCHITECTURES:
        # Counting the canonical k-mers folds each k-mer onto its reverse complement, which is well defined for the
        # counts but not for a sequence of tokens: reverse complementing a window reverses the order of its k-mers as
        # well, so folding them one by one is neither the window nor its reverse complement.
        assert args.tokenizer_method == 'uncanonical', (
            f"--architecture {args.architecture} needs --tokenizer_method uncanonical, not {args.tokenizer_method}: "
            f"folding each k-mer onto its reverse complement is not well defined once the order of the k-mers is read."
        )
        # Only the mean encoder is built, so there is no covariance encoder for the other strategies to train
        assert args.strategy == 'mean_only', (
            f"--architecture {args.architecture} needs --strategy mean_only, not {args.strategy}: it has no "
            f"covariance encoder (use --architecture mlp to train one)."
        )

    # Define the world size, i.e. total number of processes participating in the distributed training job
    world_size = None
    if args.distributed:
        assert torch.cuda.is_available(), "Distributed training requires CUDA"
        nodes_num = 1
        world_size = torch.cuda.device_count() * nodes_num
    else:
        if args.device == "gpu":
            assert torch.cuda.is_available(), "GPU is not available"
            device = torch.device(f"cuda")
        elif args.device == "mps":
            assert torch.backends.mps.is_available(), "MPS is not available"
            device = torch.device("mps")
        else:
            device = torch.device("cpu")


    print(f"+ Information")
    # Get the model name from the output path
    print(f"\t- k value: {args.k}")
    print(f"\t- Tokenizer method: {args.tokenizer_method}")
    print(f"\t- Loss name: {args.loss_name}")
    print(f"\t- Loss threshold value: {args.loss_threshold}")
    print(f"\t- Epoch number: {args.epoch}")
    print(f"\t- Batch size: {args.batch_size}")
    print(f"\t- Learning rate: {args.lr} (decay per epoch: {args.lr_decay})")
    print(f"\t- Drop the last incomplete batch: {bool(args.drop_last_batch)}")
    print(f"\t- k-mer pseudocount: {args.kmer_pseudocount}")
    print(f"\t- Output dimension: {args.out_dim}")
    print(f"\t- Negative sample per positive pair: {args.neg_sample_per_pos}")
    print(f"\t- Maximum number of sequence pairs to use: {args.max_seq_num}")
    if args.checkpoint != "":
        print(f"\t- Checkpoint file: {args.checkpoint}")
    print(f"\t- Learning starting strategy: {args.strategy}")
    print(f"\t- Pair sampling: {args.sampling}")
    print(f"\t- Architecture: {args.architecture}")
    if args.architecture == 'attention':
        token_num = args.window_len - args.k + 1
        rope_base = args.rope_base if args.rope_base > 0 else rope_base_for_window(
            token_num=token_num, f_max=args.rope_f_max, head_dim=args.d_model // args.num_heads
        )
        print(f"\t- Window length: {args.window_len} bases ({token_num} tokens)")
        print(f"\t- Transformer blocks: {args.num_layers} x {args.d_model} ({args.num_heads} heads, "
              f"feedforward x{args.ffn_mult}, {args.activation}, dropout {args.dropout})")
        print(f"\t- RoPE: highest band {args.rope_f_max:.4f} rad/token (period {2 * math.pi / args.rope_f_max:.2f} bp), "
              f"base {rope_base:.1f}")
        if args.batch_size > 4096:
            print(f"\t- Warning: the batch size is {args.batch_size}. Self-attention is quadratic in the window, so "
                  f"the batches of the k-mer profile model are far too large here; a few hundred pairs is a more "
                  f"usual value.")
    elif args.architecture == 'spectral':
        token_num = args.window_len - args.k + 1
        rope_base = args.rope_base if args.rope_base > 0 else rope_base_for_window(
            token_num=token_num, f_max=args.rope_f_max, head_dim=args.d_model
        )
        head = (f"{args.num_layers} x {args.hidden_dim} ({args.activation})" if args.num_layers > 0
                else "affine, which commutes with the average over the windows")
        print(f"\t- Window length: {args.window_len} bases ({token_num} tokens)")
        print(f"\t- Token embeddings: {args.d_model} ({args.d_model // 2} rotary bands)")
        print(f"\t- Head over the band magnitudes: {head}")
        print(f"\t- Negative pairs: {'drawn inside the batch' if args.in_batch_negatives else 'encoded as pairs'}")
        print(f"\t- Positive pair: {'the two halves of a contig' if args.pairing == 'half' else 'two windows'}"
              + (f", each read through at most {args.windows_per_half} windows" if args.pairing == 'half'
                 and args.windows_per_half > 0 else ""))
        print(f"\t- RoPE: highest band {args.rope_f_max:.4f} rad/token (period {2 * math.pi / args.rope_f_max:.2f} bp), "
              f"base {rope_base:.1f}")
    elif args.architecture == 'fourier':
        token_num = args.window_len - args.k + 1
        band_of_bin, band_counts = period_band_edges(token_num=token_num, band_num=args.band_num)
        head = (f"{args.num_layers} x {args.hidden_dim} ({args.activation})" if args.num_layers > 0
                else "affine, which commutes with the average over the windows")
        print(f"\t- Window length: {args.window_len} bases ({token_num} tokens, "
              f"{token_num // 2 + 1} frequency bins)")
        print(f"\t- Token embeddings: {args.d_model} channels of the signal")
        print(f"\t- Bands: {args.band_num} ({args.band_num * args.d_model} pooled powers), band 0 the zero frequency "
              f"i.e. the {args.k}-mer profile")
        # The periods of the bands, so that it can be seen whether the codon period is resolved
        periods = [token_num / bin_id for bin_id in range(1, token_num // 2 + 1)]
        edges = [f"{min(p for p, b in zip(periods, band_of_bin[1:]) if b == band):.1f}"
                 for band in range(1, args.band_num) if band_counts[band] > 0]
        print(f"\t- Shortest period of each band: {', '.join(edges)} tokens")
        print(f"\t- Head over the pooled power: {head}")
        print(f"\t- Negative pairs: {'drawn inside the batch' if args.in_batch_negatives else 'encoded as pairs'}")
        print(f"\t- Positive pair: {'the two halves of a contig' if args.pairing == 'half' else 'two windows'}"
              + (f", each read through at most {args.windows_per_half} windows" if args.pairing == 'half'
                 and args.windows_per_half > 0 else ""))
        if args.k == 1:
            print(f"\t- Warning: with --k 1 the tokens are single nucleotides, so the power spectrum reads the "
                  f"sequence only through the nucleotide pairs at each separation and no band recovers a k-mer "
                  f"profile longer than one base; the 4-mer composition the binning usually runs on is not "
                  f"recoverable. Use --k 4 to keep it in band 0.")
    else:
        print(f"\t- Hidden layers: {args.num_layers} x {args.hidden_dim} ({args.activation})")
    if args.distributed:
        print(f"\t- Distributed training is activated with {world_size} GPUs")
    else:
        print(f"\t- No distributed training")
        print(f"\t- Device: {device}")
    print(f"\t- Seed value: {args.seed}")
    print(f"\t- Output model name: {os.path.basename(args.output)}")

    ### Read the dataset and construct the tokenizer
    tokenizer = KmerTokenizer(k=args.k, counting_method = args.tokenizer_method)
    if args.pairing == 'half':
        # The two halves of a contig are the positive pair, each half read through the windows it is cut into, so
        # that every base of it enters its embedding
        training_dataset = HalfDataset(
            file_path=args.input, tokenizer=tokenizer, window_len=args.window_len,
            # The negatives are drawn inside the batch then, so the dataset gives positive pairs only
            neg_sample_per_pos=0 if args.in_batch_negatives else args.neg_sample_per_pos,
            input_type=args.input_type, max_contig_num=args.max_seq_num,
            seed=args.seed, min_contig_len=args.min_contig_len, windows_per_half=args.windows_per_half,
        )
    elif args.architecture in WINDOW_ARCHITECTURES:
        # These encoders read a window as a sequence of tokens, so the contigs are cut into windows of one length
        # instead of being counted into one k-mer profile each
        training_dataset = WindowDataset(
            file_path=args.input, tokenizer=tokenizer, window_len=args.window_len,
            neg_sample_per_pos=args.neg_sample_per_pos, input_type=args.input_type, max_contig_num=args.max_seq_num,
            seed=args.seed, min_contig_len=args.min_contig_len,
        )
    else:
        training_dataset = PairDataset(
            file_path=args.input, tokenizer=tokenizer, neg_sample_per_pos=args.neg_sample_per_pos,
            input_type=args.input_type, max_contig_num=args.max_seq_num, seed=args.seed,
            pair_sampling_strategy=args.sampling, min_contig_len=args.min_contig_len, kmer_pseudocount=args.kmer_pseudocount,
        )

    # The settings saved with the model, which the evaluation needs to embed the contigs as in training
    training_settings = {
        'k': args.k, 'kmer_counting_method': args.tokenizer_method, 'kmer_pseudocount': args.kmer_pseudocount,
        'loss_name': args.loss_name, 'strategy': args.strategy, 'sampling': args.sampling,
        'architecture': args.architecture,
    }
    if args.architecture in WINDOW_ARCHITECTURES:
        # The evaluation cuts a contig into windows of this length and averages their embeddings
        training_settings['window_len'] = args.window_len
        training_settings['pairing'] = args.pairing
    if args.architecture == 'fourier':
        training_settings['band_num'] = args.band_num
        training_settings['in_batch_negatives'] = bool(args.in_batch_negatives)

    # Define the arguments for the main worker function
    arguments = (
        world_size, args.distributed, training_dataset, args.output, args.checkpoint, args.out_dim, args.strategy,
        args.lr, args.epoch, args.batch_size, args.loss_name, args.loss_threshold, args.save_every,
        args.log_dir, args.seed, args.num_layers, args.hidden_dim, args.activation, args.lr_decay, bool(args.drop_last_batch),
        training_settings, args.architecture, args.d_model, args.num_heads, args.ffn_mult, args.dropout,
        args.rope_f_max, args.rope_base, args.neg_sample_per_pos if args.in_batch_negatives else 0, args.band_num,
    )
    if args.distributed:
        torch.multiprocessing.spawn(main_worker, nprocs=world_size, join=True, args=arguments)
    else:
        main_worker(*((device,) + arguments))
    print("+ Completed.")
