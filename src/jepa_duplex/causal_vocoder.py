"""Stage 0: Lightweight Causal Streaming Vocoder (2-5M params) + MR-STFT / GAN losses.

Maps 100 Hz Causal Mel frames ([B, 80, T_mel] or single tick [B, 8, 80]) to
24 kHz PCM waveform ([B, 1, T_mel * 240] or single tick [B, 1920]) with:
  - Strictly zero future lookahead (all Conv1d and ConvTranspose1d are causal).
  - Exact streaming-vs-batch equivalence via explicit cross-chunk state caches.
  - Pretrained independently in Stage 0 and frozen before Stage 2/3 duplex training.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import VocoderConfig


class CausalConv1d(nn.Module):
    """Strictly causal 1D convolution with exact streaming cache support."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int = 1,
        bias: bool = True,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=0,
            bias=bias,
        )

    def init_cache(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return torch.zeros(batch_size, self.in_channels, self.pad, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pad > 0:
            x = F.pad(x, (self.pad, 0))
        return self.conv(x)

    def step(self, x: torch.Tensor, cache: Optional[torch.Tensor]) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if self.pad == 0:
            return self.conv(x), None
        if cache is None:
            cache = self.init_cache(x.size(0), x.device, x.dtype)
        x_cat = torch.cat([cache, x], dim=-1)
        out = self.conv(x_cat)
        new_cache = x_cat[:, :, -self.pad :].clone()
        return out, new_cache


class CausalConvTranspose1d(nn.Module):
    """Strictly causal 1D transposed convolution (kernel_size == 2 * stride).

    Prepends 1 previous input frame so output slice [stride : (T + 1) * stride]
    depends strictly on x_{t-1} and x_t with zero future lookahead and exact
    streaming chunk-to-batch equivalence.
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int):
        super().__init__()
        assert kernel_size == 2 * stride, (
            f"Exact causal streaming ConvTranspose1d expects kernel_size == 2*stride, "
            f"got k={kernel_size}, s={stride}"
        )
        self.in_channels = in_channels
        self.stride = stride
        self.deconv = nn.ConvTranspose1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=0,
        )

    def init_cache(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return torch.zeros(batch_size, self.in_channels, 1, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t_in = x.size(-1)
        x_cat = F.pad(x, (1, 0))  # [B, C, t_in + 1]
        y = self.deconv(x_cat)    # [B, C_out, (t_in + 2) * stride]
        return y[:, :, self.stride : (t_in + 1) * self.stride]

    def step(self, x: torch.Tensor, cache: Optional[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        t_in = x.size(-1)
        if cache is None:
            cache = self.init_cache(x.size(0), x.device, x.dtype)
        x_cat = torch.cat([cache, x], dim=-1)
        y = self.deconv(x_cat)
        out = y[:, :, self.stride : (t_in + 1) * self.stride]
        new_cache = x_cat[:, :, -1:].clone()
        return out, new_cache


class CausalResBlock(nn.Module):
    """Causal HiFi-GAN style residual block with dilated causal convolutions."""

    def __init__(self, channels: int, kernel_size: int, dilations: Tuple[int, ...]):
        super().__init__()
        self.convs1 = nn.ModuleList(
            [CausalConv1d(channels, channels, kernel_size, dilation=d) for d in dilations]
        )
        self.convs2 = nn.ModuleList(
            [CausalConv1d(channels, channels, kernel_size, dilation=1) for _ in dilations]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for c1, c2 in zip(self.convs1, self.convs2):
            xt = F.leaky_relu(x, 0.1)
            xt = c1(xt)
            xt = F.leaky_relu(xt, 0.1)
            xt = c2(xt)
            x = x + xt
        return x

    def step(
        self,
        x: torch.Tensor,
        caches: Optional[List[Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]]],
    ) -> Tuple[torch.Tensor, List[Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]]]:
        if caches is None:
            caches = [(None, None) for _ in range(len(self.convs1))]
        new_caches: List[Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]] = []
        for idx, (c1, c2) in enumerate(zip(self.convs1, self.convs2)):
            cache1, cache2 = caches[idx]
            xt = F.leaky_relu(x, 0.1)
            xt, nc1 = c1.step(xt, cache1)
            xt = F.leaky_relu(xt, 0.1)
            xt, nc2 = c2.step(xt, cache2)
            x = x + xt
            new_caches.append((nc1, nc2))
        return x, new_caches


class CausalVocoder(nn.Module):
    """Lightweight 2-5M Causal Streaming Vocoder (Mel [B, T, 80] -> PCM [B, T*240])."""

    def __init__(self, cfg: VocoderConfig = VocoderConfig()):
        super().__init__()
        self.cfg = cfg
        self.num_kernels = len(cfg.resblock_kernel_sizes)
        self.conv_pre = CausalConv1d(cfg.n_mels, cfg.initial_channels, kernel_size=7)

        self.ups = nn.ModuleList()
        self.resblocks = nn.ModuleList()
        ch = cfg.initial_channels
        for rate, k in zip(cfg.upsample_rates, cfg.upsample_kernel_sizes):
            out_ch = ch // 2
            self.ups.append(CausalConvTranspose1d(ch, out_ch, kernel_size=k, stride=rate))
            for rk, dils in zip(cfg.resblock_kernel_sizes, cfg.resblock_dilations):
                self.resblocks.append(CausalResBlock(out_ch, rk, dils))
            ch = out_ch

        self.conv_post = CausalConv1d(ch, 1, kernel_size=7)

    @property
    def total_upsample(self) -> int:
        prod = 1
        for r in self.cfg.upsample_rates:
            prod *= r
        return prod

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        """Offline causal synthesis: mel [B, T_frames, 80] -> pcm [B, T_frames * 240]."""
        assert mel.ndim == 3 and mel.size(-1) == self.cfg.n_mels, f"Expected [B, T, 80], got {tuple(mel.shape)}"
        x = mel.transpose(1, 2)  # [B, 80, T]
        x = self.conv_pre(x)
        for i, up in enumerate(self.ups):
            x = F.leaky_relu(x, 0.1)
            x = up(x)
            xs = None
            for j in range(self.num_kernels):
                rb = self.resblocks[i * self.num_kernels + j]
                out = rb(x)
                xs = out if xs is None else (xs + out)
            x = xs / self.num_kernels  # type: ignore[operator]
        x = F.leaky_relu(x, 0.1)
        x = torch.tanh(self.conv_post(x))
        return x.squeeze(1)  # [B, T * 240]

    def step_tick(
        self,
        mel_tick: torch.Tensor,
        state: Optional[Dict[str, object]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, object]]:
        """Streaming single-tick synthesis: mel_tick [B, 8, 80] -> (pcm [B, 1920], new_state)."""
        assert mel_tick.ndim == 3 and mel_tick.size(-1) == self.cfg.n_mels
        if state is None:
            state = {}

        x = mel_tick.transpose(1, 2)  # [B, 80, 8]
        new_state: Dict[str, object] = {}

        x, new_state["pre"] = self.conv_pre.step(x, state.get("pre"))  # type: ignore[arg-type]
        for i, up in enumerate(self.ups):
            x = F.leaky_relu(x, 0.1)
            x, new_state[f"up_{i}"] = up.step(x, state.get(f"up_{i}"))  # type: ignore[arg-type]
            xs = None
            for j in range(self.num_kernels):
                key = f"rb_{i}_{j}"
                rb = self.resblocks[i * self.num_kernels + j]
                out, new_state[key] = rb.step(x, state.get(key))  # type: ignore[arg-type]
                xs = out if xs is None else (xs + out)
            x = xs / self.num_kernels  # type: ignore[operator]

        x = F.leaky_relu(x, 0.1)
        x, new_state["post"] = self.conv_post.step(x, state.get("post"))  # type: ignore[arg-type]
        pcm = torch.tanh(x).squeeze(1)
        return pcm, new_state


class MultiResolutionSTFTLoss(nn.Module):
    """Multi-Resolution STFT Loss (spectral convergence + log-magnitude L1) for Stage 0."""

    def __init__(
        self,
        fft_sizes: Tuple[int, ...] = (256, 512, 1024),
        hop_sizes: Tuple[int, ...] = (64, 128, 256),
        win_lengths: Tuple[int, ...] = (240, 480, 960),
    ):
        super().__init__()
        self.configs = list(zip(fft_sizes, hop_sizes, win_lengths))

    def forward(self, pred_pcm: torch.Tensor, target_pcm: torch.Tensor) -> torch.Tensor:
        total = pred_pcm.new_tensor(0.0)
        for n_fft, hop, win_len in self.configs:
            window = torch.hann_window(win_len, device=pred_pcm.device, dtype=pred_pcm.dtype)
            sp = torch.stft(pred_pcm, n_fft, hop_length=hop, win_length=win_len, window=window, return_complex=True).abs()
            st = torch.stft(target_pcm, n_fft, hop_length=hop, win_length=win_len, window=window, return_complex=True).abs()
            sc_loss = torch.norm(st - sp, p="fro", dim=(-2, -1)) / (torch.norm(st, p="fro", dim=(-2, -1)) + 1e-6)
            mag_loss = F.l1_loss(torch.log(sp.clamp_min(1e-5)), torch.log(st.clamp_min(1e-5)))
            total = total + sc_loss.mean() + mag_loss
        return total / len(self.configs)


class ScaleDiscriminator(nn.Module):
    """Single-scale strided 1D convolutional waveform discriminator."""

    def __init__(self):
        super().__init__()
        self.convs = nn.ModuleList(
            [
                nn.Conv1d(1, 32, 15, stride=1, padding=7),
                nn.Conv1d(32, 64, 41, stride=4, groups=4, padding=20),
                nn.Conv1d(64, 128, 41, stride=4, groups=16, padding=20),
                nn.Conv1d(128, 256, 41, stride=4, groups=16, padding=20),
                nn.Conv1d(256, 256, 5, stride=1, padding=2),
            ]
        )
        self.conv_post = nn.Conv1d(256, 1, 3, stride=1, padding=1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        fmap: List[torch.Tensor] = []
        for conv in self.convs:
            x = F.leaky_relu(conv(x), 0.1)
            fmap.append(x)
        x = self.conv_post(x)
        fmap.append(x)
        return x.flatten(1, -1), fmap


class MultiScaleWaveformDiscriminator(nn.Module):
    """3-scale waveform discriminator for Stage 0 adversarial Vocoder training."""

    def __init__(self):
        super().__init__()
        self.discriminators = nn.ModuleList([ScaleDiscriminator() for _ in range(3)])
        self.pools = nn.ModuleList([nn.Identity(), nn.AvgPool1d(2, 2), nn.AvgPool1d(4, 4)])

    def forward(
        self,
        y_real: torch.Tensor,
        y_fake: torch.Tensor,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[List[torch.Tensor]], List[List[torch.Tensor]]]:
        if y_real.ndim == 2:
            y_real = y_real.unsqueeze(1)
        if y_fake.ndim == 2:
            y_fake = y_fake.unsqueeze(1)
        d_reals, d_fakes, f_reals, f_fakes = [], [], [], []
        for disc, pool in zip(self.discriminators, self.pools):
            dr, fr = disc(pool(y_real))
            df, ff = disc(pool(y_fake))
            d_reals.append(dr)
            d_fakes.append(df)
            f_reals.append(fr)
            f_fakes.append(ff)
        return d_reals, d_fakes, f_reals, f_fakes
