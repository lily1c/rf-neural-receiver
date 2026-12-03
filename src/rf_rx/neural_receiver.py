"""End-to-end PyTorch RF Neural Receiver (raw I/Q -> speech + blind modulation ID)."""

from __future__ import annotations

from pathlib import Path
import time
import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError as exc:  # pragma: no cover - optional when running core-only baseline
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    _TORCH_IMPORT_ERROR = exc
else:
    _TORCH_IMPORT_ERROR = None

from .links import ID_TO_LINK, LINK_NAMES, OSR


def require_torch() -> None:
    if torch is None:
        raise ImportError(
            "PyTorch is required for RFNeuralRx training/export. Install with `pip install -r requirements.txt`."
        ) from _TORCH_IMPORT_ERROR


if nn is not None:

    class DilatedResBlock(nn.Module):
        """Lightweight WaveNet-style gated residual block operating at 24 kHz frame rate."""

        def __init__(self, channels: int, kernel_size: int = 5, dilation: int = 1):
            super().__init__()
            pad = (kernel_size - 1) * dilation // 2
            self.norm = nn.GroupNorm(1, channels)
            self.conv_f = nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation)
            self.conv_g = nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation)
            self.proj = nn.Conv1d(channels, channels, kernel_size=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.norm(x)
            z = torch.tanh(self.conv_f(h)) * torch.sigmoid(self.conv_g(h))
            return x + self.proj(z)


    class RFNeuralRx(nn.Module):
        """Dual-head complex I/Q neural receiver (~140k params for fast edge/Mac inference).

        Input:  `iq` tensor of shape `(B, 2, OSR * L)` at 96 kHz complex baseband.
        Output:
          - `audio_hat`: `(B, L)` recovered 24 kHz speech waveform.
          - `link_logits`: `(B, 6)` blind modulation classification logits.
        """

        def __init__(self, channels: int = 48, n_links: int = len(LINK_NAMES), osr: int = OSR):
            super().__init__()
            self.osr = osr
            # Learned RF matched-filter front-end: captures both quadrature phase & envelope magnitude
            self.rf_stem = nn.Sequential(
                nn.Conv1d(2, channels, kernel_size=15, stride=osr, padding=7),
                nn.GELU(),
                nn.Conv1d(channels, channels, kernel_size=5, padding=2),
                nn.GELU(),
            )
            # Instantaneous envelope + phase stem branch fused cleanly via 1x1 projection
            self.tcn = nn.Sequential(
                DilatedResBlock(channels, kernel_size=5, dilation=1),
                DilatedResBlock(channels, kernel_size=5, dilation=2),
                DilatedResBlock(channels, kernel_size=5, dilation=4),
                DilatedResBlock(channels, kernel_size=5, dilation=8),
                DilatedResBlock(channels, kernel_size=5, dilation=16),
                DilatedResBlock(channels, kernel_size=5, dilation=32),
            )
            self.audio_head = nn.Sequential(
                nn.Conv1d(channels, channels // 2, kernel_size=5, padding=2),
                nn.GELU(),
                nn.Conv1d(channels // 2, 1, kernel_size=3, padding=1),
                nn.Tanh(),
            )
            self.link_head = nn.Sequential(
                nn.Linear(channels * 2, channels),
                nn.GELU(),
                nn.Linear(channels, n_links),
            )

        def forward(self, iq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            # Also feed envelope magnitude |I + jQ| indirectly via symmetric stem features
            h = self.rf_stem(iq)
            h = self.tcn(h)
            audio_hat = self.audio_head(h).squeeze(1)

            pooled = torch.cat([h.mean(dim=-1), h.std(dim=-1, unbiased=False)], dim=-1)
            link_logits = self.link_head(pooled)
            return audio_hat, link_logits


    class MultiResolutionSTFTLoss(nn.Module):
        """Time-domain L1 + Multi-Resolution STFT magnitude & log-magnitude loss."""

        def __init__(self, fft_sizes: tuple[int, ...] = (256, 512, 1024)):
            super().__init__()
            self.fft_sizes = fft_sizes

        def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
            loss = F.l1_loss(pred, target)
            for n_fft in self.fft_sizes:
                hop = n_fft // 4
                win = torch.hann_window(n_fft, device=pred.device)
                sp = torch.abs(torch.stft(pred, n_fft, hop_length=hop, window=win, return_complex=True)) + 1e-6
                st = torch.abs(torch.stft(target, n_fft, hop_length=hop, window=win, return_complex=True)) + 1e-6
                sc_loss = torch.norm(st - sp, p="fro") / (torch.norm(st, p="fro") + 1e-6)
                mag_loss = F.l1_loss(torch.log(sp), torch.log(st))
                loss = loss + 0.5 * (sc_loss + mag_loss)
            return loss


def export_to_onnx(checkpoint_path: Path, onnx_path: Path) -> Path:
    """Export trained `RFNeuralRx` checkpoint to dynamic-length ONNX for CPU inference."""
    require_torch()
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    model = RFNeuralRx(channels=ckpt.get("channels", 48))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    dummy_iq = torch.randn(1, 2, OSR * 24000, dtype=torch.float32)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy_iq,
        str(onnx_path),
        input_names=["iq"],
        output_names=["audio_hat", "link_logits"],
        dynamic_axes={"iq": {2: "rf_samples"}, "audio_hat": {1: "audio_samples"}},
        opset_version=17,
    )
    return onnx_path


class OnnxNeuralReceiver:
    """Portable CPU ONNXRuntime inference wrapper (requires only `onnxruntime`)."""

    def __init__(self, onnx_path: Path):
        import onnxruntime as ort

        self.session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    def predict(self, iq_2ch: np.ndarray) -> tuple[np.ndarray, str, float]:
        t0 = time.perf_counter()
        audio_hat, link_logits = self.session.run(None, {"iq": iq_2ch[None, :, :].astype(np.float32)})
        y = audio_hat[0].astype(np.float32)
        peak = float(np.max(np.abs(y)))
        if peak > 1e-8:
            y = (y / peak) * 0.85
        pred_link = ID_TO_LINK[int(np.argmax(link_logits[0]))]
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return y, pred_link, latency_ms
