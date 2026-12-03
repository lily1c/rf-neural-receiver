"""Classical DSP demodulators for all 6 Emona complex-baseband I/Q links."""

from __future__ import annotations

import time
import numpy as np
from scipy.signal import resample_poly

from .links import AUDIO_SR, OSR, lowpass_audio, mulaw_decode_4bit


def _to_complex(iq_2ch: np.ndarray) -> np.ndarray:
    if iq_2ch.ndim != 2 or iq_2ch.shape[0] != 2:
        raise ValueError(f"Expected shape (2, T), got {iq_2ch.shape}")
    return iq_2ch[0].astype(np.float64) + 1j * iq_2ch[1].astype(np.float64)


def _norm_audio(y: np.ndarray) -> np.ndarray:
    peak = float(np.max(np.abs(y)))
    if peak < 1e-8:
        return np.zeros_like(y, dtype=np.float32)
    return ((y / peak) * 0.85).astype(np.float32)


def demod_am_envelope(iq_2ch: np.ndarray) -> np.ndarray:
    """Non-coherent envelope detector |I + jQ| - mean -> decimate 4x -> 4.2 kHz LPF."""
    z = _to_complex(iq_2ch)
    env = np.abs(z)
    env = env - np.mean(env)
    audio = resample_poly(env, 1, OSR)
    return _norm_audio(lowpass_audio(audio, 4200.0, sr=AUDIO_SR))


def demod_dsbsc_coherent(iq_2ch: np.ndarray) -> np.ndarray:
    """Fixed-LO coherent product detector Re{I + jQ} -> decimate 4x -> 4.2 kHz LPF."""
    z = _to_complex(iq_2ch)
    prod = z.real
    prod = prod - np.mean(prod)
    audio = resample_poly(prod, 1, OSR)
    return _norm_audio(lowpass_audio(audio, 4200.0, sr=AUDIO_SR))


def demod_fm_quadrature(iq_2ch: np.ndarray) -> np.ndarray:
    """Complex quadrature discriminator angle(z[n] * conj(z[n-1])) -> decimate 4x -> 4.5 kHz LPF."""
    z = _to_complex(iq_2ch)
    diff = np.angle(z[1:] * np.conj(z[:-1]))
    inst = np.concatenate([[0.0], diff])
    inst = inst - np.mean(inst)
    audio = resample_poly(inst, 1, OSR)
    return _norm_audio(lowpass_audio(audio, 4500.0, sr=AUDIO_SR))


def demod_fsk_bfsk(iq_2ch: np.ndarray) -> np.ndarray:
    """Non-coherent quadrature matched-filter BFSK detector -> 4-bit mu-law decode."""
    z = _to_complex(iq_2ch)
    sps = OSR
    n_syms = len(z) // sps
    blocks = z[: n_syms * sps].reshape(n_syms, sps)
    t_sym = np.arange(sps, dtype=np.float64)
    tone0 = np.exp(-1j * 2.0 * np.pi * 1.0 * t_sym / sps)
    tone1 = np.exp(+1j * 2.0 * np.pi * 1.0 * t_sym / sps)
    e0 = np.abs(blocks @ np.conj(tone0)) ** 2
    e1 = np.abs(blocks @ np.conj(tone1)) ** 2
    bits = (e1 > e0).astype(np.uint8)
    audio_6k = mulaw_decode_4bit(bits)
    audio_24k = resample_poly(audio_6k, OSR, 1)
    target_len = len(z) // OSR
    if len(audio_24k) < target_len:
        audio_24k = np.pad(audio_24k, (0, target_len - len(audio_24k)))
    else:
        audio_24k = audio_24k[:target_len]
    return _norm_audio(lowpass_audio(audio_24k, 3000.0, sr=AUDIO_SR))


def demod_psk_bpsk(iq_2ch: np.ndarray) -> np.ndarray:
    """Fixed-phase hard BPSK symbol detector -> 4-bit mu-law decode."""
    z = _to_complex(iq_2ch)
    sps = OSR
    n_syms = len(z) // sps
    sym_avg = z[: n_syms * sps].reshape(n_syms, sps).mean(axis=1)
    bits = (sym_avg.real > 0.0).astype(np.uint8)
    audio_6k = mulaw_decode_4bit(bits)
    audio_24k = resample_poly(audio_6k, OSR, 1)
    target_len = len(z) // OSR
    if len(audio_24k) < target_len:
        audio_24k = np.pad(audio_24k, (0, target_len - len(audio_24k)))
    else:
        audio_24k = audio_24k[:target_len]
    return _norm_audio(lowpass_audio(audio_24k, 3000.0, sr=AUDIO_SR))


CLASSICAL_DEMODULATORS = {
    "am_normal": demod_am_envelope,
    "am_overmod": demod_am_envelope,
    "dsbsc_phase": demod_dsbsc_coherent,
    "fm_nbfm": demod_fm_quadrature,
    "fsk_bfsk": demod_fsk_bfsk,
    "psk_bpsk": demod_psk_bpsk,
}


def demodulate_classical(iq_2ch: np.ndarray, link_name: str) -> tuple[np.ndarray, float]:
    """Run classical demodulator for `link_name` and return `(audio_24k, latency_ms)`."""
    if link_name not in CLASSICAL_DEMODULATORS:
        raise ValueError(f"Unknown link name: {link_name}")
    fn = CLASSICAL_DEMODULATORS[link_name]
    t0 = time.perf_counter()
    audio = fn(iq_2ch)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return audio, latency_ms
