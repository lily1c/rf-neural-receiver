"""Complex baseband I/Q RF channel synthesizer for all 6 Emona speech links.

Every link maps an input 24 kHz mono speech array `x` (trimmed to a multiple of 4
samples) onto a uniform `(2, 4 * len(x))` float32 complex-baseband `(I, Q)` tensor
at `96 kHz` (`OSR = 4`), pairing physical RF impairments cleanly across all 6 schemes.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.signal import butter, filtfilt, resample_poly

AUDIO_SR = 24000
OSR = 4
RF_SR = AUDIO_SR * OSR  # 96 kHz complex baseband

LINK_NAMES: tuple[str, ...] = (
    "am_normal",
    "am_overmod",
    "dsbsc_phase",
    "fm_nbfm",
    "fsk_bfsk",
    "psk_bpsk",
)
LINK_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(LINK_NAMES)}
ID_TO_LINK: dict[int, str] = {idx: name for idx, name in enumerate(LINK_NAMES)}


@dataclass(frozen=True)
class LinkParams:
    """Physical channel parameters sampled per utterance."""

    link_name: str
    snr_db: float
    phase_deg: float = 0.0
    cfo_hz: float = 0.0
    mod_index: float = 0.70
    fm_dev_hz: float = 4000.0
    multipath_tap: float = 0.0


def lowpass_audio(x: np.ndarray, cutoff_hz: float = 4500.0, sr: int = AUDIO_SR, order: int = 5) -> np.ndarray:
    b, a = butter(order, min(cutoff_hz, 0.45 * sr) / (0.5 * sr), btype="low")
    return filtfilt(b, a, x).astype(np.float32)


def add_complex_awgn(iq: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Add circular complex white Gaussian noise at a target signal-to-noise ratio."""
    sig_power = float(np.mean(np.abs(iq) ** 2)) + 1e-12
    noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    sigma = np.sqrt(noise_power / 2.0)
    noise = rng.normal(0.0, sigma, size=iq.shape) + 1j * rng.normal(0.0, sigma, size=iq.shape)
    return (iq + noise).astype(np.complex64)


def apply_carrier_and_channel(
    iq: np.ndarray,
    phase_deg: float,
    cfo_hz: float,
    multipath_tap: float,
    snr_db: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply LO phase offset, residual frequency drift, optional 2-tap multipath, and AWGN."""
    t = np.arange(len(iq), dtype=np.float64) / RF_SR
    rot = np.exp(1j * (np.deg2rad(phase_deg) + 2.0 * np.pi * cfo_hz * t))
    out = iq.astype(np.complex128) * rot
    if abs(multipath_tap) > 1e-6:
        delayed = np.concatenate([np.zeros(3, dtype=np.complex128), out[:-3]])
        out = (out + multipath_tap * delayed) / np.sqrt(1.0 + abs(multipath_tap) ** 2)
    return add_complex_awgn(out.astype(np.complex64), snr_db, rng)


def mulaw_encode_4bit(x_6k: np.ndarray, mu: float = 31.0) -> np.ndarray:
    """Encode normalized [-1, 1] 6 kHz speech into packed 4-bit mu-law bit vectors `(N_6k, 4)`."""
    x_clip = np.clip(x_6k, -1.0, 1.0)
    comp = np.sign(x_clip) * np.log1p(mu * np.abs(x_clip)) / np.log1p(mu)
    q = np.clip(np.round((comp + 1.0) * 7.5), 0, 15).astype(np.uint8)
    bits = ((q[:, None] >> np.arange(3, -1, -1, dtype=np.uint8)) & 1).astype(np.uint8)
    return bits.reshape(-1)


def mulaw_decode_4bit(bits: np.ndarray, mu: float = 31.0) -> np.ndarray:
    """Decode binary bits `(4 * N_6k,)` back into normalized 6 kHz speech."""
    usable = (len(bits) // 4) * 4
    nibbles = bits[:usable].reshape(-1, 4)
    weights = np.array([8, 4, 2, 1], dtype=np.uint8)
    q = (nibbles * weights[None, :]).sum(axis=1).astype(np.float32)
    comp = (q / 7.5) - 1.0
    x = np.sign(comp) * ((1.0 + mu) ** np.abs(comp) - 1.0) / mu
    return x.astype(np.float32)


def sample_link_params(link_name: str, rng: np.random.Generator, hard_mode: bool = False) -> LinkParams:
    """Sample realistic hardware-inspired channel parameters for data augmentation or test."""
    if link_name == "am_normal":
        return LinkParams(
            link_name=link_name,
            snr_db=float(rng.uniform(14.0 if hard_mode else 18.0, 26.0)),
            phase_deg=float(rng.uniform(-180.0, 180.0)),
            cfo_hz=float(rng.uniform(-60.0, 60.0)),
            mod_index=float(rng.uniform(0.55, 0.85)),
            multipath_tap=float(rng.uniform(0.0, 0.15)),
        )
    if link_name == "am_overmod":
        return LinkParams(
            link_name=link_name,
            snr_db=float(rng.uniform(14.0 if hard_mode else 16.0, 24.0)),
            phase_deg=float(rng.uniform(-180.0, 180.0)),
            cfo_hz=float(rng.uniform(-60.0, 60.0)),
            mod_index=float(rng.uniform(1.20, 1.55)),
            multipath_tap=float(rng.uniform(0.0, 0.15)),
        )
    if link_name == "dsbsc_phase":
        return LinkParams(
            link_name=link_name,
            snr_db=float(rng.uniform(12.0 if hard_mode else 15.0, 24.0)),
            phase_deg=float(rng.choice([-1.0, 1.0]) * rng.uniform(35.0, 78.0)),
            cfo_hz=float(rng.uniform(-25.0, 25.0)),
            multipath_tap=float(rng.uniform(0.0, 0.10)),
        )
    if link_name == "fm_nbfm":
        return LinkParams(
            link_name=link_name,
            snr_db=float(rng.uniform(10.0 if hard_mode else 14.0, 26.0)),
            phase_deg=float(rng.uniform(-180.0, 180.0)),
            cfo_hz=float(rng.uniform(-120.0, 120.0)),
            fm_dev_hz=float(rng.uniform(3000.0, 5500.0)),
            multipath_tap=float(rng.uniform(0.0, 0.12)),
        )
    if link_name == "fsk_bfsk":
        return LinkParams(
            link_name=link_name,
            snr_db=float(rng.uniform(2.5 if hard_mode else 4.0, 10.0)),
            phase_deg=float(rng.uniform(-180.0, 180.0)),
            cfo_hz=float(rng.uniform(-150.0, 150.0)),
        )
    if link_name == "psk_bpsk":
        return LinkParams(
            link_name=link_name,
            snr_db=float(rng.uniform(2.5 if hard_mode else 4.0, 9.5)),
            phase_deg=float(rng.choice([-1.0, 1.0]) * rng.uniform(15.0, 50.0)),
            cfo_hz=float(rng.uniform(-20.0, 20.0)),
        )
    raise ValueError(f"Unknown link name: {link_name}")


def synthesize_link_iq(
    audio_24k: np.ndarray,
    params: LinkParams,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate `(iq_2ch, clean_aligned)` from 24 kHz mono speech.

    Returns:
      iq_2ch: `float32` array of shape `(2, 4 * N)` at `96 kHz`.
      clean_aligned: peak-normalized `float32` target speech of shape `(N,)` at `24 kHz`.
    """
    n_aligned = (len(audio_24k) // OSR) * OSR
    if n_aligned < AUDIO_SR // 4:
        raise ValueError(f"Clip too short after alignment: {n_aligned} samples")

    x = audio_24k[:n_aligned].astype(np.float32)
    x = x / max(float(np.max(np.abs(x))), 1e-6)

    if params.link_name in ("am_normal", "am_overmod"):
        x_rf = resample_poly(x, OSR, 1).astype(np.float32)
        env = 1.0 + params.mod_index * x_rf
        iq_clean = env.astype(np.complex64)
        iq_rx = apply_carrier_and_channel(
            iq_clean, params.phase_deg, params.cfo_hz, params.multipath_tap, params.snr_db, rng
        )
    elif params.link_name == "dsbsc_phase":
        x_rf = resample_poly(x, OSR, 1).astype(np.float32)
        iq_rx = apply_carrier_and_channel(
            x_rf.astype(np.complex64),
            params.phase_deg,
            params.cfo_hz,
            params.multipath_tap,
            params.snr_db,
            rng,
        )
    elif params.link_name == "fm_nbfm":
        x_rf = resample_poly(x, OSR, 1).astype(np.float64)
        inst_phase = 2.0 * np.pi * params.fm_dev_hz * np.cumsum(x_rf) / RF_SR
        iq_clean = np.exp(1j * inst_phase).astype(np.complex64)
        iq_rx = apply_carrier_and_channel(
            iq_clean, params.phase_deg, params.cfo_hz, params.multipath_tap, params.snr_db, rng
        )
    elif params.link_name == "fsk_bfsk":
        x_6k = resample_poly(x, 1, OSR)
        bits = mulaw_encode_4bit(x_6k)
        # Orthogonal BFSK in 4 complex samples at 96 kHz: k=0 (DC/lower tone) vs k=1 (24 kHz offset)
        sps = 4
        t_sym = np.arange(sps, dtype=np.float64)
        tone0 = np.exp(-1j * 2.0 * np.pi * 1.0 * t_sym / sps)
        tone1 = np.exp(+1j * 2.0 * np.pi * 1.0 * t_sym / sps)
        iq_clean = np.where(bits[:, None] == 1, tone1[None, :], tone0[None, :]).reshape(-1)
        iq_rx = apply_carrier_and_channel(
            iq_clean[: len(x) * OSR].astype(np.complex64),
            params.phase_deg,
            params.cfo_hz,
            0.0,
            params.snr_db,
            rng,
        )
    elif params.link_name == "psk_bpsk":
        x_6k = resample_poly(x, 1, OSR)
        bits = mulaw_encode_4bit(x_6k)
        sps = 4
        syms = np.where(bits == 1, 1.0, -1.0).astype(np.complex64)
        iq_clean = np.repeat(syms, sps)
        iq_rx = apply_carrier_and_channel(
            iq_clean[: len(x) * OSR],
            params.phase_deg,
            params.cfo_hz,
            0.0,
            params.snr_db,
            rng,
        )
    else:
        raise ValueError(f"Unsupported link: {params.link_name}")

    # Normalize RX RMS to 1.0 so neural receiver sees scale-consistent I/Q inputs
    rms = float(np.sqrt(np.mean(np.abs(iq_rx) ** 2))) + 1e-8
    iq_norm = iq_rx / rms
    iq_2ch = np.stack([iq_norm.real, iq_norm.imag], axis=0).astype(np.float32)
    return iq_2ch, x.astype(np.float32)
