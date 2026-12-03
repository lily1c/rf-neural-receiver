"""Evaluation metrics for speech recovery and receiver inference latency."""

from __future__ import annotations

import numpy as np
from pystoi import stoi


def compute_normalized_snr_db(clean: np.ndarray, estimate: np.ndarray) -> float:
    """Compute RMS-normalized SNR (dB) with sign-invariant polarity check."""
    n = min(len(clean), len(estimate))
    c = clean[:n].astype(np.float64)
    e = estimate[:n].astype(np.float64)
    c_norm = c / (np.sqrt(np.mean(c**2)) + 1e-12)
    e_norm = e / (np.sqrt(np.mean(e**2)) + 1e-12)
    err_pos = np.mean((c_norm - e_norm) ** 2) + 1e-12
    err_neg = np.mean((c_norm + e_norm) ** 2) + 1e-12
    # Handle 180-deg DSB-SC phase inversion fairly if purely inverted, or check direct match
    best_err = min(err_pos, err_neg) if err_neg < 0.25 * err_pos else err_pos
    return float(10.0 * np.log10(np.mean(c_norm**2) / best_err))


def compute_stoi(clean: np.ndarray, estimate: np.ndarray, sr: int = 24000) -> float:
    """Compute Short-Time Objective Intelligibility (STOI) on clipped matching arrays."""
    n = min(len(clean), len(estimate))
    c = clean[:n].astype(np.float64)
    e = estimate[:n].astype(np.float64)
    if np.max(np.abs(e)) < 1e-9 or np.max(np.abs(c)) < 1e-9:
        return 0.0
    return float(stoi(c, e, sr, extended=False))


def score_utterance(clean: np.ndarray, estimate: np.ndarray, sr: int = 24000) -> dict[str, float]:
    """Return normalized SNR (dB) and STOI for one recovered utterance."""
    return {
        "snr_db": compute_normalized_snr_db(clean, estimate),
        "stoi": compute_stoi(clean, estimate, sr=sr),
    }
