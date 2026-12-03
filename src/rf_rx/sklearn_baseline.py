"""Zero-PyTorch fast IQ-feature ML demodulator and blind RF link classifier.

Runs out-of-the-box with NumPy/SciPy/scikit-learn in seconds so the full 6-link
RF-to-speech pipeline, speaker-disjoint split, blind link sensing, and metrics
can be verified immediately on CPU before heavy PyTorch training.
"""

from __future__ import annotations

import time
import numpy as np
from scipy.signal import resample_poly
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .links import AUDIO_SR, LINK_TO_ID, ID_TO_LINK, OSR, lowpass_audio


def extract_clip_rf_signature(iq_2ch: np.ndarray) -> np.ndarray:
    """Compute translation/duration-invariant RF modulation features for blind sensing."""
    z = iq_2ch[0].astype(np.float64) + 1j * iq_2ch[1].astype(np.float64)
    env = np.abs(z)
    env_mean = float(np.mean(env))
    env_std = float(np.std(env)) + 1e-8
    env_zero_frac = float(np.mean(env < 0.25 * env_mean))

    # Dominant IQ constellation covariance eigenvalues (linearly polarized DSB-SC/BPSK vs circular AM/FM)
    cov = np.cov(np.stack([z.real, z.imag], axis=0))
    eigvals = np.sort(np.linalg.eigvalsh(cov))[::-1]
    eig_ratio = float((eigvals[0] + 1e-8) / (eigvals[1] + 1e-8))

    # Instantaneous frequency dynamics
    dphi = np.angle(z[1:] * np.conj(z[:-1]))
    dphi_abs_mean = float(np.mean(np.abs(dphi)))
    dphi_std = float(np.std(dphi))
    dphi_pi_frac = float(np.mean(np.abs(dphi) > 2.2))  # captures BPSK/overmod 180-deg phase flips

    # Symbol-boundary autocorrelation at OSR=4 (high for rectangular 4-sample FSK/BPSK symbols)
    blocks = z[: (len(z) // OSR) * OSR].reshape(-1, OSR)
    intra_coh = float(np.mean(np.abs(blocks.mean(axis=1)) / (np.mean(np.abs(blocks), axis=1) + 1e-8)))

    # Spectral flatness of complex baseband
    fft_mag = np.abs(np.fft.fft(z[: min(len(z), 32768)])) ** 2 + 1e-12
    spec_flat = float(np.exp(np.mean(np.log(fft_mag))) / np.mean(fft_mag))

    return np.array(
        [
            env_mean,
            env_std / (env_mean + 1e-8),
            env_zero_frac,
            np.log1p(eig_ratio),
            dphi_abs_mean,
            dphi_std,
            dphi_pi_frac,
            intra_coh,
            spec_flat,
        ],
        dtype=np.float32,
    )


def extract_frame_features(iq_2ch: np.ndarray, link_id_onehot: np.ndarray | None = None) -> np.ndarray:
    """Build aligned 24 kHz physics-informed I/Q frame features `(N_24k, F)` from `(2, 4*N)` IQ."""
    z = iq_2ch[0].astype(np.float64) + 1j * iq_2ch[1].astype(np.float64)
    n_frames = len(z) // OSR
    z = z[: n_frames * OSR]

    # Estimate dominant coherent axis via IQ covariance top eigenvector (phase-rotation invariance!)
    cov = np.cov(np.stack([z.real, z.imag], axis=0))
    eigvals, eigvecs = np.linalg.eigh(cov)
    principal_axis = eigvecs[:, -1]
    proj_main = z.real * principal_axis[0] + z.imag * principal_axis[1]
    proj_quad = -z.real * principal_axis[1] + z.imag * principal_axis[0]

    # Align principal polarity using carrier mean if AM-like DC carrier exists
    if np.mean(proj_main) < 0 and abs(np.mean(proj_main)) > 0.1:
        proj_main = -proj_main

    env = np.abs(z)
    env_centered = env - np.mean(env)
    dphi = np.concatenate([[0.0], np.angle(z[1:] * np.conj(z[:-1]))])

    # Average per OSR=4 block cleanly to 24 kHz + temporal +/-1 frame context
    def blk(arr: np.ndarray) -> np.ndarray:
        return arr.reshape(n_frames, OSR).mean(axis=1)

    b_env = blk(env_centered)
    b_main = blk(proj_main - np.mean(proj_main))
    b_quad = blk(proj_quad - np.mean(proj_quad))
    b_dphi = blk(dphi)

    # First-order temporal derivatives capture FM edges & impulse jumps
    d_env = np.gradient(b_env)
    d_main = np.gradient(b_main)
    d_dphi = np.gradient(b_dphi)

    feats = np.stack([b_env, b_main, b_quad, b_dphi, d_env, d_main, d_dphi], axis=1).astype(np.float32)
    if link_id_onehot is not None:
        onehot_tile = np.broadcast_to(link_id_onehot.astype(np.float32), (n_frames, len(link_id_onehot)))
        feats = np.concatenate([feats, onehot_tile], axis=1)
    return feats


class FastMLReceiver:
    """Two-stage fast scikit-learn RF baseline: blind link classifier + shared MLP demodulator."""

    def __init__(self, hidden_layers: tuple[int, ...] = (48, 24), max_samples_per_clip: int = 16000):
        self.max_samples_per_clip = max_samples_per_clip
        self.classifier = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=1000, tol=1e-3, random_state=42)),
            ]
        )
        self.demodulator = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "reg",
                    MLPRegressor(
                        hidden_layer_sizes=hidden_layers,
                        activation="tanh",
                        max_iter=150,
                        early_stopping=True,
                        tol=1e-3,
                        random_state=42,
                    ),
                ),
            ]
        )
        # Fallback fast ridge linear head per link for instant sanity checks
        self.linear_heads: dict[str, Pipeline] = {}

    def fit(self, train_records: list[dict]) -> dict[str, float]:
        t0 = time.perf_counter()
        X_cls = np.stack([extract_clip_rf_signature(r["iq"]) for r in train_records], axis=0)
        y_cls = np.array([LINK_TO_ID[r["link_name"]] for r in train_records], dtype=np.int64)
        self.classifier.fit(X_cls, y_cls)

        X_frames, y_frames = [], []
        n_links = len(LINK_TO_ID)
        for rec in train_records:
            onehot = np.eye(n_links, dtype=np.float32)[LINK_TO_ID[rec["link_name"]]]
            feats = extract_frame_features(rec["iq"], link_id_onehot=onehot)
            clean = rec["clean"][: len(feats)]
            step = max(1, len(feats) // self.max_samples_per_clip)
            X_frames.append(feats[::step])
            y_frames.append(clean[::step])

        X_all = np.concatenate(X_frames, axis=0)
        y_all = np.concatenate(y_frames, axis=0)
        self.demodulator.fit(X_all, y_all)

        # Also train lightweight link-conditioned Ridge regressors for ultra-low-latency CPU inference
        for lid, lname in ID_TO_LINK.items():
            mask = np.concatenate(
                [
                    np.full(len(X_frames[i]), train_records[i]["link_name"] == lname, dtype=bool)
                    for i in range(len(train_records))
                ]
            )
            pipe = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=1.0))])
            pipe.fit(X_all[mask, :7], y_all[mask])
            self.linear_heads[lname] = pipe

        train_sec = time.perf_counter() - t0
        cls_acc = float(np.mean(self.classifier.predict(X_cls) == y_cls))
        return {"train_seconds": train_sec, "train_link_acc": cls_acc}

    def predict(self, iq_2ch: np.ndarray, oracle_link: str | None = None) -> tuple[np.ndarray, str, float]:
        """Blindly classify RF link and demodulate IQ -> 24 kHz audio."""
        t0 = time.perf_counter()
        probs = self.classifier.predict_proba(extract_clip_rf_signature(iq_2ch)[None, :])[0]
        pred_link = oracle_link or ID_TO_LINK[int(np.argmax(probs))]
        if oracle_link is not None:
            probs = np.eye(len(LINK_TO_ID), dtype=np.float32)[LINK_TO_ID[oracle_link]]

        feats = extract_frame_features(iq_2ch, link_id_onehot=probs)
        raw = self.demodulator.predict(feats).astype(np.float32)
        out = lowpass_audio(raw, 4500.0, sr=AUDIO_SR)
        peak = float(np.max(np.abs(out)))
        if peak > 1e-8:
            out = (out / peak) * 0.85
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return out.astype(np.float32), pred_link, latency_ms
