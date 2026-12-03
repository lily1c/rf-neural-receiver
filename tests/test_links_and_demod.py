"""Unit tests for the 6-link RF I/Q generator, classical demodulators, and metrics."""

from __future__ import annotations

import unittest
import numpy as np

from rf_rx.classical_demod import demodulate_classical
from rf_rx.links import (
    AUDIO_SR,
    LINK_NAMES,
    OSR,
    LinkParams,
    mulaw_decode_4bit,
    mulaw_encode_4bit,
    sample_link_params,
    synthesize_link_iq,
)
from rf_rx.metrics import score_utterance


class TestLinksAndDemod(unittest.TestCase):
    def setUp(self) -> None:
        t = np.arange(AUDIO_SR // 2, dtype=np.float32) / AUDIO_SR  # 0.5 s speech-like harmonic sum
        self.speech = (
            0.5 * np.sin(2.0 * np.pi * 220.0 * t)
            + 0.3 * np.sin(2.0 * np.pi * 540.0 * t)
            + 0.2 * np.sin(2.0 * np.pi * 1100.0 * t)
        ).astype(np.float32)

    def test_mulaw_roundtrip(self) -> None:
        x = np.linspace(-0.9, 0.9, 64, dtype=np.float32)
        bits = mulaw_encode_4bit(x)
        self.assertEqual(len(bits), 64 * 4)
        recon = mulaw_decode_4bit(bits)
        self.assertEqual(len(recon), 64)
        rmse = float(np.sqrt(np.mean((x - recon) ** 2)))
        self.assertLess(rmse, 0.09)
        self.assertLess(float(np.max(np.abs(x - recon))), 0.22)

    def test_all_six_links_shapes_and_classical_recovery(self) -> None:
        rng = np.random.default_rng(123)
        for lname in LINK_NAMES:
            params = sample_link_params(lname, rng)
            iq, clean = synthesize_link_iq(self.speech, params, rng)
            self.assertEqual(clean.shape, (len(self.speech),))
            self.assertEqual(iq.shape, (2, OSR * len(self.speech)))
            self.assertEqual(iq.dtype, np.float32)

            est, lat_ms = demodulate_classical(iq, lname)
            self.assertEqual(est.shape, clean.shape)
            self.assertGreater(lat_ms, 0.0)
            self.assertTrue(np.all(np.isfinite(est)))

            # Normal AM & FM should have clean positive correlation/SNR under nominal params
            if lname in ("am_normal", "fm_nbfm"):
                metrics = score_utterance(clean, est, sr=AUDIO_SR)
                self.assertGreater(metrics["snr_db"], 2.0)

    def test_dsbsc_phase_sensitivity_visible(self) -> None:
        rng = np.random.default_rng(7)
        iq_locked, clean = synthesize_link_iq(
            self.speech, LinkParams(link_name="dsbsc_phase", snr_db=22.0, phase_deg=0.0), rng
        )
        iq_quad, _ = synthesize_link_iq(
            self.speech, LinkParams(link_name="dsbsc_phase", snr_db=22.0, phase_deg=85.0), rng
        )
        est_locked, _ = demodulate_classical(iq_locked, "dsbsc_phase")
        est_quad, _ = demodulate_classical(iq_quad, "dsbsc_phase")
        snr_locked = score_utterance(clean, est_locked)["snr_db"]
        snr_quad = score_utterance(clean, est_quad)["snr_db"]
        self.assertGreater(snr_locked, snr_quad + 3.0)


if __name__ == "__main__":
    unittest.main()
