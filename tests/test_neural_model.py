"""Unit tests for sklearn fast ML baseline and PyTorch RFNeuralRx (if installed)."""

from __future__ import annotations

import unittest
import numpy as np

from rf_rx.links import AUDIO_SR, LINK_NAMES, OSR, sample_link_params, synthesize_link_iq
from rf_rx.sklearn_baseline import FastMLReceiver

try:
    import torch
    from rf_rx.neural_receiver import MultiResolutionSTFTLoss, RFNeuralRx

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class TestModels(unittest.TestCase):
    def test_fast_ml_receiver_end_to_end(self) -> None:
        rng = np.random.default_rng(99)
        t = np.arange(AUDIO_SR // 2, dtype=np.float32) / AUDIO_SR
        wav = (0.7 * np.sin(2.0 * np.pi * 320.0 * t)).astype(np.float32)
        records = []
        for lname in LINK_NAMES:
            for _ in range(2):
                iq, clean = synthesize_link_iq(wav, sample_link_params(lname, rng), rng)
                records.append({"link_name": lname, "iq": iq, "clean": clean})

        model = FastMLReceiver(hidden_layers=(16, 8), max_samples_per_clip=500)
        stats = model.fit(records)
        self.assertGreater(stats["train_link_acc"], 0.5)

        out, pred_link, lat_ms = model.predict(records[0]["iq"])
        self.assertEqual(out.shape, records[0]["clean"].shape)
        self.assertIn(pred_link, LINK_NAMES)
        self.assertGreater(lat_ms, 0.0)

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed in current test environment")
    def test_torch_rf_neural_rx_forward(self) -> None:
        model = RFNeuralRx(channels=16)
        iq = torch.randn(2, 2, OSR * 4096)
        audio_hat, logits = model(iq)
        self.assertEqual(tuple(audio_hat.shape), (2, 4096))
        self.assertEqual(tuple(logits.shape), (2, len(LINK_NAMES)))

        loss_fn = MultiResolutionSTFTLoss()
        loss = loss_fn(audio_hat, torch.randn(2, 4096))
        self.assertTrue(torch.isfinite(loss))


if __name__ == "__main__":
    unittest.main()
