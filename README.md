# RF Neural Receiver — 6-Link Physics-Informed Speech Recovery

Trainable complex I/Q **RF Neural Receiver (`RFNeuralRx`)** and **blind modulation classifier** benchmarked against classical DSP demodulators across the 6 Emona speech modulation links from [`speech-modulation-asr`](https://github.com/lily1c/speech-modulation-asr):

1. `am_normal` — Standard AM (`m ∈ [0.55, 0.85]`) + carrier phase/CFO/AWGN
2. `am_overmod` — Overmodulated AM (`m ∈ [1.20, 1.55]`) exhibiting carrier pinch-off
3. `dsbsc_phase` — DSB-SC with uncalibrated LO phase offset (`Δφ ∈ [35°, 78°]`) + CFO
4. `fm_nbfm` — Narrowband FM (`Δf ∈ [3.0, 5.5] kHz`) near FM threshold
5. `fsk_bfsk` — 24 kbps 4-bit μ-law orthogonal BFSK at `96 kHz` complex baseband
6. `psk_bpsk` — 24 kbps 4-bit μ-law BPSK with carrier phase drift & cliff noise

---

## Why This Pipeline?
- **`NVlabs/neural_rx` pretrained weights** expect 5G NR OFDM PUSCH grids — incompatible with continuous AM/DSB-SC/FM waveforms.
- **NVIDIA Aerial (ACAR)** requires Linux + NVIDIA GPUs and will not run natively on macOS.
- **This repo** bridges the gap:
  1. **Unified 6-Link Complex Baseband Simulator (`src/rf_rx/links.py`)**: Synthesizes paired `(I, Q)` streams at `96 kHz` (`OSR = 4`) aligned to `24 kHz` clean speech across speaker-disjoint splits.
  2. **Instant Local Baseline (`src/rf_rx/sklearn_baseline.py`)**: Zero-PyTorch IQ-feature MLP + blind classifier runnable locally in seconds on macOS CPU.
  3. **End-to-End PyTorch `RFNeuralRx` (`src/rf_rx/neural_receiver.py`)**: Dilated WaveNet-style complex-I/Q TCN (~140k params) with Multi-Resolution STFT + L1 loss + blind modulation head + **ONNX export** for fast CPU/Mac inference.
  4. **Classical DSP vs. Neural Benchmark (`src/rf_rx/benchmark.py`)**: Side-by-side STOI, normalized SNR (dB), blind link classification accuracy, and wall-clock latency (`ms/clip`).

---

## 3-Hour Midnight Sprint Workflow

### Step 1 — Run Locally on Mac Right Now (CPU, Zero Extra Downloads)
Reuse your existing `speech-modulation-asr/.venv` (which already includes `numpy`, `scipy`, `soundfile`, `pystoi`, `scikit-learn`, `onnxruntime`, `matplotlib`):

```bash
cd /Users/assabasova/.gemini/antigravity/scratch/rf-neural-receiver
PYTHONPATH=src /Users/assabasova/speech-modulation-asr/.venv/bin/python -m unittest discover -s tests -v
PYTHONPATH=src /Users/assabasova/speech-modulation-asr/.venv/bin/python -m rf_rx.data_gen
PYTHONPATH=src /Users/assabasova/speech-modulation-asr/.venv/bin/python -m rf_rx.benchmark
```

### Step 2 — Create Empty GitHub Repo & Push Both Repos
1. Create an empty GitHub repository named `rf-neural-receiver` at `https://github.com/new` (do not initialize with README).
2. Push this local repo:
   ```bash
   cd /Users/assabasova/.gemini/antigravity/scratch/rf-neural-receiver
   git branch -M main
   git remote add origin https://github.com/<your-username>/rf-neural-receiver.git
   git push -u origin main
   ```

### Step 3 — Train `RFNeuralRx` on Free Instant Cloud GPU (Google Colab / Kaggle)
In Google Colab (`Runtime -> Change runtime type -> T4 GPU`) or Kaggle (`Accelerator -> GPU T4`):

```bash
!git clone https://github.com/<your-username>/rf-neural-receiver.git
!git clone https://github.com/lily1c/speech-modulation-asr.git
%cd rf-neural-receiver
!bash scripts/run_cloud_train.sh ../speech-modulation-asr
```

This trains the PyTorch `RFNeuralRx` model (~25 epochs in a few minutes on T4), exports `outputs/torch_rx/rf_neural_rx.onnx`, and runs `benchmark.py` comparing **Classical DSP** vs **IQ-Feature MLP** vs **`RFNeuralRx (ONNX)`**. Download `outputs/torch_rx/rf_neural_rx.onnx` back to your Mac and run local inference with `onnxruntime`!
