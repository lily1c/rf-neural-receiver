"""End-to-end training script for `RFNeuralRx` (Mac MPS / CPU / CUDA)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
import numpy as np

from .data_gen import (
    DEFAULT_CORPUS_ROOT,
    DEFAULT_MANIFEST,
    load_corpus_clips,
    make_speaker_disjoint_splits,
)
from .links import AUDIO_SR, LINK_NAMES, LINK_TO_ID, OSR, sample_link_params, synthesize_link_iq
from .metrics import score_utterance
from .neural_receiver import MultiResolutionSTFTLoss, RFNeuralRx, export_to_onnx, require_torch


def select_device(requested: str | None = None):
    import torch

    if requested:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main() -> None:
    require_torch()
    import torch
    import torch.nn.functional as F
    import soundfile as sf

    parser = argparse.ArgumentParser(description="Train RFNeuralRx on 6 Emona speech links.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--corpus-root", type=Path, default=DEFAULT_CORPUS_ROOT)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/torch_rx"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--window-sec", type=float, default=1.0)
    parser.add_argument("--channels", type=int, default=48)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = select_device(args.device)
    print(f"Training RFNeuralRx on device={device} (channels={args.channels})")

    clips = load_corpus_clips(args.manifest, corpus_root=args.corpus_root)
    splits = make_speaker_disjoint_splits(clips)

    train_audio = [sf.read(c["resolved_clean_path"], dtype="float32")[0] for c in splits["train"]]
    val_audio = [sf.read(c["resolved_clean_path"], dtype="float32")[0] for c in splits["val"]]

    win_audio = int(args.window_sec * AUDIO_SR)
    win_audio = (win_audio // OSR) * OSR

    model = RFNeuralRx(channels=args.channels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    stft_loss_fn = MultiResolutionSTFTLoss().to(device)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.out_dir / "rf_neural_rx.pt"
    best_val_stoi = -1.0
    history = []

    steps_per_epoch = max(12, len(train_audio) * len(LINK_NAMES) // args.batch_size)
    for epoch in range(1, args.epochs + 1):
        model.train()
        t_ep = time.perf_counter()
        ep_loss = 0.0
        for _ in range(steps_per_epoch):
            batch_iq, batch_clean, batch_lbl = [], [], []
            for _ in range(args.batch_size):
                wav = train_audio[int(rng.integers(0, len(train_audio)))]
                if len(wav) > win_audio:
                    start = int(rng.integers(0, len(wav) - win_audio))
                    seg = wav[start : start + win_audio]
                else:
                    seg = np.pad(wav, (0, win_audio - len(wav)))
                lname = LINK_NAMES[int(rng.integers(0, len(LINK_NAMES)))]
                iq_2ch, target = synthesize_link_iq(seg, sample_link_params(lname, rng), rng)
                batch_iq.append(iq_2ch)
                batch_clean.append(target)
                batch_lbl.append(LINK_TO_ID[lname])

            iq_t = torch.from_numpy(np.stack(batch_iq)).to(device)
            clean_t = torch.from_numpy(np.stack(batch_clean)).to(device)
            lbl_t = torch.tensor(batch_lbl, dtype=torch.long, device=device)

            optimizer.zero_grad()
            audio_hat, link_logits = model(iq_t)
            loss_wave = stft_loss_fn(audio_hat, clean_t)
            loss_cls = F.cross_entropy(link_logits, lbl_t)
            loss = loss_wave + 0.2 * loss_cls
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            ep_loss += float(loss.item())

        scheduler.step()

        # Quick validation on held-out speaker split
        model.eval()
        val_stois, val_accs = [], []
        val_rng = np.random.default_rng(args.seed + 999)
        with torch.no_grad():
            for wav in val_audio:
                for lname in LINK_NAMES:
                    iq_2ch, target = synthesize_link_iq(wav, sample_link_params(lname, val_rng), val_rng)
                    iq_t = torch.from_numpy(iq_2ch[None, :, :]).to(device)
                    audio_hat, logits = model(iq_t)
                    est = audio_hat[0].cpu().numpy()
                    scores = score_utterance(target, est, sr=AUDIO_SR)
                    val_stois.append(scores["stoi"])
                    val_accs.append(int(torch.argmax(logits[0]).item()) == LINK_TO_ID[lname])

        mean_stoi = float(np.mean(val_stois))
        mean_acc = float(np.mean(val_accs))
        elapsed = time.perf_counter() - t_ep
        row = {
            "epoch": epoch,
            "train_loss": round(ep_loss / steps_per_epoch, 4),
            "val_stoi": round(mean_stoi, 4),
            "val_link_acc": round(mean_acc, 4),
            "sec": round(elapsed, 2),
        }
        history.append(row)
        print(f"Epoch {epoch:02d}/{args.epochs} | loss={row['train_loss']:.4f} | val_STOI={mean_stoi:.4f} | cls_acc={mean_acc:.3f} | {elapsed:.1f}s")

        if mean_stoi > best_val_stoi:
            best_val_stoi = mean_stoi
            torch.save({"state_dict": model.state_dict(), "channels": args.channels, "val_stoi": best_val_stoi}, ckpt_path)

    onnx_path = export_to_onnx(ckpt_path, args.out_dir / "rf_neural_rx.onnx")
    (args.out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Saved best checkpoint ({ckpt_path}) and ONNX graph ({onnx_path}) with best val STOI={best_val_stoi:.4f}")


if __name__ == "__main__":
    main()
