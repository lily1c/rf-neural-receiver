"""Benchmark Classical DSP vs. Fast ML Baseline vs. ONNX Neural Receiver across 6 links."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .classical_demod import demodulate_classical
from .data_gen import (
    DEFAULT_CORPUS_ROOT,
    DEFAULT_MANIFEST,
    generate_split_records,
    load_corpus_clips,
    make_speaker_disjoint_splits,
)
from .links import AUDIO_SR, LINK_NAMES
from .metrics import score_utterance
from .neural_receiver import OnnxNeuralReceiver
from .sklearn_baseline import FastMLReceiver


def evaluate_model(records: list[dict], receiver_name: str, predict_fn) -> tuple[list[dict], float | None]:
    """Evaluate any receiver callable `(iq, link_name) -> (audio, pred_link, latency_ms)`."""
    per_clip: list[dict] = []
    cls_hits = []
    for rec in records:
        est, pred_link, lat_ms = predict_fn(rec["iq"], rec["link_name"])
        m = score_utterance(rec["clean"], est, sr=AUDIO_SR)
        hit = None if pred_link is None else (pred_link == rec["link_name"])
        if hit is not None:
            cls_hits.append(float(hit))
        per_clip.append(
            {
                "receiver": receiver_name,
                "id": rec["id"],
                "link_name": rec["link_name"],
                "snr_db": m["snr_db"],
                "stoi": m["stoi"],
                "latency_ms": lat_ms,
                "pred_link": pred_link or rec["link_name"],
                "cls_correct": hit,
            }
        )
    cls_acc = float(np.mean(cls_hits)) if cls_hits else None
    return per_clip, cls_acc


def summarize_results(rows: list[dict]) -> list[dict]:
    """Aggregate per-link, per-receiver summary statistics cleanly."""
    summary: list[dict] = []
    receivers = []
    for r in rows:
        if r["receiver"] not in receivers:
            receivers.append(r["receiver"])

    for recv in receivers:
        for lname in LINK_NAMES:
            sub = [r for r in rows if r["receiver"] == recv and r["link_name"] == lname]
            if not sub:
                continue
            cls_vals = [r["cls_correct"] for r in sub if r["cls_correct"] is not None]
            summary.append(
                {
                    "receiver": recv,
                    "link_name": lname,
                    "n_clips": len(sub),
                    "mean_stoi": round(float(np.mean([r["stoi"] for r in sub])), 4),
                    "mean_snr_db": round(float(np.mean([r["snr_db"] for r in sub])), 2),
                    "mean_latency_ms": round(float(np.mean([r["latency_ms"] for r in sub])), 2),
                    "link_cls_acc": round(float(np.mean(cls_vals)), 3) if cls_vals else None,
                }
            )
    return summary


def plot_comparison(summary: list[dict], out_png: Path) -> None:
    receivers = []
    for row in summary:
        if row["receiver"] not in receivers:
            receivers.append(row["receiver"])

    x = np.arange(len(LINK_NAMES))
    width = 0.8 / max(1, len(receivers))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)

    for idx, recv in enumerate(receivers):
        lookup = {r["link_name"]: r for r in summary if r["receiver"] == recv}
        stois = [lookup[l]["mean_stoi"] for l in LINK_NAMES]
        lats = [lookup[l]["mean_latency_ms"] for l in LINK_NAMES]
        offset = (idx - (len(receivers) - 1) / 2.0) * width
        axes[0].bar(x + offset, stois, width=width, label=recv)
        axes[1].bar(x + offset, lats, width=width, label=recv)

    axes[0].set_title("Held-Out Test Intelligibility (STOI)")
    axes[0].set_ylabel("Mean STOI")
    axes[0].set_ylim(0.0, 1.05)
    axes[0].set_xticks(x, LINK_NAMES, rotation=20)
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend()

    axes[1].set_title("Demodulation Wall-Clock Latency (ms / clip)")
    axes[1].set_ylabel("Latency (ms)")
    axes[1].set_xticks(x, LINK_NAMES, rotation=20)
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend()

    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark classical DSP vs neural receivers.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--corpus-root", type=Path, default=DEFAULT_CORPUS_ROOT)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/benchmark"))
    parser.add_argument("--onnx-path", type=Path, default=None, help="Optional trained ONNX RFNeuralRx path.")
    parser.add_argument("--skip-mlp", action="store_true", help="Skip sklearn MLP baseline.")
    parser.add_argument("--hard-mode", action="store_true", help="Use lower SNR RF test conditions.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    clips = load_corpus_clips(args.manifest, corpus_root=args.corpus_root)
    splits = make_speaker_disjoint_splits(clips)

    print(f"Generating held-out test set ({len(splits['test'])} clips x 6 links = {len(splits['test'])*6} captures)...")
    test_records = generate_split_records(splits["test"], seed=args.seed + 200, hard_mode=args.hard_mode)

    all_rows: list[dict] = []
    rows_dsp, _ = evaluate_model(
        test_records,
        "Classical DSP",
        lambda iq, lname: (*[demodulate_classical(iq, lname)[0], None, demodulate_classical(iq, lname)[1]],),
    )
    all_rows.extend(rows_dsp)

    if not args.skip_mlp:
        print(f"Generating training set ({len(splits['train'])} clips x 6 links) and fitting FastMLReceiver...")
        train_records = generate_split_records(splits["train"], seed=args.seed, hard_mode=args.hard_mode)
        mlp = FastMLReceiver()
        fit_stats = mlp.fit(train_records)
        print(f"FastMLReceiver fit in {fit_stats['train_seconds']:.2f}s (train link cls acc={fit_stats['train_link_acc']:.3f})")
        rows_mlp, mlp_acc = evaluate_model(
            test_records,
            "IQ-Feature MLP (Blind)",
            lambda iq, _lname: mlp.predict(iq),
        )
        print(f"Held-out blind modulation classification accuracy (FastMLReceiver): {mlp_acc:.3f}")
        all_rows.extend(rows_mlp)

    if args.onnx_path and args.onnx_path.exists():
        print(f"Running ONNXRuntime benchmark using {args.onnx_path}...")
        onnx_rx = OnnxNeuralReceiver(args.onnx_path)
        rows_onnx, onnx_acc = evaluate_model(
            test_records,
            "RFNeuralRx (ONNX)",
            lambda iq, _lname: onnx_rx.predict(iq),
        )
        print(f"Held-out blind modulation classification accuracy (RFNeuralRx ONNX): {onnx_acc:.3f}")
        all_rows.extend(rows_onnx)

    summary = summarize_results(all_rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    csv_path = args.out_dir / "summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)

    plot_comparison(summary, args.out_dir / "benchmark_comparison.png")

    print("\n=== Benchmark Summary (Held-Out Test Split) ===")
    for row in summary:
        cls_str = f" | link_acc={row['link_cls_acc']:.3f}" if row["link_cls_acc"] is not None else ""
        print(
            f"{row['receiver']:24s} | {row['link_name']:12s} | STOI={row['mean_stoi']:.4f} "
            f"| SNR={row['mean_snr_db']:5.2f} dB | {row['mean_latency_ms']:6.2f} ms{cls_str}"
        )


if __name__ == "__main__":
    main()
