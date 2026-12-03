"""Dataset split builder and paired I/Q + clean audio generator."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import numpy as np
import soundfile as sf

from .links import AUDIO_SR, LINK_NAMES, sample_link_params, synthesize_link_iq

DEFAULT_CORPUS_ROOT = Path("/Users/assabasova/speech-modulation-asr")
DEFAULT_MANIFEST = DEFAULT_CORPUS_ROOT / "data/master/master_manifest.json"


def load_corpus_clips(manifest_path: Path, corpus_root: Path | None = None) -> list[dict]:
    """Load utterance entries from master_manifest.json with resolved audio paths."""
    root = corpus_root or manifest_path.parent.parent.parent
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    clips = raw["clips"] if isinstance(raw, dict) and "clips" in raw else raw
    resolved = []
    for item in clips:
        entry = dict(item)
        clean_rel = entry.get("clean_path", entry.get("path"))
        clean_abs = Path(clean_rel)
        if not clean_abs.is_absolute():
            clean_abs = root / clean_abs
        entry["resolved_clean_path"] = str(clean_abs)
        resolved.append(entry)
    return resolved


def make_speaker_disjoint_splits(clips: list[dict]) -> dict[str, list[dict]]:
    """Deterministically partition LibriSpeech speakers and FLEURS utterances into train/val/test."""
    libri_speakers = sorted({str(c["speaker_id"]) for c in clips if c.get("speaker_id") is not None})
    # 10 LibriSpeech speakers: 7 train, 1 val, 2 test
    val_speakers = set(libri_speakers[7:8])
    test_speakers = set(libri_speakers[8:10])

    fleurs = [c for c in clips if c.get("speaker_id") is None]
    fleurs_val = {c["id"] for c in fleurs[11:13]}
    fleurs_test = {c["id"] for c in fleurs[13:15]}

    splits: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for c in clips:
        spk = c.get("speaker_id")
        cid = c["id"]
        if (spk is not None and str(spk) in test_speakers) or cid in fleurs_test:
            splits["test"].append(c)
        elif (spk is not None and str(spk) in val_speakers) or cid in fleurs_val:
            splits["val"].append(c)
        else:
            splits["train"].append(c)
    return splits


def generate_split_records(
    clips: list[dict],
    seed: int = 42,
    hard_mode: bool = False,
    links: tuple[str, ...] = LINK_NAMES,
    repeats: int = 1,
) -> list[dict]:
    """Synthesize in-memory paired `(iq_2ch, clean_24k, link_name, params)` records."""
    rng = np.random.default_rng(seed)
    records: list[dict] = []
    for rep in range(repeats):
        for clip in clips:
            clean, sr = sf.read(clip["resolved_clean_path"], dtype="float32")
            if sr != AUDIO_SR:
                raise ValueError(f"Expected {AUDIO_SR} Hz audio, got {sr} Hz for {clip['resolved_clean_path']}")
            if clean.ndim != 1:
                raise ValueError(f"Expected mono audio, got {clean.shape}")
            for link_name in links:
                params = sample_link_params(link_name, rng, hard_mode=hard_mode)
                iq_2ch, target = synthesize_link_iq(clean, params, rng)
                records.append(
                    {
                        "id": clip["id"],
                        "repeat": rep,
                        "text": clip.get("text", ""),
                        "speaker_id": clip.get("speaker_id"),
                        "link_name": link_name,
                        "params": asdict(params),
                        "iq": iq_2ch,
                        "clean": target,
                    }
                )
    return records


def export_dataset(
    manifest_path: Path,
    corpus_root: Path,
    out_dir: Path,
    write_npz: bool = False,
    seed: int = 42,
) -> dict[str, int]:
    """Write `splits.json` and optionally `.npz` shards for offline/Colab GPU training."""
    out_dir.mkdir(parents=True, exist_ok=True)
    clips = load_corpus_clips(manifest_path, corpus_root=corpus_root)
    splits = make_speaker_disjoint_splits(clips)

    split_meta = {
        split_name: [
            {
                "id": c["id"],
                "speaker_id": c.get("speaker_id"),
                "source": c.get("source"),
                "text": c.get("text", ""),
                "clean_path": c["resolved_clean_path"],
            }
            for c in items
        ]
        for split_name, items in splits.items()
    }
    (out_dir / "splits.json").write_text(json.dumps(split_meta, indent=2), encoding="utf-8")

    counts = {k: len(v) for k, v in splits.items()}
    if write_npz:
        for idx, (split_name, items) in enumerate(splits.items()):
            split_dir = out_dir / split_name
            split_dir.mkdir(parents=True, exist_ok=True)
            recs = generate_split_records(items, seed=seed + idx * 100)
            manifest_rows = []
            for r in recs:
                fname = f"{r['id']}__{r['link_name']}.npz"
                np.savez_compressed(
                    split_dir / fname,
                    iq=r["iq"].astype(np.float16),
                    clean=r["clean"].astype(np.float16),
                    link_name=r["link_name"],
                )
                manifest_rows.append(
                    {
                        "file": fname,
                        "id": r["id"],
                        "link_name": r["link_name"],
                        "params": r["params"],
                    }
                )
            (split_dir / "index.json").write_text(json.dumps(manifest_rows, indent=2), encoding="utf-8")
            print(f"Exported {len(recs)} paired IQ/audio shards -> {split_dir}")
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Build speaker-disjoint splits & RF I/Q shards.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--corpus-root", type=Path, default=DEFAULT_CORPUS_ROOT)
    parser.add_argument("--out-dir", type=Path, default=Path("data/rf_dataset"))
    parser.add_argument("--write-npz", action="store_true", help="Also write compressed float16 .npz IQ shards.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    counts = export_dataset(
        manifest_path=args.manifest,
        corpus_root=args.corpus_root,
        out_dir=args.out_dir,
        write_npz=args.write_npz,
        seed=args.seed,
    )
    print(f"Saved split manifest to {args.out_dir / 'splits.json'} -> clip counts: {counts}")


if __name__ == "__main__":
    main()
