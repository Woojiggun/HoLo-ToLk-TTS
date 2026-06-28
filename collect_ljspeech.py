"""collect_ljspeech.py — LJSpeech (single-speaker, public-domain) collector for TTS.

TTS data needs are DIFFERENT from STT:
- STT stored 8kHz mu-law BYTES (the audio was HSL-encoded as the model INPUT).
- TTS audio is the OUTPUT TARGET (mel), and the model INPUT is TEXT (HSL, no lens).
  So we store decent-quality audio (22.05 kHz mono, FLAC = lossless, ~half size) + text,
  and compute mel on-the-fly in training (mel config stays flexible / vocoder-matchable).

Output: {"text": str, "audio_flac_b64": str, "sr": int, "n_samples": int} per row,
stream-written to ljspeech_{train,heldout}.jsonl.zst (constant memory).

License: LJSpeech is Public Domain (PD) — permissive, redistributable.
Run a 3-sample probe FIRST to verify the HF source/columns before the full ~2.6 GB pull:
    python collect_ljspeech.py --probe
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os

import numpy as np

# Generic, relative default. Override with --out <dir> or the HOLO_DATA env var.
DEFAULT_OUT = os.environ.get("HOLO_DATA", os.path.join(".", "data", "ljspeech"))
# LJSpeech HF (id, split) candidates — verified 2026-06-24: MikhailT/lj-speech split=full streams
# (genuine LJSpeech: 22050 Hz, columns file/spoken_text/normalized_text/audio, PD). Override with --hf-id.
HF_CANDIDATES = [("MikhailT/lj-speech", "full"), ("lj_speech", "train"), ("keithito/lj_speech", "train")]


def _to_mono(arr: np.ndarray) -> np.ndarray:
    return arr.mean(axis=1) if arr.ndim == 2 else arr


def _pick_text(rec: dict) -> str:
    for k in ("normalized_text", "text", "transcription", "sentence"):
        v = rec.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return ""


def _resolve_dataset(hf_id: str | None, streaming: bool):
    from datasets import load_dataset

    cands = [(hf_id, "full"), (hf_id, "train")] if hf_id else HF_CANDIDATES
    last = None
    for cid, split in cands:
        try:
            ds = load_dataset(cid, split=split, streaming=streaming)
            print(f"[ljspeech] resolved id={cid!r} split={split!r} streaming={streaming}")
            return ds, cid
        except Exception as e:
            last = e
            print(f"[ljspeech] id={cid!r} split={split!r} failed: {type(e).__name__}: {str(e)[:120]}")
    raise SystemExit(f"could not resolve LJSpeech from {cands}: {last}")


def probe(args) -> None:
    ds, cid = _resolve_dataset(args.hf_id, streaming=True)
    print(f"[probe] iterating 3 rows of {cid} ...")
    for i, rec in enumerate(ds):
        if i >= 3:
            break
        keys = list(rec.keys())
        aud = rec.get("audio", {})
        sr = aud.get("sampling_rate") if isinstance(aud, dict) else None
        arr = aud.get("array") if isinstance(aud, dict) else None
        n = len(arr) if arr is not None else None
        print(f"  row{i}: keys={keys}")
        print(f"         text={_pick_text(rec)[:80]!r}")
        print(f"         audio: sr={sr} n_samples={n} dur={(n/sr if (n and sr) else 0):.2f}s")
    print("[probe] OK — columns look usable" if i else "[probe] no rows")


def collect(args) -> None:
    import soundfile as sf
    import zstandard as zstd
    try:
        import librosa
    except Exception:
        librosa = None

    os.makedirs(args.out, exist_ok=True)
    ds, cid = _resolve_dataset(args.hf_id, streaming=True)

    train_path = os.path.join(args.out, "ljspeech_train.jsonl.zst")
    held_path = os.path.join(args.out, "ljspeech_heldout.jsonl.zst")
    ftr, fhe = open(train_path, "wb"), open(held_path, "wb")
    wtr = zstd.ZstdCompressor(level=10).stream_writer(ftr)   # SEPARATE compressors per stream — a shared
    whe = zstd.ZstdCompressor(level=10).stream_writer(fhe)   # one corrupts interleaved writes (frame state collides)

    n_tr = n_he = 0
    kept = skipped = 0
    for i, rec in enumerate(ds):
        if args.limit and i >= args.limit:
            break
        text = _pick_text(rec)
        aud = rec.get("audio", {})
        arr = aud.get("array") if isinstance(aud, dict) else None
        sr = aud.get("sampling_rate") if isinstance(aud, dict) else None
        if not text or arr is None or not sr:
            skipped += 1
            continue
        y = _to_mono(np.asarray(arr, dtype=np.float32))
        if args.sr and sr != args.sr:
            if librosa is None:
                raise SystemExit("librosa needed to resample; pip install librosa or pass --sr 0 to keep native")
            y = librosa.resample(y, orig_sr=sr, target_sr=args.sr)
            sr = args.sr
        buf = io.BytesIO()
        sf.write(buf, y, sr, format="FLAC", subtype="PCM_16")
        row = json.dumps({
            "text": text,
            "audio_flac_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
            "sr": int(sr),
            "n_samples": int(len(y)),
        }, ensure_ascii=False) + "\n"
        # single speaker -> hold out every Kth clip for val (deterministic, ~args.heldout total)
        is_held = (args.heldout > 0) and (i % max(1, args.held_every) == 0) and (n_he < args.heldout)
        if is_held:
            whe.write(row.encode("utf-8")); n_he += 1
        else:
            wtr.write(row.encode("utf-8")); n_tr += 1
        kept += 1
        if kept % 500 == 0:
            print(f"  ... {kept} kept (train {n_tr} / held {n_he})", flush=True)

    for w, f in ((wtr, ftr), (whe, fhe)):
        w.close(); f.close()
    for path in (train_path, held_path):                    # self-verify both files decode (guards corruption)
        with open(path, "rb") as fh, zstd.ZstdDecompressor().stream_reader(fh) as r:
            ln = io.TextIOWrapper(r, encoding="utf-8").readline()
        assert ln and json.loads(ln).get("text"), f"verify FAILED: {path}"
    print(f"[ljspeech] done + verified: train {n_tr} / heldout {n_he} (skipped {skipped}), sr={args.sr or 'native'}")
    print(f"  {train_path}\n  {held_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--hf-id", default=None, help="force a HF dataset id (else try candidates)")
    ap.add_argument("--sr", type=int, default=22050, help="target sample rate; 0 = keep native")
    ap.add_argument("--heldout", type=int, default=256, help="how many clips to hold out for val")
    ap.add_argument("--held-every", type=int, default=50, help="hold out every Kth clip (single speaker)")
    ap.add_argument("--limit", type=int, default=0, help="cap rows (for testing)")
    ap.add_argument("--probe", action="store_true", help="load 3 rows and print schema, then exit")
    args = ap.parse_args()
    if args.probe:
        probe(args)
    else:
        collect(args)


if __name__ == "__main__":
    main()
