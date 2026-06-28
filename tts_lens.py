"""tts_lens.py — HSL-text-input TTS (AR transformer mel decoder) on LJSpeech.

Showcase: the INPUT is raw text bytes -> HSL (27D, NO lens — text is HSL's home: bytes ARE
symbols). 0-param, no vocab / tokenizer, multilingual. The acoustic model (text -> mel) and the
vocoder are standard. This is the OUTPUT-side mirror of the STT lens work:
  STT = audio-IN  (needs a spectral lens) ;  TTS = text-IN (HSL native) + audio-OUT.

Pipeline:
  text bytes -> HSL(27D) -> in_norm -> text encoder (Pre-LN transformer)
             -> AR mel decoder (prenet + causal self-attn + cross-attn to text) -> mel_pre
             -> postnet (conv residual) -> mel_post
  loss = L1(mel_pre) + L1(mel_post) + BCE(stop)
  vocoder (v1) = Griffin-Lim via librosa (rough, no model deps); later: pretrained HiFi-GAN @22kHz.
  eval  = heldout teacher-forced mel-L1; later: round-trip CER (text->TTS->audio->our STT->CER).

Data: ljspeech_{train,heldout}.jsonl.zst from collect_ljspeech.py: {text, audio_flac_b64, sr=22050}.
Import: hsl_embedding_zero only (frozen 0-param encoder); never import hsl_embedding.

NOTE (v1): AR alignment from scratch can be finicky. If attention fails to go monotonic on Colab,
add guided-attention loss or switch to the FastSpeech path (STT CTC forced-alignment -> durations).
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass

os.environ.setdefault("PYTHONUTF8", "1")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import zstandard as zstd

import hsl_embedding_zero as _hez

hsl = _hez.hsl

# Generic, relative default. Override with --data <dir> or the HOLO_DATA env var.
DEFAULT_DATA = os.environ.get("HOLO_DATA", os.path.join(".", "data", "ljspeech"))
SR = 22050
# mel config (standard 22 kHz, HiFi-GAN-compatible layout): ~86 fps
MEL = dict(n_fft=1024, hop=256, win=1024, n_mels=80, fmin=0, fmax=8000)
GO = 0.0                      # go-frame value fed to the decoder at t=0


def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def normalize_text(t: str) -> str:
    return " ".join(t.lower().replace("’", "'").split())


def text_to_bytes(t: str) -> list[int]:
    return list(normalize_text(t).encode("utf-8"))          # raw utf-8 bytes -> HSL (no tokenizer)


def load_rows(path: str) -> list[tuple[list[int], bytes, int]]:
    if not os.path.exists(path):
        return []
    out = []
    with open(path, "rb") as f, zstd.ZstdDecompressor().stream_reader(f) as r:
        for line in io.TextIOWrapper(r, encoding="utf-8", errors="replace"):
            if not line.strip():
                continue
            rec = json.loads(line)
            tb = text_to_bytes(rec.get("text", ""))
            ab = rec.get("audio_flac_b64")
            if tb and ab:
                out.append((tb, base64.b64decode(ab), int(rec.get("n_samples", 0))))
    return out


def _decode_flac(flac: bytes) -> np.ndarray:
    import soundfile as sf
    y, sr = sf.read(io.BytesIO(flac), dtype="float32")
    if y.ndim == 2:
        y = y.mean(1)
    return y


def mel_frames(n_samples: int) -> int:
    return 1 + n_samples // MEL["hop"]


# ───────────────────────── modules ─────────────────────────
def sinusoidal_pe(T: int, dim: int, device, dtype=torch.float32) -> torch.Tensor:
    pos = torch.arange(T, device=device).float()[:, None]
    i = torch.arange(0, dim, 2, device=device).float()[None, :]
    ang = pos / (10000.0 ** (i / dim))
    pe = torch.zeros(T, dim, device=device)
    pe[:, 0::2] = torch.sin(ang); pe[:, 1::2] = torch.cos(ang)
    return pe.to(dtype)


class Prenet(nn.Module):
    """Tacotron prenet: 2x (Linear+ReLU+Dropout); dropout stays ON at inference (deliberate)."""
    def __init__(self, n_mels, dim, p=0.5):
        super().__init__()
        self.l1 = nn.Linear(n_mels, dim)
        self.l2 = nn.Linear(dim, dim)
        self.p = p

    def forward(self, x):
        x = F.dropout(F.relu(self.l1(x)), self.p, training=True)
        return F.dropout(F.relu(self.l2(x)), self.p, training=True)


class Postnet(nn.Module):
    """5x conv1d residual refinement of the predicted mel."""
    def __init__(self, n_mels, ch=512, k=5):
        super().__init__()
        pad = k // 2
        layers, c_in = [], n_mels
        for i in range(5):
            c_out = n_mels if i == 4 else ch
            layers.append(nn.Conv1d(c_in, c_out, k, padding=pad))
            if i < 4:
                layers.append(nn.BatchNorm1d(c_out)); layers.append(nn.Tanh()); layers.append(nn.Dropout(0.1))
            c_in = c_out
        self.net = nn.Sequential(*layers)

    def forward(self, mel):                                  # mel: [B, T, n_mels]
        return self.net(mel.transpose(1, 2)).transpose(1, 2)


class TTSDecoderLayer(nn.Module):
    """Pre-LN decoder layer that RETURNS the cross-attention weights (for guided-attention loss)."""
    def __init__(self, dim, heads, ff, dropout):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm3 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff, dim))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mem, causal, x_pad, mem_pad):
        h = self.norm1(x)
        a, _ = self.self_attn(h, h, h, attn_mask=causal, key_padding_mask=x_pad, need_weights=False)
        x = x + self.drop(a)
        h = self.norm2(x)
        a, w = self.cross_attn(h, mem, mem, key_padding_mask=mem_pad, need_weights=True, average_attn_weights=True)
        x = x + self.drop(a)
        x = x + self.ff(self.norm3(x))
        return x, w                                          # w: [B, T_dec, L_enc]


class TTSModel(nn.Module):
    def __init__(self, dim=384, enc_layers=4, dec_layers=4, heads=6, ff=1536, dropout=0.1, sr=SR):
        super().__init__()
        self.dim = dim
        self.n_mels = MEL["n_mels"]
        self.hsl = hsl.Embedding(momentum_phase=False)       # text = symbolic -> plain HSL (no velocity phasor)
        self.in_norm = nn.LayerNorm(27)
        self.text_proj = nn.Linear(27, dim)
        enc = nn.TransformerEncoderLayer(dim, heads, ff, dropout, batch_first=True, activation="gelu", norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, enc_layers)
        self.prenet = Prenet(self.n_mels, dim)
        self.dec_layers = nn.ModuleList([TTSDecoderLayer(dim, heads, ff, dropout) for _ in range(dec_layers)])
        self.mel_proj = nn.Linear(dim, self.n_mels)
        self.stop_proj = nn.Linear(dim, 1)
        self.postnet = Postnet(self.n_mels)
        import librosa                                        # jik876/HiFi-GAN-EXACT mel (slaney) so a pretrained HiFi-GAN vocodes the output
        basis = librosa.filters.mel(sr=sr, n_fft=MEL["n_fft"], n_mels=MEL["n_mels"], fmin=MEL["fmin"], fmax=MEL["fmax"])
        self.register_buffer("mel_basis", torch.from_numpy(basis).float())
        self.register_buffer("hann", torch.hann_window(MEL["win"]))

    def log_mel(self, wav: torch.Tensor) -> torch.Tensor:    # wav [B,N] -> [B,T,n_mels]  (HiFi-GAN-exact)
        n_fft, hop, win = MEL["n_fft"], MEL["hop"], MEL["win"]
        p = (n_fft - hop) // 2
        y = F.pad(wav.unsqueeze(1), (p, p), mode="reflect").squeeze(1)
        spec = torch.stft(y, n_fft, hop, win, self.hann.to(wav.device), center=False, return_complex=True).abs()
        mel = torch.matmul(self.mel_basis.to(wav.device), spec)            # [B, n_mels, T]
        return torch.log(torch.clamp(mel, min=1e-5)).transpose(1, 2)       # [B, T, n_mels]

    def encode_text(self, text_ids, text_pad):
        h = self.text_proj(self.in_norm(self.hsl(text_ids)))
        h = h + sinusoidal_pe(h.shape[1], self.dim, h.device, h.dtype)[None]
        return self.encoder(h, src_key_padding_mask=text_pad)

    def decode(self, mem, text_pad, mel_in, mel_pad):
        x = self.prenet(mel_in)
        x = x + sinusoidal_pe(x.shape[1], self.dim, x.device, x.dtype)[None]
        T = x.shape[1]
        causal = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
        attns = []
        for layer in self.dec_layers:
            x, w = layer(x, mem, causal, mel_pad, text_pad)
            attns.append(w)
        attn = torch.stack(attns).mean(0)                    # [B, T_dec, L_enc] cross-attn (avg over layers)
        mel_pre = self.mel_proj(x)
        stop = self.stop_proj(x).squeeze(-1)
        mel_post = mel_pre + self.postnet(mel_pre)
        return mel_pre, mel_post, stop, attn

    def forward(self, text_ids, text_pad, mel_in, mel_pad):
        mem = self.encode_text(text_ids, text_pad)
        return self.decode(mem, text_pad, mel_in, mel_pad)

    @torch.no_grad()
    def synthesize(self, text_ids, max_frames=1000, stop_thresh=0.5):
        """AR inference from a single text byte list -> mel [T, n_mels]."""
        self.eval()
        device = next(self.parameters()).device
        ids = torch.tensor(text_ids, dtype=torch.long, device=device)[None]
        text_pad = torch.zeros(1, ids.shape[1], dtype=torch.bool, device=device)
        mem = self.encode_text(ids, text_pad)
        frames = [torch.full((1, 1, self.n_mels), GO, device=device)]
        for _ in range(max_frames):
            mel_in = torch.cat(frames, dim=1)
            mel_pad = torch.zeros(1, mel_in.shape[1], dtype=torch.bool, device=device)
            mel_pre, mel_post, stop, _ = self.decode(mem, text_pad, mel_in, mel_pad)
            frames.append(mel_pre[:, -1:, :])
            if torch.sigmoid(stop[0, -1]) > stop_thresh:
                break
        mel = torch.cat(frames[1:], dim=1)                   # drop go frame
        return (mel + self.postnet(mel))[0]                  # [T, n_mels]


# ───────────────────────── batching / loss ─────────────────────────
def collate(batch, device):
    tbs = [b[0] for b in batch]
    Lmax = max(len(t) for t in tbs)
    text_ids = torch.zeros(len(batch), Lmax, dtype=torch.long)
    text_pad = torch.ones(len(batch), Lmax, dtype=torch.bool)
    wavs = []
    for i, b in enumerate(batch):
        tb, flac = b[0], b[1]
        text_ids[i, :len(tb)] = torch.tensor(tb, dtype=torch.long)
        text_pad[i, :len(tb)] = False
        wavs.append(_decode_flac(flac))
    Nmax = max(len(w) for w in wavs)
    wav = torch.zeros(len(batch), Nmax)
    for i, w in enumerate(wavs):
        wav[i, :len(w)] = torch.from_numpy(w)
    n_frames = [mel_frames(len(w)) for w in wavs]
    return text_ids.to(device), text_pad.to(device), wav.to(device), n_frames


def build_targets(model, wav, n_frames):
    mel_tgt = model.log_mel(wav)                             # [B,T,n_mels]
    B, T, M = mel_tgt.shape
    n_frames = [min(n, T) for n in n_frames]
    mel_pad = torch.ones(B, T, dtype=torch.bool, device=wav.device)
    stop_tgt = torch.zeros(B, T, device=wav.device)
    for i, n in enumerate(n_frames):
        mel_pad[i, :n] = False
        stop_tgt[i, n - 1] = 1.0                             # stop at last real frame
    go = torch.full((B, 1, M), GO, device=wav.device)
    mel_in = torch.cat([go, mel_tgt[:, :-1]], dim=1)         # teacher forcing (shift right)
    return mel_tgt, mel_in, mel_pad, stop_tgt


def tts_loss(mel_pre, mel_post, stop, mel_tgt, mel_pad, stop_tgt):
    keep = (~mel_pad).float().unsqueeze(-1)                  # [B,T,1]
    denom = keep.sum().clamp_min(1.0)
    l_pre = (F.l1_loss(mel_pre, mel_tgt, reduction="none") * keep).sum() / (denom * mel_tgt.shape[-1])
    l_post = (F.l1_loss(mel_post, mel_tgt, reduction="none") * keep).sum() / (denom * mel_tgt.shape[-1])
    km = (~mel_pad).float()
    l_stop = (F.binary_cross_entropy_with_logits(stop, stop_tgt, reduction="none") * km).sum() / km.sum().clamp_min(1.0)
    return l_pre + l_post + l_stop, (l_pre.item(), l_post.item(), l_stop.item())


def guided_attn_loss(attn, dec_len, enc_len, g=0.2):
    """Penalize cross-attention off the diagonal -> monotonic alignment (no skip/drift).
    attn [B,T_dec,L_enc]. Per DECODER STEP: attn-weighted off-diagonal penalty, averaged over
    valid steps (NOT over text positions — else it gets divided by L and barely contributes)."""
    B, T, L = attn.shape
    t = torch.arange(T, device=attn.device).float()
    n = torch.arange(L, device=attn.device).float()
    Td = dec_len.float().clamp_min(1)[:, None, None]
    Le = enc_len.float().clamp_min(1)[:, None, None]
    guide = 1.0 - torch.exp(-((t[None, :, None] / Td - n[None, None, :] / Le) ** 2) / (2 * g * g))
    nvalid = (n[None, None, :] < enc_len[:, None, None]).float()          # valid text positions [B,1,L]
    tvalid = (t[None, :] < dec_len[:, None]).float()                      # valid decoder steps [B,T]
    per_step = (attn * guide * nvalid).sum(-1)                            # [B,T] sum over text per step
    return (per_step * tvalid).sum() / tvalid.sum().clamp_min(1.0)


@torch.no_grad()
def evaluate(model, data, device, batch_size, cap=0):
    model.eval()
    rows = data if cap <= 0 else data[:cap]
    tot, n = 0.0, 0
    for s in range(0, len(rows), batch_size):
        chunk = rows[s:s + batch_size]
        text_ids, text_pad, wav, nf = collate(chunk, device)
        mel_tgt, mel_in, mel_pad, stop_tgt = build_targets(model, wav, nf)
        mel_pre, mel_post, stop, _ = model(text_ids, text_pad, mel_in, mel_pad)
        keep = (~mel_pad).float().unsqueeze(-1)
        l = (F.l1_loss(mel_post, mel_tgt, reduction="none") * keep).sum() / (keep.sum().clamp_min(1) * mel_tgt.shape[-1])
        tot += l.item() * len(chunk); n += len(chunk)
    return {"mel_l1": tot / max(n, 1), "n": len(rows)}


@dataclass
class TTSConfig:
    data: str; dim: int; enc_layers: int; dec_layers: int; heads: int; ff: int
    batch: int; steps: int; lr: float; warmup: int; seed: int


def save_ckpt(path, model, opt, cfg, step, best):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({"model": model.state_dict(), "opt": opt.state_dict() if opt else None,
                "config": asdict(cfg), "step": step, "best_mel_l1": best,
                "hsl_embedding_zero": getattr(_hez, "__version__", "?")}, path)


def run(args):
    device = "cuda" if (args.device == "auto" and torch.cuda.is_available()) else (args.device if args.device != "auto" else "cpu")
    set_seed(args.seed)
    data_dir = args.data or DEFAULT_DATA
    train = load_rows(os.path.join(data_dir, args.train_file))
    heldout = load_rows(os.path.join(data_dir, args.heldout_file))
    if not train or not heldout:
        raise SystemExit(f"missing data in {data_dir}")
    if args.max_frames:                                      # drop very long clips (uses stored n_samples — no decode)
        train = [r for r in train if r[2] == 0 or mel_frames(r[2]) <= args.max_frames]
    if args.limit_train:
        train = train[:args.limit_train]

    cfg = TTSConfig(data_dir, args.dim, args.enc_layers, args.dec_layers, args.heads, args.ff,
                    args.batch, args.steps, args.lr, args.warmup, args.seed)
    model = TTSModel(args.dim, args.enc_layers, args.dec_layers, args.heads, args.ff, sr=args.sr).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    nparam = sum(p.numel() for p in model.parameters()) / 1e6
    best_path = args.ckpt or os.path.join(data_dir, "tts_lens_best.pt")
    resume_path = args.resume_path or os.path.join(data_dir, "tts_lens_resume.pt")
    best = float("inf"); start = 0
    if args.resume and os.path.exists(resume_path):
        try:
            ck = torch.load(resume_path, map_location=device)
            model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]) if ck.get("opt") else None
            start = int(ck.get("step", 0)); best = float(ck.get("best_mel_l1", best))
            print(f"[resume] {resume_path} step={start} best={best:.4f}")
        except Exception as e:
            print(f"[resume] failed: {e}")

    print(f"[tts_lens] device={device} train={len(train)} heldout={len(heldout)} "
          f"dim{args.dim}/enc{args.enc_layers}/dec{args.dec_layers}/h{args.heads} params={nparam:.2f}M "
          f"steps={args.steps} bs={args.batch}")
    rng = random.Random(args.seed)
    train_sorted = sorted(train, key=lambda r: len(r[0]))    # SortaGrad: short text first
    sg = (len(train) // args.batch) if args.sortagrad else 0
    t0 = time.time()
    for step in range(start, args.steps):
        model.train()
        frac = (step + 1) / max(1, args.warmup) if step < args.warmup else \
            args.lr_floor + (1 - args.lr_floor) * 0.5 * (1 + math.cos(math.pi * (step - args.warmup) / max(1, args.steps - args.warmup)))
        for g in opt.param_groups:
            g["lr"] = args.lr * frac
        if step < sg:
            s0 = (step * args.batch) % len(train_sorted)
            batch = train_sorted[s0:s0 + args.batch] or train_sorted[:args.batch]
        else:
            batch = [train[rng.randrange(len(train))] for _ in range(args.batch)]
        text_ids, text_pad, wav, nf = collate(batch, device)
        mel_tgt, mel_in, mel_pad, stop_tgt = build_targets(model, wav, nf)
        mel_pre, mel_post, stop, attn = model(text_ids, text_pad, mel_in, mel_pad)
        loss, parts = tts_loss(mel_pre, mel_post, stop, mel_tgt, mel_pad, stop_tgt)
        enc_len = (~text_pad).sum(1)
        dec_len = torch.tensor([min(n, mel_tgt.shape[1]) for n in nf], device=device)
        ga = guided_attn_loss(attn, dec_len, enc_len, g=args.ga_sigma)
        loss = loss + args.ga_weight * ga
        opt.zero_grad(set_to_none=True); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip); opt.step()
        if step % args.log_every == 0 or step == args.steps - 1:
            print(f"step {step:6d} | loss {loss.item():.3f} (pre {parts[0]:.3f} post {parts[1]:.3f} stop {parts[2]:.3f} ga {ga.item():.3f}) "
                  f"| lr {args.lr*frac:.2e} | {(time.time()-t0)/60:.1f}m", flush=True)
        if args.eval_every and step and step % args.eval_every == 0:
            m = evaluate(model, heldout, device, args.batch, args.eval_cap)
            better = m["mel_l1"] < best
            if better:
                best = m["mel_l1"]; save_ckpt(best_path, model, opt, cfg, step + 1, best)
            save_ckpt(resume_path, model, opt, cfg, step + 1, best)
            print(f"[eval {step}] heldout mel_l1 {m['mel_l1']:.4f} (n={m['n']}) {'BEST' if better else ''}", flush=True)

    save_ckpt(resume_path, model, opt, cfg, args.steps, best)
    print(f"\n=== tts_lens done === best heldout mel_l1 {best:.4f}\n  {best_path}")


def load_tts(path, device):
    ck = torch.load(path, map_location=device)
    c = ck["config"]
    model = TTSModel(c["dim"], c["enc_layers"], c["dec_layers"], c["heads"], c["ff"], sr=SR).to(device)
    model.load_state_dict(ck["model"])
    return model, ck


def synth(args):
    """Load a ckpt, FREE-RUN synthesize heldout texts (the real TTS test — NOT teacher-forced).
    Saves mel images (alignment diagnostic) + rough Griffin-Lim wavs. Runs on a ckpt WHILE training continues."""
    device = "cuda" if (args.device == "auto" and torch.cuda.is_available()) else (args.device if args.device != "auto" else "cpu")
    data_dir = args.data or DEFAULT_DATA
    ckpt = args.synth_ckpt or os.path.join(data_dir, "tts_lens_best.pt")
    model, ck = load_tts(ckpt, device)
    print(f"[synth] {ckpt} step={ck.get('step')} best_mel_l1={ck.get('best_mel_l1', float('nan')):.4f}")
    rows = load_rows(os.path.join(data_dir, args.heldout_file))[:args.synth_n]
    out_dir = args.synth_out or os.path.join(data_dir, "synth")
    os.makedirs(out_dir, exist_ok=True)
    import soundfile as sf
    try:
        import librosa
    except Exception:
        librosa = None
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    except Exception:
        plt = None
    hifi = None
    if args.vocoder == "hifigan":                            # speechbrain pretrained LJSpeech HiFi-GAN (natural voice)
        try:
            from speechbrain.inference.vocoders import HIFIGAN
        except Exception:
            from speechbrain.pretrained import HIFIGAN      # older speechbrain
        hifi = HIFIGAN.from_hparams(source="speechbrain/tts-hifigan-ljspeech",
                                    savedir=os.path.join(data_dir, "hifigan_sb"), run_opts={"device": device})
        print("[synth] HiFi-GAN (speechbrain LJSpeech) loaded")
    for i, (tb, flac, _ns) in enumerate(rows):
        text = bytes(tb).decode("utf-8", "replace")
        log_mel = model.synthesize(tb, max_frames=args.synth_max_frames, stop_thresh=args.synth_stop_thresh).cpu().numpy()  # free-run
        if plt is not None:                                                                  # mel image = clean alignment diagnostic
            plt.figure(figsize=(10, 3)); plt.imshow(log_mel.T, origin="lower", aspect="auto")
            plt.title(text[:60]); plt.colorbar(); plt.tight_layout()
            plt.savefig(os.path.join(out_dir, f"mel_{i}.png"), dpi=90); plt.close()
        else:
            np.save(os.path.join(out_dir, f"mel_{i}.npy"), log_mel)
        if hifi is not None:                                                                 # neural vocoder (natural voice)
            mel_t = torch.from_numpy(log_mel.T)[None].float().to(device)                      # [1, n_mels, T]
            wav = hifi.decode_batch(mel_t).squeeze().detach().cpu().numpy()
            sf.write(os.path.join(out_dir, f"synth_{i}.wav"), wav, args.sr)
        elif librosa is not None:                                                            # rough Griffin-Lim fallback
            mel_mag = np.exp(log_mel.T)
            wav = librosa.feature.inverse.mel_to_audio(mel_mag, sr=args.sr, n_fft=MEL["n_fft"], hop_length=MEL["hop"],
                                                       win_length=MEL["win"], power=1.0, fmin=MEL["fmin"], fmax=MEL["fmax"], n_iter=32)
            sf.write(os.path.join(out_dir, f"synth_{i}.wav"), wav, args.sr)
        print(f"  [{i}] frames={log_mel.shape[0]:4d} text={text[:60]!r}")
    print(f"[synth] {len(rows)} samples -> {out_dir}  (mel_*.png=alignment, synth_*.wav=rough Griffin-Lim)")


def build_argparser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--train-file", default="ljspeech_train.jsonl.zst")
    ap.add_argument("--heldout-file", default="ljspeech_heldout.jsonl.zst")
    ap.add_argument("--dim", type=int, default=384)
    ap.add_argument("--enc-layers", type=int, default=4)
    ap.add_argument("--dec-layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--ff", type=int, default=1536)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr-floor", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=2000)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--eval-cap", type=int, default=0)
    ap.add_argument("--max-frames", type=int, default=900, help="drop clips longer than this many mel frames")
    ap.add_argument("--limit-train", type=int, default=0)
    ap.add_argument("--sortagrad", type=int, default=1)
    ap.add_argument("--sr", type=int, default=SR)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--ga-weight", type=float, default=1.0, help="guided-attention loss weight (monotonic alignment)")
    ap.add_argument("--ga-sigma", type=float, default=0.2, help="guided-attention diagonal band width")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--resume-path", default=None)
    ap.add_argument("--resume", type=int, default=1)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--synth", action="store_true", help="synthesis mode: load ckpt, free-run synth heldout, save mel png + wav")
    ap.add_argument("--synth-ckpt", default=None)
    ap.add_argument("--synth-n", type=int, default=5)
    ap.add_argument("--synth-out", default=None)
    ap.add_argument("--synth-max-frames", type=int, default=900)
    ap.add_argument("--synth-stop-thresh", type=float, default=0.5, help="lower (e.g. 0.2) if synth runs to max_frames (stop not firing)")
    ap.add_argument("--vocoder", default="griffinlim", choices=["griffinlim", "hifigan"], help="hifigan=speechbrain pretrained LJSpeech (natural); griffinlim=rough no-dep")
    return ap


def main():
    args = build_argparser().parse_args()
    if args.synth:
        synth(args); return
    if args.smoke:
        args.dim, args.enc_layers, args.dec_layers, args.heads, args.ff = 64, 2, 2, 4, 128
        args.batch, args.steps, args.warmup, args.log_every, args.eval_every = 2, 6, 2, 1, 4
        args.eval_cap, args.limit_train, args.device = 4, 8, "cpu"
    run(args)


if __name__ == "__main__":
    main()
