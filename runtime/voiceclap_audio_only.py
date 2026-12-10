from __future__ import annotations

"""Audio-only loader for the pinned LAION VoiceCLAP Small checkpoint.

The upstream `laion/voiceclap-commercial` model is a dual-tower
(audio + MiniLM text) model, while the vocal-burst x3 classifier only calls
`encode_waveform`.  This adapter reuses the exact published audio architecture
and weights but never constructs or loads the unused text tower.

It intentionally exposes the tiny interface expected by ProductionBurstScorer:
    VoiceCLAPAudioOnly(path=..., device=...).dim
    VoiceCLAPAudioOnly(...).encode(list_of_float32_16k_waveforms)
"""

import json
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

SR = 16000
CHUNK_SAMPLES = 30 * SR
MODEL_ID = "laion/voiceclap-commercial"


def _hf_home() -> Path:
    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"]).expanduser()
    return Path.home() / ".cache" / "huggingface"


def _snapshot_path(model_id: str = MODEL_ID) -> Path:
    if model_id != MODEL_ID:
        raise ValueError(f"audio-only loader only supports {MODEL_ID}, got {model_id}")
    env_dir = os.environ.get("ASMR_VOICECLAP_DIR")
    local_candidates = []
    if env_dir:
        local_candidates.append(Path(env_dir).expanduser())
    model_root = Path(os.environ.get("ASMR_MODEL_ROOT", Path(__file__).resolve().parent / "models")).expanduser()
    local_candidates.append(model_root / "voiceclap_commercial")
    for snap in local_candidates:
        if (snap / "config.json").is_file() and (snap / "model.safetensors").is_file():
            return snap
    base = _hf_home() / "hub" / "models--laion--voiceclap-commercial"
    ref = base / "refs" / "main"
    revision = ref.read_text(encoding="utf-8").strip() if ref.is_file() else ""
    if revision:
        snap = base / "snapshots" / revision
        if (snap / "config.json").is_file() and (snap / "model.safetensors").is_file():
            return snap
    candidates = [
        p for p in (base / "snapshots").glob("*")
        if (p / "config.json").is_file() and (p / "model.safetensors").is_file()
    ]
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise FileNotFoundError(
            "cached laion/voiceclap-commercial snapshot not found; "
            "the production dual-vocal path is offline-only"
        )
    candidates.sort(key=lambda p: p.stat().st_mtime_ns, reverse=True)
    return candidates[0]


def model_asset_paths(model_id: str = MODEL_ID):
    snap = _snapshot_path(model_id)
    return [snap / "config.json", snap / "model.safetensors"]


class _LayerNorm(nn.LayerNorm):
    def forward(self, x):
        return super().forward(x.float()).type(x.dtype)


def _sinusoids(length: int, channels: int, max_timescale: float = 10000.0):
    assert channels % 2 == 0
    inc = math.log(max_timescale) / (channels // 2 - 1)
    inv = torch.exp(-inc * torch.arange(channels // 2))
    scaled = torch.arange(length)[:, None] * inv[None, :]
    return torch.cat([torch.sin(scaled), torch.cos(scaled)], dim=1)


class _MultiHeadAttention(nn.Module):
    def __init__(self, n_state: int, n_head: int):
        super().__init__()
        self.n_head = n_head
        self.query = nn.Linear(n_state, n_state)
        self.key = nn.Linear(n_state, n_state, bias=False)
        self.value = nn.Linear(n_state, n_state)
        self.out = nn.Linear(n_state, n_state)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)
        n_batch, n_ctx, n_state = q.shape
        head_dim = n_state // self.n_head
        q = q.view(n_batch, n_ctx, self.n_head, head_dim).transpose(1, 2)
        k = k.view(n_batch, n_ctx, self.n_head, head_dim).transpose(1, 2)
        v = v.view(n_batch, n_ctx, self.n_head, head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).reshape(n_batch, n_ctx, n_state)
        return self.out(out)


class _ResidualAttentionBlock(nn.Module):
    def __init__(self, n_state: int, n_head: int):
        super().__init__()
        self.attn = _MultiHeadAttention(n_state, n_head)
        self.attn_ln = _LayerNorm(n_state)
        n_mlp = n_state * 4
        self.mlp = nn.Sequential(
            nn.Linear(n_state, n_mlp),
            nn.GELU(),
            nn.Linear(n_mlp, n_state),
        )
        self.mlp_ln = _LayerNorm(n_state)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_ln(x))
        x = x + self.mlp(self.mlp_ln(x))
        return x


class _WhisperAudioEncoder(nn.Module):
    def __init__(
        self,
        n_mels: int,
        n_ctx: int,
        n_state: int,
        n_head: int,
        n_layer: int,
        output_dim: int,
    ):
        super().__init__()
        self.conv1 = nn.Conv1d(n_mels, n_state, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(n_state, n_state, kernel_size=3, stride=2, padding=1)
        self.register_buffer("positional_embedding", _sinusoids(n_ctx, n_state))
        self.blocks = nn.ModuleList(
            [_ResidualAttentionBlock(n_state, n_head) for _ in range(n_layer)]
        )
        self.ln_post = _LayerNorm(n_state)
        self.avg_pooler = nn.AvgPool1d(kernel_size=2, stride=2)
        self.proj = nn.Linear(n_state, output_dim)

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        x = F.gelu(self.conv1(mel))
        x = F.gelu(self.conv2(x))
        x = x.permute(0, 2, 1)
        t = x.size(1)
        x = x + self.positional_embedding[:t].to(dtype=x.dtype, device=x.device)
        for block in self.blocks:
            x = block(x)
        x = x.permute(0, 2, 1)
        x = self.avg_pooler(x)
        x = x.permute(0, 2, 1)
        x = self.ln_post(x)
        x = self.proj(x)
        return x


class VoiceCLAPAudioOnly(nn.Module):
    def __init__(self, path=MODEL_ID, device=None, dtype=torch.float32):
        super().__init__()
        if dtype != torch.float32:
            raise ValueError("production VoiceCLAP audio-only adapter is frozen at float32")
        self.path = path
        self.name = os.path.basename(str(path).rstrip("/"))
        self.dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        snap = _snapshot_path(str(path))
        cfg = json.loads((snap / "config.json").read_text(encoding="utf-8"))
        self.dim = int(cfg["embed_dim"])
        self.n_lora = 0
        self.dur_s = []

        self.audio_encoder = _WhisperAudioEncoder(
            n_mels=int(cfg["n_mels"]),
            n_ctx=int(cfg["n_ctx"]),
            n_state=int(cfg["n_state"]),
            n_head=int(cfg["n_head"]),
            n_layer=int(cfg["n_layer"]),
            output_dim=self.dim,
        )
        self.audio_proj = nn.Sequential(
            nn.Linear(self.dim, self.dim),
            nn.GELU(),
            nn.Linear(self.dim, self.dim),
        )
        self.register_buffer(
            "mel_filters",
            torch.zeros(int(cfg["n_mels"]), 201),
            persistent=True,
        )

        audio_state = {}
        proj_state = {}
        with safe_open(
            str(snap / "model.safetensors"), framework="pt", device="cpu"
        ) as f:
            for key in f.keys():
                if key.startswith("audio_encoder."):
                    audio_state[key[len("audio_encoder."):]] = f.get_tensor(key)
                elif key.startswith("audio_proj."):
                    proj_state[key[len("audio_proj."):]] = f.get_tensor(key)
                elif key == "mel_filters":
                    self.mel_filters.copy_(f.get_tensor(key))
        self.audio_encoder.load_state_dict(audio_state, strict=True)
        self.audio_proj.load_state_dict(proj_state, strict=True)
        self.to(self.dev).eval()

    @torch.no_grad()
    def compute_log_mel(self, waveform: torch.Tensor, sample_rate: int = SR):
        if sample_rate != SR:
            raise ValueError(f"sample_rate must be {SR}, got {sample_rate}")
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        waveform = waveform.to(device=self.mel_filters.device, dtype=torch.float32)
        window = torch.hann_window(400, device=self.mel_filters.device)
        stft = torch.stft(
            waveform,
            n_fft=400,
            hop_length=160,
            window=window,
            return_complex=True,
        )
        magnitudes = stft[..., :-1].abs() ** 2
        mel = self.mel_filters.to(magnitudes.dtype) @ magnitudes
        log_spec = torch.clamp(mel, min=1e-10).log10()
        log_spec = torch.maximum(
            log_spec,
            log_spec.amax(dim=(-2, -1), keepdim=True) - 8.0,
        )
        return (log_spec + 4.0) / 4.0

    def encode_audio(self, mel: torch.Tensor):
        feats = self.audio_encoder(mel)
        feats = feats.mean(dim=1)
        feats = self.audio_proj(feats)
        return F.normalize(feats, dim=-1)

    def encode_waveform(self, waveform: torch.Tensor, sample_rate: int = SR):
        if sample_rate != SR:
            raise ValueError(f"sample_rate must be {SR}, got {sample_rate}")
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        batch, samples = waveform.shape
        n_chunks = max(1, (samples + CHUNK_SAMPLES - 1) // CHUNK_SAMPLES)
        pad = n_chunks * CHUNK_SAMPLES - samples
        if pad > 0:
            waveform = F.pad(waveform, (0, pad))
        chunks = waveform.view(
            batch, n_chunks, CHUNK_SAMPLES
        ).reshape(batch * n_chunks, CHUNK_SAMPLES)
        mel = self.compute_log_mel(chunks, sample_rate=sample_rate)
        feats = self.encode_audio(mel)
        if n_chunks == 1:
            return feats
        feats = feats.view(batch, n_chunks, -1).mean(dim=1)
        return F.normalize(feats, dim=-1)

    @torch.no_grad()
    def encode(self, wavs16k):
        wavs = [np.asarray(w, dtype=np.float32).reshape(-1) for w in wavs16k]
        if not wavs:
            return np.zeros((0, self.dim), dtype="float32")
        self.dur_s.extend(len(w) / SR for w in wavs)
        n = max(400, max(len(w) for w in wavs))
        x = np.zeros((len(wavs), n), dtype=np.float32)
        for i, w in enumerate(wavs):
            x[i, : len(w)] = w
        t = torch.from_numpy(x).to(self.dev)
        e = self.encode_waveform(t, sample_rate=SR)
        e = F.normalize(e.float(), p=2, dim=-1)
        return e.cpu().numpy().astype("float32")

    def duration_report(self):
        d = np.asarray(self.dur_s) if self.dur_s else np.zeros(1)
        return {
            "n": int(d.size),
            "mean_s": float(d.mean()),
            "median_s": float(np.median(d)),
            "p95_s": float(np.percentile(d, 95)),
            "max_s": float(d.max()),
            "mean_share_of_30s_window": float(d.mean() / 30.0),
        }
