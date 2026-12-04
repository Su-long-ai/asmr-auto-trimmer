from __future__ import annotations

"""Shared-embedding evaluator for the existing X3 + YAMNet dual-vocal gate.

This module deliberately does NOT own a VoiceCLAP model.  Callers pass the
already-loaded exact VoiceCLAP audio tower (and, for sample24, the embeddings
they already computed for LAION v2).  The X3 five-head ensemble and YAMNet
policy remain the same as dual_vocal_gate_worker.py.

It is a candidate helper until wired into the production batch path.
"""

import csv
import importlib.util
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


policy = _load_module(
    "shared_dual_policy",
    ROOT / "dual_vocal_gate_worker.py",
)
SR = policy.SR
CLIP_SECONDS = policy.CLIP_SECONDS
DENSE_STEP_SECONDS = policy.DENSE_STEP_SECONDS
X3C_RMS_DBFS_MIN = policy.X3C_RMS_DBFS_MIN
X3C_TOP_PROB_MIN = policy.X3C_TOP_PROB_MIN
YAMNET_SEVERE_MIN = policy.YAMNET_SEVERE_MIN
YAMNET_WORKERS = policy.YAMNET_WORKERS
YAMNET_PARALLEL_MIN_WINDOWS = policy.YAMNET_PARALLEL_MIN_WINDOWS


def _head(D, H, C, dropout=0.3):
    return nn.Sequential(
        nn.Linear(D, H),
        nn.BatchNorm1d(H),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(H, C),
    )


class SharedDualVocalEvaluator:
    def __init__(self, voiceclap, device):
        self.voiceclap = voiceclap
        self.device = torch.device(device)
        commercial = ROOT / "external" / "vocalburst_x3" / "commercial"

        self.members = []
        self.classes = None
        self.family = None
        for ckpt_path in sorted(
            commercial.glob("vocal_burst_mlp_prod_s*.pt")
        ):
            ck = torch.load(
                ckpt_path, map_location="cpu", weights_only=False
            )
            m = _head(
                ck["arch"]["D"],
                ck["arch"]["H"],
                ck["arch"]["C"],
                ck["arch"]["dropout"],
            )
            m.load_state_dict({
                k.replace("net.", ""): v
                for k, v in ck["state_dict"].items()
            })
            self.members.append(m.to(self.device).eval())
            self.classes = list(ck["classes"])
            self.family = dict(zip(
                ck["classes"],
                ck.get("family") or ck["classes"],
            ))
        if not self.members:
            raise FileNotFoundError(
                f"no X3 production heads under {commercial}"
            )

        rows = list(csv.DictReader(
            (ROOT / "external" / "yamnet" /
             "yamnet_class_map.csv").open("r", encoding="utf-8")
        ))
        self.labels = [None] * len(rows)
        for row in rows:
            self.labels[int(row["index"])] = row["display_name"]
        self.severe_idx = [
            i for i, name in enumerate(self.labels)
            if name in policy.SEVERE_NAMES
        ]
        self.yam = ort.InferenceSession(
            str(ROOT / "external" / "yamnet" / "yamnet.onnx"),
            providers=["CPUExecutionProvider"],
        )
        self.yam_input_name = self.yam.get_inputs()[0].name

    @staticmethod
    def clips_from_audio(x, starts, duration):
        need = int(round(CLIP_SECONDS * SR))
        clips = []
        meta = []
        for st in starts:
            a = max(0, int(round(float(st) * SR)))
            seg = x[a:a + need]
            if len(seg) < need:
                seg = np.pad(seg, (0, need - len(seg)))
            elif len(seg) > need:
                seg = seg[:need]
            seg = np.ascontiguousarray(seg, dtype=np.float32)
            rms = float(np.sqrt(np.mean(seg * seg) + 1e-12))
            clips.append(seg)
            meta.append({
                "start": float(st),
                "end": float(min(
                    duration, float(st) + CLIP_SECONDS
                )),
                "rms_dbfs": float(
                    20 * np.log10(max(rms, 1e-9))
                ),
            })
        return meta, clips

    def _yamnet(self, clip):
        outs = self.yam.run(None, {
            self.yam_input_name:
                np.ascontiguousarray(clip, dtype=np.float32)
        })
        scores = next(
            x for x in outs
            if isinstance(x, np.ndarray)
            and x.ndim == 2
            and x.shape[-1] == len(self.labels)
        )
        severe = (
            float(scores[:, self.severe_idx].max())
            if self.severe_idx else 0.0
        )
        top = int(np.argmax(scores.mean(axis=0)))
        return (
            severe,
            self.labels[top],
            float(scores[:, top].mean()),
        )

    def _yamnet_many(self, clips):
        if len(clips) >= YAMNET_PARALLEL_MIN_WINDOWS:
            with ThreadPoolExecutor(
                max_workers=YAMNET_WORKERS
            ) as pool:
                return list(pool.map(self._yamnet, clips))
        return [self._yamnet(clip) for clip in clips]

    @torch.no_grad()
    def _x3_probs(self, embeddings):
        if len(embeddings) == 0:
            return np.zeros(
                (0, len(self.classes)), dtype=np.float32
            )
        E = embeddings.to(self.device).float()
        probs = torch.zeros(
            (len(E), len(self.classes)), device=self.device
        )
        for member in self.members:
            probs += torch.softmax(member(E), dim=-1)
        return (probs / len(self.members)).cpu().numpy()

    @torch.no_grad()
    def _encode_clips(self, clips, batch_size=24):
        if not clips:
            return torch.zeros(
                (0, 768), device=self.device, dtype=torch.float32
            )
        rows = []
        for b0 in range(0, len(clips), batch_size):
            wt = torch.from_numpy(
                np.stack(clips[b0:b0 + batch_size])
            ).to(self.device)
            emb = self.voiceclap.encode_waveform(wt)
            if emb.dim() == 1:
                emb = emb.unsqueeze(0)
            rows.append(emb.float())
        return torch.cat(rows, dim=0)

    def _rows_from_yam_and_embeddings(
        self, meta, yam_rows, embeddings_by_index
    ):
        x3_indices = sorted(embeddings_by_index)
        if x3_indices:
            stacked = torch.stack([
                embeddings_by_index[i] for i in x3_indices
            ])
            x3_probs = self._x3_probs(stacked)
            probs_by_index = dict(zip(x3_indices, x3_probs))
        else:
            probs_by_index = {}

        rows = []
        for i, (m, (sev, top, top_score)) in enumerate(
            zip(meta, yam_rows)
        ):
            pr = probs_by_index.get(i)
            if pr is None:
                rows.append({
                    **m,
                    "x3c_scored": False,
                    "x3c_label": "",
                    "x3c_family": "",
                    "x3c_prob": 0.0,
                    "x3c_risky": False,
                    "yamnet_severe": sev,
                    "yamnet_top": top,
                    "yamnet_top_score": top_score,
                    "joint_bad": False,
                })
                continue

            order = np.argsort(-pr)
            k = int(order[0])
            family = self.family.get(self.classes[k])
            risky = bool(
                family in {"scream", "laugh"}
                and float(pr[k]) >= X3C_TOP_PROB_MIN
            )
            rows.append({
                **m,
                "x3c_scored": True,
                "x3c_label": self.classes[k],
                "x3c_family": family,
                "x3c_prob": float(pr[k]),
                "x3c_risky": risky,
                "yamnet_severe": sev,
                "yamnet_top": top,
                "yamnet_top_score": top_score,
                "joint_bad": risky,
            })
        return rows

    @staticmethod
    def _summary(duration, rows, engine):
        xcount = sum(bool(r["x3c_risky"]) for r in rows)
        jcount = sum(bool(r["joint_bad"]) for r in rows)
        xscored = sum(bool(r.get("x3c_scored")) for r in rows)
        sev = np.asarray(
            [r["yamnet_severe"] for r in rows], dtype=float
        )
        return {
            "duration": float(duration),
            "sample_count": len(rows),
            "clip_seconds": CLIP_SECONDS,
            "x3c_scored_count": xscored,
            "x3c_prefilter_skipped_count": len(rows) - xscored,
            "x3c_prefilter_reduction": (
                1.0 - xscored / len(rows) if rows else 0.0
            ),
            "x3c_risky_count": xcount,
            "x3c_risky_ratio": (
                xcount / len(rows) if rows else 0.0
            ),
            "joint_bad_count": jcount,
            "joint_bad_ratio": (
                jcount / len(rows) if rows else 0.0
            ),
            "yamnet_severe_median": (
                float(np.median(sev)) if len(sev) else 0.0
            ),
            "yamnet_severe_max": (
                float(sev.max()) if len(sev) else 0.0
            ),
            "voiceclap_backend":
                "shared_from_vocal_v2_audio_only",
            "thresholds": {
                "x3c_rms_dbfs_min": X3C_RMS_DBFS_MIN,
                "x3c_top_prob_min": X3C_TOP_PROB_MIN,
                "x3c_families": ["scream", "laugh"],
                "yamnet_severe_min": YAMNET_SEVERE_MIN,
            },
            "engine": engine,
            "samples": rows,
        }

    def sample24_from_embeddings(
        self, duration, meta, clips, embeddings
    ):
        yam_rows = self._yamnet_many(clips)
        embeddings_by_index = {}
        for i, (m, (sev, _, _)) in enumerate(
            zip(meta, yam_rows)
        ):
            if (
                m["rms_dbfs"] >= X3C_RMS_DBFS_MIN
                and sev >= YAMNET_SEVERE_MIN
            ):
                embeddings_by_index[i] = embeddings[i]
        rows = self._rows_from_yam_and_embeddings(
            meta, yam_rows, embeddings_by_index
        )
        return self._summary(
            duration, rows,
            "laion_x3c_yamnet_shared_embedding_sample24_v1",
        )

    def dense_from_path(self, path):
        path = Path(path).resolve()
        x = policy.decode_full(path)
        duration = len(x) / SR
        starts = np.arange(
            0.0, max(0.0, duration - 1e-9),
            DENSE_STEP_SECONDS, dtype=float,
        )
        meta, clips = self.clips_from_audio(
            x, starts, duration
        )
        yam_rows = self._yamnet_many(clips)

        eligible = [
            i for i, (m, (sev, _, _)) in enumerate(
                zip(meta, yam_rows)
            )
            if (
                m["rms_dbfs"] >= X3C_RMS_DBFS_MIN
                and sev >= YAMNET_SEVERE_MIN
            )
        ]
        eligible_clips = [clips[i] for i in eligible]
        E = self._encode_clips(
            eligible_clips, batch_size=24
        )
        embeddings_by_index = {
            i: emb for i, emb in zip(eligible, E)
        }
        rows = self._rows_from_yam_and_embeddings(
            meta, yam_rows, embeddings_by_index
        )
        dense = self._summary(
            duration, rows,
            "laion_x3c_yamnet_shared_embedding_dense2s_v1",
        )
        dense["step_seconds"] = DENSE_STEP_SECONDS
        dense["plan"] = policy._boundary_plan(
            rows, duration
        )
        return dense
