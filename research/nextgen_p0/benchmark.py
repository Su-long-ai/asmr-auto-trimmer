from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Iterable, Mapping, Sequence


EPS = 1e-9


@dataclass(frozen=True)
class Interval:
    source: str
    group: str
    start: float
    end: float
    label: str
    label_id: str
    round: str
    created_at_local: str
    time_axis: str
    primary_eligible: bool

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


def _norm_pair(pair: Sequence[float]) -> tuple[float, float] | None:
    if len(pair) < 2:
        return None
    a, b = float(pair[0]), float(pair[1])
    if not math.isfinite(a) or not math.isfinite(b) or b <= a + EPS:
        return None
    return a, b


def row_intervals(row: Mapping) -> list[Interval]:
    axis = str(row.get("time_axis") or "")
    primary = axis == "ORIGINAL_SOURCE"
    source = str(row["source"])
    group = str(row.get("group") or "UNKNOWN")
    common = dict(
        source=source,
        group=group,
        label_id=str(row.get("id") or ""),
        round=str(row.get("round") or ""),
        created_at_local=str(row.get("created_at_local") or ""),
        time_axis=axis,
        primary_eligible=primary,
    )

    if axis == "ORIGINAL_SOURCE":
        keep = row.get("resolved_original_keep")
        delete = row.get("resolved_original_delete")
    else:
        keep = row.get("resolved_source_keep")
        delete = row.get("resolved_source_delete")

    kind = str(row.get("kind") or "")
    if keep is None and kind == "KEEP":
        keep = [[row["start_s"], row["end_s"]]]
    if delete is None and kind == "DELETE":
        delete = [[row["start_s"], row["end_s"]]]
    if kind == "PARTIAL_KEEP":
        keep = keep or []
        delete = delete or []

    out: list[Interval] = []
    for label, pairs in (("KEEP", keep or []), ("DELETE", delete or [])):
        for pair in pairs:
            ab = _norm_pair(pair)
            if ab is None:
                continue
            out.append(Interval(start=ab[0], end=ab[1], label=label, **common))
    return out


def load_raw_intervals(labels_json: Path) -> tuple[dict, list[Interval]]:
    doc = json.loads(labels_json.read_text(encoding="utf-8"))
    rows = doc.get("rows") or []
    out: list[Interval] = []
    for row in rows:
        out.extend(row_intervals(row))
    return doc, out


def _order_key(iv: Interval, original_index: int):
    # ISO timestamps sort chronologically here; index is the deterministic tie break.
    return (iv.created_at_local, original_index)


def canonicalize(intervals: Iterable[Interval]) -> list[Interval]:
    """Resolve overlapping explicit verdicts into a non-overlapping truth timeline.

    Every endpoint becomes an atomic interval.  When multiple active user verdicts
    cover the same atom, the most recent explicit verdict wins.  This avoids
    double-counting repeated reviews and preserves later user corrections.
    """
    by_source: dict[str, list[tuple[int, Interval]]] = defaultdict(list)
    for idx, iv in enumerate(intervals):
        by_source[iv.source].append((idx, iv))

    out: list[Interval] = []
    for source, items in by_source.items():
        endpoints = sorted({x for _, iv in items for x in (iv.start, iv.end)})
        if len(endpoints) < 2:
            continue
        atoms: list[Interval] = []
        for a, b in zip(endpoints, endpoints[1:]):
            if b <= a + EPS:
                continue
            mid = (a + b) * 0.5
            covering = [
                (idx, iv) for idx, iv in items
                if iv.start <= mid + EPS and iv.end >= mid - EPS
            ]
            if not covering:
                continue
            idx, winner = max(covering, key=lambda z: _order_key(z[1], z[0]))
            atoms.append(Interval(
                source=winner.source,
                group=winner.group,
                start=a,
                end=b,
                label=winner.label,
                label_id=winner.label_id,
                round=winner.round,
                created_at_local=winner.created_at_local,
                time_axis=winner.time_axis,
                primary_eligible=winner.primary_eligible,
            ))

        # Merge adjacent atoms only when all truth/provenance fields match.
        for iv in atoms:
            if (
                out
                and out[-1].source == iv.source
                and abs(out[-1].end - iv.start) <= 1e-7
                and out[-1].label == iv.label
                and out[-1].label_id == iv.label_id
                and out[-1].primary_eligible == iv.primary_eligible
                and out[-1].time_axis == iv.time_axis
            ):
                prev = out.pop()
                out.append(Interval(**{**asdict(prev), "end": iv.end}))
            else:
                out.append(iv)
    return out


def interval_overlap(a: float, b: float, spans: Sequence[Sequence[float]]) -> float:
    total = 0.0
    for x in spans:
        if len(x) < 2:
            continue
        lo = max(a, float(x[0]))
        hi = min(b, float(x[1]))
        if hi > lo:
            total += hi - lo
    return min(max(0.0, total), max(0.0, b - a))


def merge_spans(spans: Iterable[Sequence[float]]) -> list[list[float]]:
    xs = []
    for p in spans:
        q = _norm_pair(p)
        if q is not None:
            xs.append([q[0], q[1]])
    xs.sort()
    out: list[list[float]] = []
    for a, b in xs:
        if not out or a > out[-1][1] + 1e-7:
            out.append([a, b])
        else:
            out[-1][1] = max(out[-1][1], b)
    return out


def make_group_folds(intervals: Sequence[Interval], n_folds: int = 5) -> dict[str, int]:
    stats: dict[str, dict[str, float]] = defaultdict(lambda: {"KEEP": 0.0, "DELETE": 0.0})
    for iv in intervals:
        if not iv.primary_eligible:
            continue
        stats[iv.group][iv.label] += iv.duration

    n_folds = max(2, min(n_folds, len(stats)))
    folds = [{"groups": [], "KEEP": 0.0, "DELETE": 0.0} for _ in range(n_folds)]
    groups = sorted(
        stats,
        key=lambda g: (-(stats[g]["KEEP"] + stats[g]["DELETE"]), g),
    )
    total_keep = sum(v["KEEP"] for v in stats.values()) or 1.0
    total_delete = sum(v["DELETE"] for v in stats.values()) or 1.0

    for g in groups:
        best_i = None
        best_score = None
        for i, fold in enumerate(folds):
            k = fold["KEEP"] + stats[g]["KEEP"]
            d = fold["DELETE"] + stats[g]["DELETE"]
            size = k + d
            # Balance total supervised seconds and both class masses.
            score = (
                size / (total_keep + total_delete),
                k / total_keep + d / total_delete,
                len(fold["groups"]),
                i,
            )
            if best_score is None or score < best_score:
                best_score = score
                best_i = i
        f = folds[best_i]
        f["groups"].append(g)
        f["KEEP"] += stats[g]["KEEP"]
        f["DELETE"] += stats[g]["DELETE"]

    return {g: i for i, f in enumerate(folds) for g in f["groups"]}


def truth_summary(raw_doc: Mapping, raw: Sequence[Interval], canonical: Sequence[Interval], folds: Mapping[str, int]):
    def mass(rows, label=None, primary=None):
        return sum(
            x.duration for x in rows
            if (label is None or x.label == label)
            and (primary is None or x.primary_eligible == primary)
        )

    fold_rows = []
    for fi in sorted(set(folds.values())):
        groups = sorted(g for g, f in folds.items() if f == fi)
        rows = [x for x in canonical if x.primary_eligible and x.group in groups]
        fold_rows.append({
            "fold": fi,
            "groups": groups,
            "group_count": len(groups),
            "keep_s": mass(rows, "KEEP"),
            "delete_s": mass(rows, "DELETE"),
            "total_s": mass(rows),
        })

    return {
        "schema": "asmr_nextgen_benchmark_v1",
        "labels_dataset_id": raw_doc.get("dataset_id"),
        "raw_label_rows": len(raw_doc.get("rows") or []),
        "raw_interval_count": len(raw),
        "canonical_interval_count": len(canonical),
        "source_count": len({x.source for x in raw}),
        "group_count": len({x.group for x in raw}),
        "primary_raw_label_rows": sum(
            1 for r in (raw_doc.get("rows") or [])
            if r.get("time_axis") == "ORIGINAL_SOURCE"
        ),
        "supplementary_raw_label_rows": sum(
            1 for r in (raw_doc.get("rows") or [])
            if r.get("time_axis") != "ORIGINAL_SOURCE"
        ),
        "primary_keep_s": mass(canonical, "KEEP", True),
        "primary_delete_s": mass(canonical, "DELETE", True),
        "primary_total_s": mass(canonical, primary=True),
        "supplementary_total_s": mass(canonical, primary=False),
        "folds": fold_rows,
    }


def load_predictions(path: Path):
    doc = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(doc, dict) and "sources" in doc:
        doc = doc["sources"]
    if not isinstance(doc, dict):
        raise ValueError("prediction JSON must be an object keyed by source")
    return doc


def evaluate(canonical: Sequence[Interval], predictions: Mapping, primary_only: bool = True):
    keep_total = delete_total = keep_correct = delete_correct = 0.0
    missing_sources = set()
    for iv in canonical:
        if primary_only and not iv.primary_eligible:
            continue
        pred = predictions.get(iv.source)
        if not isinstance(pred, Mapping):
            missing_sources.add(iv.source)
            continue

        if "keep" in pred:
            kept = interval_overlap(iv.start, iv.end, merge_spans(pred.get("keep") or []))
        elif "cuts" in pred:
            deleted = interval_overlap(iv.start, iv.end, merge_spans(pred.get("cuts") or []))
            kept = iv.duration - deleted
        else:
            missing_sources.add(iv.source)
            continue

        if iv.label == "KEEP":
            keep_total += iv.duration
            keep_correct += kept
        else:
            delete_total += iv.duration
            delete_correct += iv.duration - kept

    denom = keep_total + delete_total
    cut_counts = []
    keep_segment_counts = []
    for pred in predictions.values():
        if not isinstance(pred, Mapping):
            continue
        if "cuts" in pred:
            cut_counts.append(len(merge_spans(pred.get("cuts") or [])))
        elif "keep" in pred:
            keep = merge_spans(pred.get("keep") or [])
            keep_segment_counts.append(len(keep))
            duration = pred.get("duration")
            if duration is not None:
                duration = max(0.0, float(duration))
                ncuts = 0
                cur = 0.0
                for a, b in keep:
                    if a > cur + 1e-7:
                        ncuts += 1
                    cur = max(cur, b)
                if duration > cur + 1e-7:
                    ncuts += 1
                if not keep and duration > 0:
                    ncuts = 1
                cut_counts.append(ncuts)
    return {
        "duration_weighted_accuracy": (keep_correct + delete_correct) / denom if denom else None,
        "keep_recall": keep_correct / keep_total if keep_total else None,
        "delete_recall": delete_correct / delete_total if delete_total else None,
        "keep_supervised_s": keep_total,
        "delete_supervised_s": delete_total,
        "supervised_s": denom,
        "missing_source_count": len(missing_sources),
        "missing_sources": sorted(missing_sources),
        "mean_cut_count": sum(cut_counts) / len(cut_counts) if cut_counts else None,
        "mean_keep_segment_count": (
            sum(keep_segment_counts) / len(keep_segment_counts)
            if keep_segment_counts else None
        ),
    }


def write_outputs(labels: Path, out_dir: Path, n_folds: int):
    raw_doc, raw = load_raw_intervals(labels)
    canonical = canonicalize(raw)
    folds = make_group_folds(canonical, n_folds=n_folds)
    out_dir.mkdir(parents=True, exist_ok=True)

    with (out_dir / "truth_intervals.csv").open("w", newline="", encoding="utf-8-sig") as f:
        fieldnames = list(asdict(canonical[0]).keys()) + ["fold"]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for iv in canonical:
            row = asdict(iv)
            row["fold"] = folds.get(iv.group, "")
            w.writerow(row)

    summary = truth_summary(raw_doc, raw, canonical, folds)
    (out_dir / "benchmark_manifest.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "group_folds.json").write_text(
        json.dumps(
            {
                "schema": "asmr_album_group_cv_v1",
                "n_folds": len(set(folds.values())),
                "group_to_fold": folds,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return summary


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--labels", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--folds", type=int, default=5)
    e = sub.add_parser("eval")
    e.add_argument("--labels", type=Path, required=True)
    e.add_argument("--predictions", type=Path, required=True)
    e.add_argument("--include-supplementary", action="store_true")
    args = ap.parse_args()

    if args.cmd == "build":
        print(json.dumps(write_outputs(args.labels, args.out, args.folds), ensure_ascii=False, indent=2))
        return

    _, raw = load_raw_intervals(args.labels)
    canonical = canonicalize(raw)
    pred = load_predictions(args.predictions)
    print(json.dumps(
        evaluate(canonical, pred, primary_only=not args.include_supplementary),
        ensure_ascii=False,
        indent=2,
    ))


if __name__ == "__main__":
    main()
