from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
P0 = ROOT / 'research' / 'nextgen_p0'
P5 = ROOT / 'research' / 'nextgen_p5'
if str(P0) not in sys.path:
    sys.path.insert(0, str(P0))

from benchmark import load_raw_intervals, canonicalize

LABELS = Path(r'D:\cpod\speech_vad_eval\asmr_user_labels_fresh_v1.json')
META = P5 / 'dense_boundary_oof_curves_v1.json'
P5_STATUS = P5 / 'P5_STATUS.json'
OUT = ROOT / 'research' / 'nextgen_p6' / 'album_generalization_baseline_v1.json'


def overlap(a: float, b: float, spans: list[list[float]]) -> float:
    return min(
        sum(max(0.0, min(b, z) - max(a, x)) for x, z in spans),
        max(0.0, b - a),
    )


def metric(q: np.ndarray) -> dict:
    kt, dt, kc, dc = np.asarray(q, dtype=float)
    den = kt + dt
    return {
        'accuracy': float((kc + dc) / den) if den else None,
        'keep_recall': float(kc / kt) if kt else None,
        'delete_recall': float(dc / dt) if dt else None,
        'keep_s': float(kt),
        'delete_s': float(dt),
        'correct_keep_s': float(kc),
        'correct_delete_s': float(dc),
        'missed_keep_s': float(kt - kc),
        'missed_delete_s': float(dt - dc),
    }


def mean_valid(xs):
    ys = [float(x) for x in xs if x is not None and math.isfinite(float(x))]
    return float(np.mean(ys)) if ys else None


def quantiles_valid(xs):
    ys = np.asarray([float(x) for x in xs if x is not None and math.isfinite(float(x))], float)
    if not len(ys):
        return {}
    return {k: float(np.quantile(ys, q)) for k, q in [('min', 0.0), ('p10', .10), ('p25', .25), ('p50', .50), ('p75', .75), ('p90', .90), ('max', 1.0)]}


def main():
    meta = json.loads(META.read_text(encoding='utf-8'))
    status = json.loads(P5_STATUS.read_text(encoding='utf-8'))
    _, raw = load_raw_intervals(LABELS)
    truth = [x for x in canonicalize(raw) if x.primary_eligible]

    rec = {r['source']: r for r in meta['source_records']}
    missing = sorted({x.source for x in truth if x.source not in rec})
    if missing:
        raise RuntimeError(f'missing predictions for {len(missing)} sources')

    by_group = defaultdict(lambda: np.zeros(4, float))
    by_source = defaultdict(lambda: np.zeros(4, float))
    for iv in truth:
        keep = [[float(a), float(b)] for a, b in rec[iv.source]['coarse_keep']]
        kept = overlap(float(iv.start), float(iv.end), keep)
        L = float(iv.duration)
        qg = by_group[iv.group]
        qs = by_source[iv.source]
        if iv.label == 'KEEP':
            qg[0] += L; qg[2] += kept
            qs[0] += L; qs[2] += kept
        else:
            qg[1] += L; qg[3] += L - kept
            qs[1] += L; qs[3] += L - kept

    groups = {g: metric(q) for g, q in sorted(by_group.items())}
    sources = {s: metric(q) for s, q in sorted(by_source.items())}
    total = metric(np.sum(np.stack(list(by_group.values())), axis=0))

    ref = status['baseline']
    for k, rk in [('accuracy', 'accuracy'), ('keep_recall', 'keep_recall'), ('delete_recall', 'delete_recall')]:
        if abs(float(total[k]) - float(ref[rk])) > 1e-10:
            raise RuntimeError(f'baseline mismatch {k}: {total[k]} != {ref[rk]}')

    gvals = list(groups.values())
    keep_groups = [(g, m) for g, m in groups.items() if m['keep_recall'] is not None]
    delete_groups = [(g, m) for g, m in groups.items() if m['delete_recall'] is not None]
    keep_sorted = sorted(keep_groups, key=lambda kv: kv[1]['keep_recall'])
    acc_sorted = sorted(groups.items(), key=lambda kv: kv[1]['accuracy'])

    macro = {
        'album_equal_accuracy': mean_valid([m['accuracy'] for m in gvals]),
        'album_equal_keep_recall': mean_valid([m['keep_recall'] for _, m in keep_groups]),
        'album_equal_delete_recall': mean_valid([m['delete_recall'] for _, m in delete_groups]),
    }
    distribution = {
        'accuracy': quantiles_valid([m['accuracy'] for m in gvals]),
        'keep_recall': quantiles_valid([m['keep_recall'] for _, m in keep_groups]),
        'delete_recall': quantiles_valid([m['delete_recall'] for _, m in delete_groups]),
        'keep_groups_below_0_90': int(sum(m['keep_recall'] < .90 for _, m in keep_groups)),
        'keep_groups_below_0_80': int(sum(m['keep_recall'] < .80 for _, m in keep_groups)),
        'keep_groups_below_0_70': int(sum(m['keep_recall'] < .70 for _, m in keep_groups)),
        'keep_groups_below_0_50': int(sum(m['keep_recall'] < .50 for _, m in keep_groups)),
    }

    qn = max(1, math.ceil(len(keep_sorted) * .25))
    worst_keep = keep_sorted[:qn]
    worst_quartile = {
        'album_count': qn,
        'album_equal_keep_recall': mean_valid([m['keep_recall'] for _, m in worst_keep]),
        'albums': [
            {'group': g, **m}
            for g, m in worst_keep
        ],
    }

    out = {
        'schema': 'asmr_nextgen_p6_album_generalization_baseline_v1',
        'authority': 'STRICT_DIAGNOSTIC_NO_PRODUCTION_CHANGE',
        'baseline': 'v0.7.4/v0.7.5 frozen NextGen decision geometry',
        'data': {
            'canonical_intervals': len(truth),
            'sources': len(by_source),
            'album_groups': len(by_group),
            'keep_album_groups': len(keep_groups),
            'delete_album_groups': len(delete_groups),
        },
        'duration_weighted': total,
        'album_equal': macro,
        'album_distribution': distribution,
        'worst_keep_quartile': worst_quartile,
        'worst_accuracy_albums': [{'group': g, **m} for g, m in acc_sorted[:8]],
        'all_album_groups': groups,
        'promotion_focus': {
            'primary': 'raise album-equal and worst-quartile KEEP without sacrificing duration-weighted DELETE',
            'human_labels_default': 0,
            'small_adjudication_allowed_only_if_route_decision_is_blocked': True,
        },
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({
        'duration_weighted': total,
        'album_equal': macro,
        'album_distribution': distribution,
        'worst_keep_quartile': {
            'album_count': qn,
            'album_equal_keep_recall': worst_quartile['album_equal_keep_recall'],
            'groups': [x['group'] for x in worst_quartile['albums']],
        },
    }, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
