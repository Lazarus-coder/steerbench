"""Replay steerbench #25 against five published formality sweeps, with Python 3.11+.

Run from the repository root at 023195625bdc4b61ac05656c7eb5859691a27021
and again at the patch with PYTHONPATH=src python /path/to/replay_steerbench.py
The script chooses the version by function presence. Both runs must report
the same digest after removing just the new field. No plotting or inference.

The independent calculation uses the default increase direction. Read the
numbers as descriptions of these archived runs, each with 3 sampling seeds.
M0_REPORT.md reports A100 runs of 426 s and 544 s (original and base).
CROSS_MODEL_REPORT.md reports A100 dose sweeps of 432 s, 517 s and 530 s
(Llama, Mistral, Qwen). The other six CSVs use a different effect column.
"""

import csv
import hashlib
import math
from collections import defaultdict
from decimal import Decimal as D
from pathlib import Path

from steerbench import report as r

PINS = {
    "": "a195d7f7c201f00cd56c396714f13a60f221b356822bee68f550b5336e8423e7",
    "_base": "0b8f8766a679b74c6e5614e6bb80c740376438b499a8a251133146109a7ce80a",
    "_llama": "f7fec14fbd24d7b65e350f922d50822535b983b1d7878f184bc329fc8835918b",
    "_mistral": "20b5fba82e72e0786d3bf18e5d02aae4f323c45e3d07b52627fc2a1d9fc94a43",
    "_qwen": "990847b01c8403531733d26895c19518f943d77ed921b61a1dad68015e388e84",
}


def reference(path):
    groups = defaultdict(list)
    with path.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            groups[D(row["coeff"])].append(row)
    assert len(groups) == 13
    for rows in groups.values():
        assert sorted(int(row["seed"]) for row in rows) == [0, 1, 2]

    def mean(x, key="formality"):
        return sum(D(row[key]) for row in groups[x]) / 3

    def variance(x):
        return sum((D(row["formality"]) - mean(x)) ** 2 for row in groups[x]) / 3

    valid = [
        x
        for x in sorted(groups)
        if x and mean(x, "ppl") <= D("1.5") * mean(0, "ppl") and mean(x, "repetition") <= D("0.5")
    ]
    spot = max(valid, key=mean)
    shift = mean(spot) - mean(0)
    pooled = ((variance(spot) + variance(0)) / 2).sqrt()
    return spot, shift, shift / pooled


def main():
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    patched = hasattr(r, "standardized_effect")
    digest = hashlib.sha256()
    # Keep unrelated sections fixed with a single synthetic layer and image placeholders.
    unit = r.MetricStat(1, 0)
    layer = [r.SweepPoint(1, unit, unit, r.MetricStat(0, 0), 3)]
    print("Patched" if patched else "Base")
    for suffix, sha in PINS.items():
        path = Path("artifacts") / f"dose_response{suffix}.csv"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == sha, path
        x, shift, ratio = reference(path)
        dose = r.load_dose_curve(path)
        analysis = r.analyze_dose(dose)
        spot = analysis.sweet_spot
        assert spot is not None and spot.x == float(x)
        assert all(p.n_seeds == 3 for p in dose)
        if patched:
            assert math.isclose(
                r.standardized_effect(spot, analysis.baseline), float(ratio), rel_tol=1e-12
            )
        data = r.ReportData(dose, analysis, layer, r.analyze_layers(layer), [])
        field = f"standardized effect {ratio:.3f} (n_seeds=3, baseline n_seeds=3), "
        for card in (r.render_markdown(data, "d", "l"), r.render_html(data, b"d", b"l")):
            assert f"effect shift {shift:.3f}, " in card
            assert card.count(field) == int(patched)
            digest.update(card.replace(field, "").encode() + b"\0")
        print(f"{path.name}  coeff {x:.3f}  shift {shift:.3f}  independent ratio {ratio:.3f}")
    print("Remaining card text SHA-256", digest.hexdigest())


if __name__ == "__main__":
    main()

# Prepared with Codex.
