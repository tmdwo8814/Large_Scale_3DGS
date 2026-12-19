"""Complete-test-set aggregation for the two paper tables."""

import csv
from pathlib import Path
from statistics import mean

STRATEGIES = (("baseline", 0), ("q1", 0), ("q2", 0), ("q3", 0), ("detail", 0),
              ("random", 0), ("random", 1), ("random", 2), ("ours", 0), ("full", 0))
TABLE2 = ("baseline", "random", "detail", "ours", "full")
LABELS = dict(baseline="DA3-GS", random="Random", detail="Detail-only", ours="Ours", full="Full HR")
BUDGET = dict(baseline=0, full=100)


def save_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.part")
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def aggregate(rows, count):
    expected = {(index, method, seed) for index in range(count) for method, seed in STRATEGIES}
    if len(rows) != len(expected) or {(r["index"], r["method"], r["seed"]) for r in rows} != expected:
        raise ValueError("Duplicate or missing targets, methods or seeds")
    scores = {}
    for method, _ in STRATEGIES:
        group = [r for r in rows if r["method"] == method]
        scores[method] = {key: mean(r[key] for r in group) for key in ("psnr", "ssim", "lpips")}
    table1 = []
    for method in ("baseline", "q1", "q2", "q3", "detail"):
        label = {"baseline": "DA3-GS", "detail": "Q4"}.get(method, method.upper())
        result = scores[method]
        table1.append(dict(method=label, hr_pct=BUDGET.get(method, 25), psnr=result["psnr"],
                           delta_psnr=result["psnr"] - scores["baseline"]["psnr"], lpips=result["lpips"]))
    table2 = [dict(method=LABELS[m], hr_pct=BUDGET.get(m, 25), **scores[m]) for m in TABLE2]
    return table1, table2


def report(directory, checkpoint_id, rows=None, latencies=None, count=171):
    # Run-specific directories prevent combining different checkpoints.
    directory = Path(directory) / checkpoint_id
    if rows is not None:
        table1, table2 = aggregate(rows, count)
        save_csv(directory / "per_sample.csv", sorted(rows, key=lambda r: (r["index"], r["method"], r["seed"])))
        save_csv(directory / "table1.csv", table1)
        save_csv(directory / "quality.csv", table2)
    if latencies is not None:
        save_csv(directory / "latency.csv", latencies)
    quality_path = directory / "quality.csv"
    if quality_path.exists():
        latency_path = directory / "latency.csv"
        timing = {}
        if latency_path.exists():
            with latency_path.open(encoding="utf-8") as stream:
                times = list(csv.DictReader(stream))
            timing = {LABELS[m]: mean(float(r["ms"]) for r in times if r["method"] == m)
                      for m in TABLE2}
        with quality_path.open(encoding="utf-8") as stream:
            table2 = list(csv.DictReader(stream))
        if timing:
            for row in table2:
                row["latency_ms"] = timing[row["method"]]
        save_csv(directory / "table2.csv", table2)
    print("Results:", directory, flush=True)
    if rows is not None:
        for name in ("table1.csv", "table2.csv"):
            print(name, (directory / name).read_text(encoding="utf-8"), sep="\n", flush=True)
    return directory
