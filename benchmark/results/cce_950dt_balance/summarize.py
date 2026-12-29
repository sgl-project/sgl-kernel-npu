"""Recompute medians from aligned graph timings, with no outlier removal."""
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

root = Path(__file__).resolve().parent
seeds = (17, 209, 993)
peak = 32 * 1.65 * 4096 * 2 / 1000


def rows(name):
    with (root / name).open(newline="") as f:
        return list(csv.DictReader(f))


def report(prefix):
    by_length = defaultdict(list)
    for seed in seeds:
        path = f"{prefix}_{seed}"
        seen = set()
        for row in rows(path + "_samples.csv"):
            key = (int(row["S"]), int(row["round"]))
            assert key not in seen and 0 <= key[1] < 15
            seen.add(key)
            by_length[key[0]].append((float(row["mm_cce_us"]), float(row["mix_us"])))
        for row in rows(path + ".csv"):
            assert all((int(row["S"]), i) in seen for i in range(15))
    print(prefix, "S base_us mix_us speedup wins TF/s peak%")
    for n, pairs in sorted(by_length.items()):
        assert len(pairs) == 45
        base, mix = map(statistics.median, zip(*pairs))
        tf = 2 * n * 5120 * 1024 / (mix * 1e6)
        print(n, f"{base:.3f} {mix:.3f} {base/mix:.3f} {sum(a>b for a,b in pairs)} "
                 f"{tf:.2f} {100*tf/peak:.2f}")


if __name__ == "__main__":
    for variant in ("bal", "ch", "wide", "str", "nr", "final"):
        report(variant)
    sweep = rows("all.csv")
    assert [int(r["S"]) for r in sweep] == list(range(128, 8193, 128))
    print("stripe lengths without improvement:", [
        int(r["S"]) for r in sweep if float(r["mix_us"]) >= float(r["mm_cce_us"])])
    routed = rows("route.csv")
    assert [r["S"] for r in routed] == [r["S"] for r in sweep]
    for row in routed:
        n = int(row["S"])
        expected = "narrow" if n == 512 else "stripe" if n % 1024 == 0 else "mm_cce"
        assert row["path"] == expected
    for variant in ("narrow", "stripe", "mm_cce"):
        group = [r for r in routed if r["path"] == variant]
        print(variant, "lengths:", len(group), "median ratios by length:",
              min(float(r["speedup"]) for r in group), max(float(r["speedup"]) for r in group))
    for p in sorted(root.glob("plugin_*.jsonl")):
        data = [json.loads(line) for line in p.read_text().splitlines()]
        checks = [r for r in data if "step" in r]
        timing = [r for r in data if "sample" in r]
        assert [r["step"] for r in checks] == list(range(128))
        assert len(timing) == 15 and all(r["history_exact"] for r in checks)
        print(p.stem, min(r["out_cos"] for r in checks),
              max(r["out_abs"] for r in checks), max(r["state_abs"] for r in checks),
              *(statistics.median(r[key] for r in timing) for key in ("split_us", "cce_us")))
