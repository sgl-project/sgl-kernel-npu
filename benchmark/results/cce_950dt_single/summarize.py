"""Summarize paired replay samples and compare persistent KDA state dtypes."""
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SEEDS = (17, 209, 993)
PEAK = 32 * 1.65 * 4096 * 2 / 1000


def read(name):
    with (ROOT / name).open(newline="") as f:
        return list(csv.DictReader(f))


def compute(prefix):
    timings = defaultdict(list)
    modes = {}
    for seed in SEEDS:
        stem = f"{prefix}_{seed}"
        recorded = read(stem + ".csv")
        assert [int(r["S"]) for r in recorded] == list(range(128, 8193, 128))
        for row in recorded:
            mode = row.get("path", prefix)
            assert modes.setdefault(int(row["S"]), mode) == mode
        pairs = read(stem + "_samples.csv")
        assert len(pairs) == 960
        assert {(int(r["S"]), int(r["round"])) for r in pairs} == {
            (s, i) for s in modes for i in range(15)}
        for row in pairs:
            timings[int(row["S"])].append((float(row["mm_cce_us"]), float(row["mix_us"])))
    result = {}
    for s, samples in sorted(timings.items()):
        base, mix = map(statistics.median, zip(*samples))
        tf = 2 * s * 5120 * 1024 / (mix * 1e6)
        result[s] = dict(S=s, mode=modes[s], mm_cce_us=round(base, 4), mix_us=round(mix, 4),
                         speedup=round(base / mix, 5), paired_wins=sum(a > b for a, b in samples),
                         TF_s=round(tf, 3), peak_percent=round(tf * 100 / PEAK, 3))
    return result


def drift():
    for p in sorted(ROOT.glob("long_*.jsonl")):
        def records(path):
            return [json.loads(line) for line in path.read_text().splitlines()]

        bf = records(p)
        fp = records(p.with_name(p.name.replace("long_", "fp32_")))
        assert len(bf) == len(fp) == 67
        for a, b in zip(bf, fp):
            assert a["step"] == b["step"] and a["history_exact"] and b["history_exact"]
            assert a["ref_state_vs_fp32_rel_l2"] == b["ref_state_vs_fp32_rel_l2"]
            if a["step"] + 1 in (128, 4096, 8192, 16384):
                print(a["model"], a["step"] + 1, "state BF16/FP32 and output BF16/FP32 vs FP32 split",
                      *(row[k + "_vs_fp32_rel_l2"] for k in ("state", "out") for row in (a, b)))
        print("max BF16 output relative error vs FP32", max(r["out_vs_fp32_rel_l2"] for r in bf))


if __name__ == "__main__":
    report = compute("schedule")
    repeat = compute("repeat/schedule")
    stripe = compute("stripe")
    guarded = read("guarded_909.csv")
    assert [int(r["S"]) for r in guarded] == list(report)
    hits = 0
    for row in guarded:
        s = int(row["S"])
        opt = all(t[s]["speedup"] >= 1.01 and t[s]["paired_wins"] >= 36 for t in (report, repeat))
        assert row["path"] == (report[s]["mode"] if opt else "mm_cce")
        hits += opt and float(row["speedup"]) > 1
        report[s].update(repeat_us=repeat[s]["mix_us"], repeat_speedup=repeat[s]["speedup"],
                         stripe_us=stripe[s]["mix_us"], guarded=row["path"])
    print("guarded wins excluding fallback", hits)
    losses = [s for s, r in report.items() if r["speedup"] <= 1]
    print("wins", len(report) - len(losses), "non-wins", losses)
    for s in (128, 256, 384, 512, 1024, 1536, 2048, 3072, 4096, 6144, 8192):
        print(*report[s].values())
    with (ROOT / "summary.csv").open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=next(iter(report.values())), lineterminator="\n")
        out.writeheader()
        out.writerows(report.values())
    drift()
