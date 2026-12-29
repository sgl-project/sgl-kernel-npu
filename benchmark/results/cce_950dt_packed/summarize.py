"""Recompute tables from the NPU replay logs. No accelerator dependencies."""
import csv
import json
import sys
from pathlib import Path
from statistics import mean, median

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
PEAK = 432.5376


def rows(name):
    with (ROOT / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def logs(name):
    return [json.loads(line) for line in (ROOT / name).read_text().splitlines()]


def compressor(label, seeds):
    lengths = list(range(128, 8193, 128))
    data = {n: [] for n in lengths}
    errors = []
    for seed in seeds:
        summary = rows(f"check_{seed}.csv")
        assert [int(r["S"]) for r in summary] == lengths
        assert all(r["path"] != "mm_cce" for r in summary)
        assert [r["path"] for r in summary[:2]] == ["local128", "local256"]
        errors.extend((float(r["max_output_abs"]), float(r["max_cache_abs"])) for r in summary)
        raw = rows(f"check_{seed}_samples.csv")
        assert [(int(r["S"]), int(r["round"])) for r in raw] == [(n, i) for n in lengths for i in range(15)]
        for r in raw:
            n = int(r["S"])
            triple = tuple(float(r[k]) for k in ("mm_cce_us", "mix_us", "previous_us"))
            assert min(triple) > 0 and (n <= 256 or triple[1] == triple[2])
            data[n].append(triple)
    scores = []
    print("set,S,base_us,previous_us,mix_us,speedup,wins,peak_pct,reduction_pct")
    for n, values in data.items():
        base, mix, previous = map(median, zip(*values))
        wins = sum(a > b for a, b, _ in values)
        peak = 100 * 2 * n * 5120 * 1024 / (mix * 1e6 * PEAK)
        if n <= 256:
            print(label, n, "vs dma wins", sum(m < p for _, m, p in values))
        scores.append((base / mix, n, wins))
        print(f"{label},{n},{base:.3f},{previous:.3f},{mix:.3f},{base/mix:.5f},{wins},"
              f"{peak:.3f},{100*(1-mix/previous):.3f}")
    print(label, "wins", sum(w for _, _, w in scores), "min", min(scores),
          "length wins", sum(s > 1 for s, _, _ in scores), "errors", list(map(max, zip(*errors))))


def kernel():
    pairs = rows("paired.csv")
    for batch in ("1", "8"):
        for heads in ("64", "96"):
            values = [r for r in pairs if r["batch"] == batch and r["heads"] == heads]
            assert [int(r["round"]) for r in values] == list(range(50))
            times = [median(float(r[key + "_us"]) for r in values)
                     for key in ("lane", "full", "narrow", "bf16", "fp32")]
            old, new, _, bf, _ = times
            wins = sum(float(r["full_us"]) < float(r["lane_us"]) for r in values)
            print("paired", batch, heads, "old,full,narrow,bf16,fp32,change%,cost%,wins",
                  *(round(v, 4) for v in [*times, 100*(new/old-1), 100*(new/bf-1)]), wins)
    for i, name in enumerate(("lane", "stage", "stage", "lane")):
        r = rows(f"run{i}_{name}.csv")
        assert [(int(x["batch"]), int(x["heads"]), int(x["round"])) for x in r] == [(1, 64, j) for j in range(20)]
        bf, r4, fp = [median(float(x[k + "_us"]) for x in r) for k in ("bf16", "r4", "fp32")]
        print(i, name, "bf16,r4,fp32,overhead%", *(round(x, 4) for x in (bf, r4, fp, 100*(r4/bf-1))))
    for name in ("lane", "stage"):
        loops = ROOT / (name + ".loops")
        if name == "lane" and not loops.exists():
            loops = ROOT / "../cce_950dt_lane/lane.loops"
        print(name, "last three VLOOP lengths", [int(line.split("#")[1].split(",")[0])
                                                for line in loops.read_text().splitlines()[-3:]])


def layers():
    for model in ("GLM-5.3-Flash-w8a8", "Kimi-K3-w4a8"):
        for label, count in [("s", 16384), ("r", 16384), ("hold", 8192)]:
            if label == "hold" and model.startswith("Kimi"):
                continue
            tail = label + "_" + model + ".jsonl"
            def previous(mode):
                path = mode + tail
                return logs(path if (ROOT / path).exists() else "../cce_950dt_lane/" + path)

            wide, narrow, stage = previous("lane"), previous("narrow"), logs("stage" + tail)
            assert len(wide) == len(narrow) == len(stage)
            assert [r["step"] for r in stage] == [0, 31, 127, *range(255, count, 256)]
            for a, b, c in zip(wide, narrow, stage):
                assert a["history_exact"] and b["history_exact"] and c["history_exact"]
                for key in ("step", "heads", "ref_state_vs_fp32_rel_l2", "ref_out_vs_fp32_rel_l2"):
                    assert a[key] == b[key] == c[key]
                assert c["narrow"] == (label != "r" or c["step"] < 256)
                if label != "r" or c["step"] < 256:
                    assert {k: v for k, v in c.items() if k != "narrow"} == b
            for field in ("state", "out"):
                k = field + "_vs_fp32_rel_l2"
                print(model, label, field, "full,narrow,adaptive,adaptive-mean,max %",
                      *(round(100*x, 6) for x in (wide[-1][k], narrow[-1][k], stage[-1][k],
                                                 mean(r[k] for r in stage), max(r[k] for r in stage))))


if __name__ == "__main__":
    compressor("check", [17, 209, 993])
    compressor("held", [83, 447, 1201])
    kernel()
    layers()
