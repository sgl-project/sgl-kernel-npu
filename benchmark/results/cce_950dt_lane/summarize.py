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
        assert [r["path"] for r in summary[:2]] == ["dma128", "dma256"]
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
            print(label, n, "vs mini wins", sum(m < p for _, m, p in values))
        scores.append((base / mix, n, wins))
        print(f"{label},{n},{base:.3f},{previous:.3f},{mix:.3f},{base/mix:.5f},{wins},"
              f"{peak:.3f},{100*(1-mix/previous):.3f}")
    print(label, "wins", sum(w for _, _, w in scores), "min", min(scores),
          "length wins", sum(s > 1 for s, _, _ in scores), "errors", list(map(max, zip(*errors))))


def kernel():
    for dev, name in enumerate(("narrow", "lane")):
        for first, second in ((f"warm{dev}_old", name), (f"reverse{dev}_old", f"reverse{dev}_{name}")):
            before, after = [rows(s + ".csv") for s in (first, second)]
            for batch in ("1", "8"):
                for heads in ("64", "96"):
                    def timing(source, field):
                        case = [r for r in source if r["batch"] == batch and r["heads"] == heads]
                        assert [int(r["round"]) for r in case] == list(range(20))
                        return median(float(r[field]) for r in case)

                    old = timing(before, "r4_us")
                    new, bf, fp = [timing(after, k + "_us") for k in ("r4", "bf16", "fp32")]
                    print(second, batch, heads, "old,new,bf16,fp32,drop%,cost%",
                          *(round(v, 4) for v in (old, new, bf, fp, 100*(1-new/old), 100*(new/bf-1))))


def layer():
    for model in ("GLM-5.3-Flash-w8a8", "Kimi-K3-w4a8"):
        suffix = "_" + model + ".jsonl"
        for kind, previous in (("s", "final4"), ("r", "repeat_final")):
            baseline = "old" + kind + suffix
            if not (ROOT / baseline).exists():
                baseline = "../cce_950dt_phase/" + previous + suffix
            ref = logs(baseline)
            assert [r["step"] for r in ref] == [0, 31, 127, *range(255, 16384, 256)]
            for mode in ("lane", "narrow"):
                data = logs(mode + kind + suffix)
                assert len(data) == len(ref)
                for r, s in zip(ref, data):
                    assert r["history_exact"] and s["history_exact"]
                    for key in ("step", "heads", "ref_state_vs_fp32_rel_l2", "ref_out_vs_fp32_rel_l2"):
                        assert r[key] == s[key]
                    if mode == "lane":
                        assert r == s
                for field in ("state", "out"):
                    key = field + "_vs_fp32_rel_l2"
                    v = [r[key] for r in data]
                    print(model, kind, mode, field, "bf16,final,mean,max %",
                          *(round(100*x, 6) for x in (data[-1]["ref_" + key], v[-1], mean(v), max(v))))


        timing = [r for r in logs("timing" + suffix) if "sample" in r]
        assert [r["sample"] for r in timing] == list(range(15))
        assert all(r["residual_bits"] == 4 for r in timing)
        print(model, "layer us split / R4", *(round(median(r[k] for r in timing), 3)
                                              for k in ("split_us", "cce_us")))

    a, b = [logs(m + "hold_GLM-5.3-Flash-w8a8.jsonl") for m in ("lane", "narrow")]
    for values in (a, b):
        assert [r["step"] for r in values] == [0, 31, 127, *range(255, 8192, 256)]
        assert all(r["history_exact"] for r in values)
    for k in ("out_vs_fp32_rel_l2", "state_vs_fp32_rel_l2"):
        assert all(r["ref_" + k] == s["ref_" + k] for r, s in zip(a, b))
        for name, values in zip(("lane", "narrow"), (a, b)):
            x = [r[k] for r in values]
            print("GLM shuffled", name, k, "final,mean,max %", *(round(100*v, 6) for v in (x[-1], mean(x), max(x))))


if __name__ == "__main__":
    compressor("check", [17, 209, 993])
    compressor("held", [83, 447, 1201])
    kernel()
    layer()
