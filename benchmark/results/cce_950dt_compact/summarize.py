"""Recompute tables from the NPU replay logs. No accelerator dependencies."""
import csv
import json
import sys
from pathlib import Path
from statistics import median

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
        errors.extend((float(r["max_output_abs"]), float(r["max_cache_abs"])) for r in summary)
        raw = rows(f"check_{seed}_samples.csv")
        assert [(int(r["S"]), int(r["round"])) for r in raw] == [(n, i) for n in lengths for i in range(15)]
        for r in raw:
            n = int(r["S"])
            triple = tuple(float(r[k]) for k in ("mm_cce_us", "mix_us", "previous_us"))
            assert min(triple) > 0 and (n <= 1024 or triple[1] == triple[2])
            data[n].append(triple)
    scores = []
    print("set,S,base_us,previous_us,mix_us,speedup,wins,peak_pct,reduction_pct")
    for n, values in data.items():
        base, mix, previous = map(median, zip(*values))
        wins = sum(a > b for a, b, _ in values)
        peak = 100 * 2 * n * 5120 * 1024 / (mix * 1e6 * PEAK)
        scores.append((base / mix, n, wins))
        print(f"{label},{n},{base:.3f},{previous:.3f},{mix:.3f},{base/mix:.5f},{wins},"
              f"{peak:.3f},{100*(1-mix/previous):.3f}")
    print(label, "wins", sum(w for _, _, w in scores), "min", min(scores),
          "length wins", sum(s > 1 for s, _, _ in scores), "errors", list(map(max, zip(*errors))))


def kda():
    for prefix in ("", "repeat_"):
        before, after = [rows(prefix + mode + ".csv") for mode in ("original", "final")]
        for batch in ("1", "8"):
            for heads in ("64", "96"):
                def timing(source, field):
                    case = [r for r in source if r["batch"] == batch and r["heads"] == heads]
                    assert [int(r["round"]) for r in case] == list(range(20))
                    return median(float(r[field]) for r in case)

                old = timing(before, "r4_us")
                new, bf, fp = [timing(after, key + "_us") for key in ("r4", "bf16", "fp32")]
                print(prefix + "kda", batch, heads, "old,new,bf16,fp32,drop%,cost%",
                      *(round(x, 4) for x in (old, new, bf, fp, 100*(1-new/old), 100*(new/bf-1))))
    for model in ("Kimi-K3-w4a8", "GLM-5.3-Flash-w8a8"):
        suffix = "_" + model + ".jsonl"
        baseline = "original4" if (ROOT / ("original4" + suffix)).exists() else "../cce_950dt_residue/fast4"
        for before, after, count in ((baseline, "final4", 16384),
                                     ("text_original", "text_final", 4096)):
            old, new = logs(before + suffix), logs(after + suffix)
            assert [r["step"] for r in new] == [0, 31, 127, *range(255, count, 256)]
            assert len(old) == len(new)
            for a, b in zip(old, new):
                assert a["step"] == b["step"] and a["history_exact"] and b["history_exact"]
                assert a["ref_state_vs_fp32_rel_l2"] == b["ref_state_vs_fp32_rel_l2"]
            for field in ("state", "out"):
                key = field + "_vs_fp32_rel_l2"
                print(model, count, field, "BF16,old,new,max-new (%)",
                      *(round(100*x, 6) for x in (new[-1]["ref_" + key], old[-1][key],
                                                 new[-1][key], max(r[key] for r in new))))
        records = logs(("clean" if (ROOT / ("clean" + suffix)).exists() else "timing") + suffix)
        for bits in (0, 4):
            times = [r["cce_us"] for r in records if "sample" in r and r["residual_bits"] == bits
                     and not r["dither"] and r["cache_dtype"] == "torch.bfloat16"]
            assert len(times) == 15
            print(model, "first-layer us", bits, median(times))


if __name__ == "__main__":
    compressor("check", [17, 209, 993])
    compressor("held", [83, 447, 1201])
    kda()
