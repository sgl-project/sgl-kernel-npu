"""Rebuild the 950DT tables from archived graph samples and layer checkpoints."""
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SIZES = list(range(128, 8193, 128))
PEAK = 32 * 1.65 * 4096 * 2 / 1000


def csv_rows(name):
    with (ROOT / name).open(newline="") as src:
        return list(csv.DictReader(src))


def save(name, rows):
    with (ROOT / name).open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def compressor():
    results = []
    modes = {}
    for group, seeds in (("tuned", (17, 209, 993)), ("held", (83, 447, 1201))):
        paired, errors = defaultdict(list), defaultdict(list)
        for seed in seeds:
            name = f"{group}_{seed}"
            rows = csv_rows(name + ".csv")
            assert [int(r["S"]) for r in rows] == SIZES
            for r in rows:
                s = int(r["S"])
                assert modes.setdefault(s, r["path"]) == r["path"] != "mm_cce"
                errors[s].append((float(r["max_output_abs"]), float(r["max_cache_abs"])))
            samples = csv_rows(name + "_samples.csv")
            assert [(int(r["S"]), int(r["round"])) for r in samples] == [
                (size, i) for size in SIZES for i in range(15)]
            for r in samples:
                paired[int(r["S"])].append((float(r["mm_cce_us"]), float(r["mix_us"])))
        current = []
        for s in SIZES:
            base, mix = map(statistics.median, zip(*paired[s]))
            dy, dc = map(max, zip(*errors[s]))
            tf = 2 * s * 5120 * 1024 / (mix * 1.e6)
            current.append(dict(group=group, S=s, tile=modes[s], base_us=round(base, 4),
                                mix_us=round(mix, 4), speedup=round(base/mix, 5),
                                wins=sum(a > b for a, b in paired[s]), TF_s=round(tf, 2),
                                peak_pct=round(100 * tf/PEAK, 2), max_output_abs=dy, max_cache_abs=dc))
        print(group, "winning lengths", sum(r["speedup"] > 1 for r in current),
              "fastest", max(r["speedup"] for r in current),
              "slowest", min(current, key=lambda r: r["speedup"]),
              "paired wins", sum(r["wins"] for r in current))
        results.extend(current)
    save("compressor.csv", results)


def load(name):
    return [json.loads(line) for line in (ROOT / name).read_text().splitlines()]


def kda():
    rows = []
    for model in ("Kimi-K3-w4a8", "GLM-5.3-Flash-w8a8"):
        timings = defaultdict(list)
        for r in load(f"timing_{model}.jsonl"):
            if "sample" not in r:
                continue
            bits = r["residual_bits"]
            mode = (f"fast{bits}" if bits else "dither" if r["dither"] else
                    {"torch.float32": "fp32", "torch.float16": "half", "torch.bfloat16": "base"}[r["cache_dtype"]])
            timings[mode].append(r["cce_us"])
        ref = load(f"base_{model}.jsonl")
        for mode in ("base", "dither", "fast2", "fast4", "half", "fp32"):
            assert len(timings[mode]) == 15
            source = f"{mode}_{model}.jsonl"
            if mode == "fp32":
                source = "../cce_950dt_single/" + source
            data = load(source)
            assert len(data) == len(ref) == 67
            for a, b in zip(data, ref):
                assert a["step"] == b["step"] and a["history_exact"]
                assert abs(a["ref_state_vs_fp32_rel_l2"] - b["ref_state_vs_fp32_rel_l2"]) < 1e-7
            assert data[-1]["step"] == 16383
            rows.append(dict(model=model, mode=mode, layer_us=round(statistics.median(timings[mode]), 3),
                             state_l2=data[-1]["state_vs_fp32_rel_l2"],
                             output_l2=data[-1]["out_vs_fp32_rel_l2"],
                             max_state_l2=max(x["state_vs_fp32_rel_l2"] for x in data),
                             max_output_l2=max(x["out_vs_fp32_rel_l2"] for x in data)))
            print(model, mode, rows[-1]["layer_us"], rows[-1]["state_l2"])
    save("kda.csv", rows)
    samples = defaultdict(list)
    for r in csv_rows("dithbench.csv"):
        samples[r["batch"], r["heads"]].append(r)
    for key, data in samples.items():
        assert len(data) == 20
        print(key, {k: round(statistics.median(float(r[k]) for r in data), 3)
                    for k in data[0] if k.endswith("_us")})


if __name__ == "__main__":
    compressor()
    kda()
