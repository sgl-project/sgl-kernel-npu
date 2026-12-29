"""Compare isolated loopback SGLang /generate runs from identical input IDs.

Run once per server configuration. Use the same checkpoint, sampling and
draft settings and a fresh server for each run. Disable prefix caching or
hold the cache policy and prompt order fixed. Plain stdlib; no model import.
"""

import argparse
import concurrent.futures
import http.client
import json
import statistics
import time
from pathlib import Path


def consume(events, started):
    ids, metadata = [], {}
    first_time = first_tokens = last_time = None
    done = False
    for stamp, obj in events:
        if "error" in obj:
            raise RuntimeError(obj["error"])
        meta = obj.get("meta_info", {})
        metadata.update(meta)
        chunk = obj.get("output_ids") or []
        n = meta.get("completion_tokens")
        if n is not None and n > len(ids):
            if len(chunk) == n and chunk[:len(ids)] == ids:
                ids = list(chunk)
            elif len(chunk) + len(ids) == n:
                ids.extend(chunk)
            else:
                raise ValueError("missing output IDs or inconsistent token counts")
            if first_time is None:
                first_time, first_tokens = stamp, n
            last_time = stamp
        reason = meta.get("finish_reason")
        if reason is not None:
            if isinstance(reason, dict) and reason.get("type") == "abort":
                raise RuntimeError(reason)
            done = True
    if not done or not ids or len(ids) != metadata.get("completion_tokens"):
        raise ValueError("incomplete stream")
    # Exclude the entire first chunk, since it may contain several tokens.
    tail = len(ids) - first_tokens
    return dict(output_ids=ids, first_chunk_tokens=first_tokens,
                ttft_ms=1000 * (first_time - started),
                tpot_ms=1000 * (last_time - first_time) / tail if tail else None,
                correct=metadata.get("spec_num_correct_drafts"),
                proposed=metadata.get("spec_num_proposed_drafts"),
                verifies=metadata.get("spec_verify_ct"))


def generate(port, prompt, length):
    body = json.dumps(dict(input_ids=prompt, stream=True, sampling_params=dict(
        temperature=0, max_new_tokens=length, ignore_eos=True)))
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
    try:
        start = time.perf_counter()
        conn.request("POST", "/generate", body, {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"generate failed with HTTP {response.status}")

        def events():
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    break
                yield time.perf_counter(), json.loads(data)

        result = consume(events(), start)
        if len(result["output_ids"]) != length:
            raise ValueError("unexpected output length")
        return result
    finally:
        conn.close()


def validate_gold(prompts, gold, length):
    if not isinstance(gold, list) or len(gold) != len(prompts) or not all(
        isinstance(g, list) and 0 < len(g) <= length
        and all(type(t) is int and t >= 0 for t in g) for g in gold
    ):
        raise ValueError("expected one nonempty reference token prefix per prompt within budget")


def summary(rows, elapsed, baseline=None, gold=None):
    tpots = [r["tpot_ms"] for r in rows if r["tpot_ms"] is not None]
    measured = [r for r in rows if r["proposed"] and r["correct"] is not None]
    for row in rows:
        c, p = row["correct"], row["proposed"]
        if c is None and p is None:
            continue
        if type(c) is not int or type(p) is not int or not 0 <= c <= p:
            raise ValueError("invalid speculative counters")
    proposed = sum(r["proposed"] for r in measured)
    correct = sum(r["correct"] for r in measured)
    tokens = sum(len(r["output_ids"]) for r in rows)
    result = dict(requests=len(rows), generated_tokens=tokens, elapsed_s=elapsed,
                  output_tokens_per_s=tokens / elapsed,
                  median_tpot_ms=statistics.median(tpots) if tpots else None,
                  tpot_samples=len(tpots), speculative_requests=len(measured),
                  correct_drafts=correct, proposed_drafts=proposed,
                  acceptance_rate=correct / proposed if proposed else None)
    if gold is not None:
        validate_gold(rows, gold, min(len(row["output_ids"]) for row in rows))
        matched = sum(row["output_ids"][:len(ref)] == ref for row, ref in zip(rows, gold))
        result["gold_prefix_accuracy"] = matched / len(rows)
        result["gold_prefix_matches"] = matched
    if baseline is not None:
        if len(rows) != len(baseline) or any(
            a["input_ids"] != b["input_ids"] or len(a["output_ids"]) != len(b["output_ids"])
            for a, b in zip(rows, baseline)
        ):
            raise ValueError("different inputs or generation budgets")
        result["exact_sequences"] = sum(a["output_ids"] == b["output_ids"]
                                        for a, b in zip(rows, baseline))
        result["token_agreement"] = sum(
            x == y for a, b in zip(rows, baseline)
            for x, y in zip(a["output_ids"], b["output_ids"])
        ) / tokens
        # Position agreement can hide early divergence followed by a
        # common suffix. null means no mismatch within this decode budget.
        result["first_mismatch_0based"] = [
            next((i for i, (x, y) in enumerate(zip(a["output_ids"], b["output_ids"])) if x != y), None)
            for a, b in zip(rows, baseline)
        ]
    return result


def compare_runs(rows, elapsed, baseline, gold=None):
    """Recompute both arms from raw requests, including counter coverage."""
    prior = baseline["rows"]
    base = summary(prior, baseline["summary"]["elapsed_s"], gold=gold)
    result = summary(rows, elapsed, prior, gold)
    paired = [(a["tpot_ms"], b["tpot_ms"]) for a, b in zip(rows, prior)
              if a["tpot_ms"] is not None and b["tpot_ms"] is not None]
    # Compare rates only on matched requests with proposals on both sides.
    eligible = [(a, b) for a, b in zip(rows, prior) if a["proposed"] and b["proposed"]]

    def rate(arm):
        return sum(pair[arm]["correct"] for pair in eligible) / sum(pair[arm]["proposed"] for pair in eligible)

    result["vs_baseline"] = dict(
        throughput_ratio=result["output_tokens_per_s"] / base["output_tokens_per_s"],
        tpot_pairs=len(paired),
        median_paired_tpot_delta_ms=statistics.median(x - y for x, y in paired) if paired else None,
        speculative_pairs=len(eligible),
        acceptance_delta_pp=100 * (rate(0) - rate(1)) if eligible else None,
        accuracy_delta_pp=100 * (result["gold_prefix_accuracy"] - base["gold_prefix_accuracy"])
        if gold is not None else None,
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("prompts", type=Path, help="JSON array of prompt token-ID arrays")
    parser.add_argument("output", type=Path)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--length", type=int, default=128)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--gold", type=Path, help="JSON array of answer token prefixes in prompt order")
    args = parser.parse_args()
    if args.concurrency < 1 or args.length < 1:
        parser.error("length and concurrency must be positive")
    prompts = json.loads(args.prompts.read_text())
    if not isinstance(prompts, list) or not prompts or not all(isinstance(p, list) and p and
                              all(type(i) is int and i >= 0 for i in p) for p in prompts):
        parser.error("expected nonempty prompt ID arrays")
    baseline = json.loads(args.baseline.read_text()) if args.baseline else None
    gold = json.loads(args.gold.read_text()) if args.gold else None
    if args.gold:
        validate_gold(prompts, gold, args.length)
    if args.baseline:
        if not baseline or baseline["concurrency"] != args.concurrency or baseline.get("gold") != gold:
            parser.error("baseline concurrency or answer labels differ")
        if [r["input_ids"] for r in baseline["rows"]] != prompts or any(
                len(r["output_ids"]) != args.length for r in baseline["rows"]):
            parser.error("different inputs or generation budgets")
    if args.output.exists():
        parser.error("output file already exists")
    generate(args.port, prompts[0], args.length)
    with concurrent.futures.ThreadPoolExecutor(args.concurrency) as pool:
        start = time.perf_counter()
        futures = [pool.submit(generate, args.port, p, args.length) for p in prompts]
        rows = [dict(input_ids=p, **future.result()) for p, future in zip(prompts, futures)]
        elapsed = time.perf_counter() - start
    report = compare_runs(rows, elapsed, baseline, gold) if baseline else summary(rows, elapsed, gold=gold)
    with args.output.open("x") as f:
        json.dump(dict(rows=rows, gold=gold, concurrency=args.concurrency, summary=report), f, indent=2)
    print(json.dumps(report))
