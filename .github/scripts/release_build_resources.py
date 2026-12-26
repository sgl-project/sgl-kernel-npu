"""Report the current cgroup and visible ancestor limits. Kernel peaks span its lifetime."""

import os
import select
import sys
import time
from pathlib import Path

LIMITS = "cpu.max cpu.cfs_quota_us cpu.cfs_period_us memory.max memory.limit_in_bytes"
USAGE = "memory.current memory.peak memory.events memory.usage_in_bytes memory.max_usage_in_bytes memory.oom_control memory.failcnt"


def read(path):
    try:
        return path.read_text().strip().replace("\n", ",")
    except OSError:
        return "?"


def locate():
    root = Path("/sys/fs/cgroup")
    for line in Path("/proc/self/cgroup").read_text().splitlines():
        _, keys, name = line.split(":", 2)
        for key in set(keys.split(",")) & {"", "cpu", "memory", "cpuacct"}:
            base = root / key if (root / key).exists() else root / keys
            leaf = base / name.lstrip("/") if ".." not in name.split("/") else base
            for node in (leaf, base):
                if str(os.getpid()) in read(node / "cgroup.procs").split(","):
                    yield node.resolve(), base.resolve()
                    break


def visible_memory():
    info = {}
    for line in read(Path("/proc/meminfo")).split(","):
        key, _, value = line.partition(":")
        if key in ("MemTotal", "MemAvailable") and value.split()[:1]:
            amount = value.split()[0]
            if amount.isdigit():
                info[key] = int(amount)
    return info.get("MemTotal"), info.get("MemAvailable")


def system_counts():
    # /proc may include work outside this job. Never attribute a host OOM to this build.
    vm = read(Path("/proc/vmstat")).split(",")
    kills = next((s.split()[-1] for s in vm if s.startswith("oom_kill ")), "?")
    total, available = visible_memory()
    try:
        affinity = len(os.sched_getaffinity(0))
    except (OSError, AttributeError):
        affinity = None
    load = read(Path("/proc/loadavg")).split(" ", 1)[0]
    print(
        f"System view: cpus={os.cpu_count()} affinity={affinity} load1={load} "
        f"MemTotal_kib={total} MemAvailable_kib={available} oom_kill={kills}"
    )


def sample():
    def counter(name):
        return next((read(p / name) for p, _ in groups if (p / name).exists()), "")

    mem = counter("memory.current") or counter("memory.usage_in_bytes")
    ns = counter("cpuacct.usage")
    stat = counter("cpu.stat").split(",")
    cpu = ns or next((s[11:] for s in stat if s.startswith("usage_usec ")), "")
    seconds = int(cpu) / (1e9 if ns else 1e6) if cpu.isdigit() else None
    return seconds, int(mem) if mem.isdigit() else None


def report(stage, sec, cpu, mem, low=None):
    system_counts()
    print(
        f"cgroup {stage} elapsed_s={sec:.2f} peak_1s_cores={cpu} sampled_B={mem} system_min_available_kib={low}"
    )
    for node, base in groups:
        for depth in range(len(node.parts) - len(base.parts) + 1):
            keys = (LIMITS if depth else LIMITS + " " + USAGE).split()
            stats = [f"{k}={read(node/k)}" for k in keys if (node / k).exists()]
            if stats:
                print("cgroup", stage, "depth", depth, *stats, flush=True)
            node = node.parent


def monitor():
    prev, high = sample()
    _, low = visible_memory()
    start = last = time.monotonic()
    peak, next_log = None, 30
    # The build shell owns the write end. EOF closes this loop immediately.
    while not select.select([sys.stdin], [], [], 1)[0]:
        current, memory = sample()
        _, available = visible_memory()
        if available is not None:
            low = min(low, available) if low is not None else available
        if memory is not None:
            high = max(high or 0, memory)
        now = time.monotonic()
        dt = now - last
        if None not in (prev, current) and current >= prev and 0.95 <= dt <= 1.05:
            peak = max(peak or 0, round((current - prev) / dt, 3))
        prev, last = current, now
        if now - start >= next_log:
            report("sample", now - start, peak, high, low)
            next_log += 30
    report("end", time.monotonic() - start, peak, high, low)


try:
    groups = sorted(set(locate()))
except (OSError, ValueError):
    groups = []

try:
    if not groups:
        print("cgroup counters unavailable")
    if "start" in sys.argv:
        report("start", 0, None, sample()[1], visible_memory()[1])
    else:
        monitor()
except Exception:
    print("cgroup counters unavailable", flush=True)
