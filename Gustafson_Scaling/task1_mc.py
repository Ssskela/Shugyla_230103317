import hashlib
import math
import os
import random
import time
import argparse
from concurrent.futures import ProcessPoolExecutor
from telemetry import (
    append_jsonl,
    compute_gustafson_metrics,
    compute_rusage_delta,
    get_machine_seed,
    get_rusage_snapshot,
)

LOG_PATH = "logs/task1.jsonl"
WORKER_COUNTS = [1, 2, 4, 8]
TRIALS_PER_P = 3


def mc_path_integral_worker(args: tuple) -> tuple[int, float, str]:
    worker_id, n_samples, steps = args
    seed_hex = get_machine_seed(worker_id)
    rng = random.Random(int(seed_hex, 16))

    dt = 1.0 / steps
    sqrt_dt = math.sqrt(dt)
    acc = 0.0
    digest = hashlib.sha256(seed_hex.encode("utf-8"))

    for i in range(n_samples):
        x = 0.0
        action = 0.0
        for _ in range(steps):
            dw = rng.gauss(0.0, sqrt_dt)
            x += -0.5 * x * dt + dw
            action += (x * x) * dt
        val = math.exp(-action)
        acc += val
        if (i & 1023) == 0:
            digest.update(f"{acc:.12f}".encode("utf-8"))

    return os.getpid(), acc, digest.hexdigest()


def calibrate_n1(steps: int = 64) -> int:
    print("[Task 1] Calibrating N1 to target 180s - 210s...")
    probe_n = 25_000
    t0 = time.perf_counter_ns()
    mc_path_integral_worker((0, probe_n, steps))
    elapsed_s = (time.perf_counter_ns() - t0) / 1e9

    rate = probe_n / elapsed_s
    target_s = 192.0
    n1 = int(round(rate * target_s))
    print(f"[Task 1] Probe {probe_n} took {elapsed_s:.2f}s -> Calibrated N1 = {n1}")
    return n1


def run_trial(p: int, trial: int, n1: int, steps: int, t1_baseline: float | None) -> float:
    ru_before = get_rusage_snapshot()
    t_start_ns = time.perf_counter_ns()

    tasks = [(wid, n1, steps) for wid in range(p)]
    executor = ProcessPoolExecutor(max_workers=p)
    t_setup_ns = time.perf_counter_ns()

    results = list(executor.map(mc_path_integral_worker, tasks))
    t_parallel_ns = time.perf_counter_ns()
    executor.shutdown(wait=True)

    worker_pids = [r[0] for r in results]
    total_estimate = sum(r[1] for r in results) / (p * n1)
    state_hasher = hashlib.sha256()
    for _, _, h in sorted(results, key=lambda x: x[2]):
        state_hasher.update(h.encode("utf-8"))
    state_hasher.update(f"{total_estimate:.15f}".encode("utf-8"))
    t_end_ns = time.perf_counter_ns()

    ru_after = get_rusage_snapshot()

    t_setup = (t_setup_ns - t_start_ns) / 1e9
    t_parallel = (t_parallel_ns - t_setup_ns) / 1e9
    t_reduce = (t_end_ns - t_parallel_ns) / 1e9
    t_total = (t_end_ns - t_start_ns) / 1e9

    baseline = t_total if (p == 1 and t1_baseline is None) else (t1_baseline or t_total)
    metrics = compute_gustafson_metrics(p, t_total, baseline, t_setup + t_reduce)

    record = {
        "task": "task1_mc",
        "p": p,
        "trial": trial,
        "W_1": n1,
        "W_p": p * n1,
        "W_ratio": p,
        "parent_pid": os.getpid(),
        "worker_pids": worker_pids,
        "T_setup_s": round(t_setup, 6),
        "T_parallel_s": round(t_parallel, 6),
        "T_reduce_s": round(t_reduce, 6),
        "T_p_s": round(t_total, 6),
        "estimate": total_estimate,
        "state_sha256": state_hasher.hexdigest(),
        "rusage": compute_rusage_delta(ru_before, ru_after),
        **metrics,
    }
    append_jsonl(LOG_PATH, record)
    print(
        f"[Task 1] p={p} trial={trial} | Tp={t_total:.2f}s | "
        f"alpha={metrics['alpha_p']:.5f} | E_weak={metrics['E_weak']:.4f} | "
        f"S_scaled={metrics['S_scaled']:.4f}"
    )
    return t_total




def main() -> None:
    global LOG_PATH

    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.smoke:
        print("[Task 1] QUICK TEST MODE - not official results")
        steps = 8
        n1 = 500
        worker_counts = [1, 2]
        trials_per_p = 1
        LOG_PATH = "logs/task1_smoke.jsonl"
    else:
        print("[Task 1] OFFICIAL BENCHMARK MODE")
        steps = 64
        n1 = calibrate_n1(steps=steps)
        worker_counts = WORKER_COUNTS
        trials_per_p = TRIALS_PER_P
        LOG_PATH = "logs/task1.jsonl"

    t1_times = []

    for p in worker_counts:
        for trial in range(1, trials_per_p + 1):
            baseline = (
                sum(t1_times) / len(t1_times)
                if t1_times else None
            )
            tp = run_trial(p, trial, n1, steps, baseline)

            if p == 1:
                t1_times.append(tp)


if __name__ == "__main__":
    main()
