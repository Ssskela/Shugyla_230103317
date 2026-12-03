import array
import hashlib
import os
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

LOG_PATH = "logs/task2.jsonl"
WORKER_COUNTS = [1, 2, 4, 8]
TRIALS_PER_P = 2
SWEEPS = 40


def membw_worker(args: tuple) -> tuple[int, str]:
    worker_id, m1, sweeps = args
    seed_int = int(get_machine_seed(worker_id)[:16], 16)

    buf = array.array("Q", ((seed_int + i * 2654435761) & 0xFFFFFFFFFFFFFFFF for i in range(m1)))
    mask = m1 - 1
    stride = 104729

    for s in range(sweeps):
        idx = (seed_int + s * 7919) & mask
        salt = (s + 1) * 0x9E3779B97F4A7C15
        for _ in range(m1):
            val = buf[idx]
            val = ((val ^ salt) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
            buf[idx] = val ^ (val >> 31)
            idx = (idx + stride) & mask

    h = hashlib.sha256()
    step = max(1, m1 // 4096)
    for i in range(0, m1, step):
        h.update(buf[i].to_bytes(8, "little"))

    return os.getpid(), h.hexdigest()


def calibrate_m1() -> int:
    print("[Task 2] Calibrating M1 (power of 2) to target ~150s...")
    probe_m = 1 << 20
    t0 = time.perf_counter_ns()
    membw_worker((0, probe_m, 4))
    elapsed_s = (time.perf_counter_ns() - t0) / 1e9

    time_per_elem_full = (elapsed_s / probe_m) * (SWEEPS / 4.0)
    raw_m1 = int(150.0 / time_per_elem_full)
    power = max(24, round(raw_m1.bit_length() - 1))
    m1 = 1 << power
    print(f"[Task 2] Calibrated M1 = {m1} elements ({(m1 * 8) / (1024**2):.1f} MiB/worker)")
    return m1


def run_trial(p: int, trial: int, m1: int, t1_baseline: float | None) -> float:
    ru_before = get_rusage_snapshot()
    t_start_ns = time.perf_counter_ns()

    tasks = [(wid, m1, SWEEPS) for wid in range(p)]
    executor = ProcessPoolExecutor(max_workers=p)
    t_setup_ns = time.perf_counter_ns()

    results = list(executor.map(membw_worker, tasks))
    t_parallel_ns = time.perf_counter_ns()
    executor.shutdown(wait=True)

    worker_pids = [r[0] for r in results]
    state_hasher = hashlib.sha256()
    for _, h in sorted(results, key=lambda x: x[1]):
        state_hasher.update(h.encode("utf-8"))
    t_end_ns = time.perf_counter_ns()

    ru_after = get_rusage_snapshot()

    t_setup = (t_setup_ns - t_start_ns) / 1e9
    t_parallel = (t_parallel_ns - t_setup_ns) / 1e9
    t_reduce = (t_end_ns - t_parallel_ns) / 1e9
    t_total = (t_end_ns - t_start_ns) / 1e9

    baseline = t_total if (p == 1 and t1_baseline is None) else (t1_baseline or t_total)
    metrics = compute_gustafson_metrics(p, t_total, baseline, t_setup + t_reduce)

    record = {
        "task": "task2_membw",
        "p": p,
        "trial": trial,
        "W_1": m1,
        "W_p": p * m1,
        "W_ratio": p,
        "bytes_allocated_total": p * m1 * 8,
        "parent_pid": os.getpid(),
        "worker_pids": worker_pids,
        "T_setup_s": round(t_setup, 6),
        "T_parallel_s": round(t_parallel, 6),
        "T_reduce_s": round(t_reduce, 6),
        "T_p_s": round(t_total, 6),
        "state_sha256": state_hasher.hexdigest(),
        "rusage": compute_rusage_delta(ru_before, ru_after),
        **metrics,
    }
    append_jsonl(LOG_PATH, record)
    print(
        f"[Task 2] p={p} trial={trial} | Tp={t_total:.2f}s | "
        f"E_weak={metrics['E_weak']:.4f} | S_scaled={metrics['S_scaled']:.4f}"
    )
    return t_total



def main() -> None:
    global LOG_PATH, SWEEPS

    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.smoke:
        print("[Task 2] QUICK TEST MODE - not official results")
        m1 = 1 << 10
        SWEEPS = 2
        worker_counts = [1, 2]
        trials_per_p = 1
        LOG_PATH = "logs/task2_smoke.jsonl"
    else:
        print("[Task 2] OFFICIAL BENCHMARK MODE")
        m1 = calibrate_m1()
        worker_counts = WORKER_COUNTS
        trials_per_p = TRIALS_PER_P
        LOG_PATH = "logs/task2.jsonl"

    t1_times = []

    for p in worker_counts:
        for trial in range(1, trials_per_p + 1):
            baseline = (
                sum(t1_times) / len(t1_times)
                if t1_times else None
            )
            tp = run_trial(p, trial, m1, baseline)

            if p == 1:
                t1_times.append(tp)


if __name__ == "__main__":
    main()
