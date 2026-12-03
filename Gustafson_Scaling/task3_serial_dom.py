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

LOG_PATH = "logs/task3.jsonl"
WORKER_COUNTS = [1, 2, 4, 8]
TRIALS_PER_P = 2


def collision_extract_worker(args: tuple) -> tuple[int, list[tuple[int, int, str]]]:
    worker_id, k1 = args
    seed = get_machine_seed(worker_id)
    candidates = []

    for i in range(k1):
        msg = f"{seed}:{i}".encode("utf-8")
        h = hashlib.sha256(msg).digest()
        h = hashlib.sha256(h).digest()
        prefix = int.from_bytes(h[:4], "big")
        bucket = prefix & 0xFFFFF
        score = int.from_bytes(h[4:8], "big")
        candidates.append((bucket, score, h[:8].hex()))

    return os.getpid(), candidates


def calibrate_k1() -> int:
    print("[Task 3] Calibrating K1 to target ~150s...")
    probe_k = 100_000
    t0 = time.perf_counter_ns()
    collision_extract_worker((0, probe_k))
    elapsed_s = (time.perf_counter_ns() - t0) / 1e9

    rate = probe_k / elapsed_s
    k1 = int(round(rate * 145.0))
    print(f"[Task 3] Probe {probe_k} took {elapsed_s:.2f}s -> Calibrated K1 = {k1}")
    return k1


def centralized_serial_reduce(all_lists: list[list[tuple[int, int, str]]]) -> tuple[int, str]:
    merged = []
    for sub in all_lists:
        merged.extend(sub)

    merged.sort(key=lambda item: (item[0], item[1], item[2]))

    unique_count = 0
    prev_bucket = -1
    prev_score = 0
    cross_corr_acc = 0
    digest = hashlib.sha256()

    for bucket, score, tag in merged:
        if bucket != prev_bucket:
            unique_count += 1
            cross_corr_acc ^= (score ^ prev_score)
            prev_bucket = bucket
            prev_score = score
            if (unique_count & 255) == 0:
                digest.update(f"{bucket}:{score}:{tag}".encode("utf-8"))
        else:
            cross_corr_acc = (cross_corr_acc + (score & 0xFFFF)) & 0xFFFFFFFFFFFFFFFF

    digest.update(f"{unique_count}:{cross_corr_acc}".encode("utf-8"))
    return unique_count, digest.hexdigest()


def run_trial(p: int, trial: int, k1: int, t1_baseline: float | None) -> float:
    ru_before = get_rusage_snapshot()
    t_start_ns = time.perf_counter_ns()

    tasks = [(wid, k1) for wid in range(p)]
    executor = ProcessPoolExecutor(max_workers=p)
    t_setup_ns = time.perf_counter_ns()

    results = list(executor.map(collision_extract_worker, tasks))
    t_parallel_ns = time.perf_counter_ns()
    executor.shutdown(wait=True)

    worker_pids = [r[0] for r in results]
    all_lists = [r[1] for r in results]
    unique_buckets, state_hash = centralized_serial_reduce(all_lists)
    t_end_ns = time.perf_counter_ns()

    ru_after = get_rusage_snapshot()

    t_setup = (t_setup_ns - t_start_ns) / 1e9
    t_parallel = (t_parallel_ns - t_setup_ns) / 1e9
    t_reduce = (t_end_ns - t_parallel_ns) / 1e9
    t_total = (t_end_ns - t_start_ns) / 1e9

    baseline = t_total if (p == 1 and t1_baseline is None) else (t1_baseline or t_total)
    metrics = compute_gustafson_metrics(p, t_total, baseline, t_setup + t_reduce)

    record = {
        "task": "task3_serial_dom",
        "p": p,
        "trial": trial,
        "W_1": k1,
        "W_p": p * k1,
        "W_ratio": p,
        "unique_buckets": unique_buckets,
        "parent_pid": os.getpid(),
        "worker_pids": worker_pids,
        "T_setup_s": round(t_setup, 6),
        "T_parallel_s": round(t_parallel, 6),
        "T_reduce_s": round(t_reduce, 6),
        "T_p_s": round(t_total, 6),
        "state_sha256": state_hash,
        "rusage": compute_rusage_delta(ru_before, ru_after),
        **metrics,
    }
    append_jsonl(LOG_PATH, record)
    print(
        f"[Task 3] p={p} trial={trial} | Tp={t_total:.2f}s | Treduce={t_reduce:.2f}s | "
        f"alpha={metrics['alpha_p']:.5f} | S_scaled={metrics['S_scaled']:.4f}"
    )
    return t_total



def main() -> None:
    global LOG_PATH

    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.smoke:
        print("[Task 3] QUICK TEST MODE - not official results")
        k1 = 500
        worker_counts = [1, 2]
        trials_per_p = 1
        LOG_PATH = "logs/task3_smoke.jsonl"
    else:
        print("[Task 3] OFFICIAL BENCHMARK MODE")
        k1 = calibrate_k1()
        worker_counts = WORKER_COUNTS
        trials_per_p = TRIALS_PER_P
        LOG_PATH = "logs/task3.jsonl"

    t1_times = []

    for p in worker_counts:
        for trial in range(1, trials_per_p + 1):
            baseline = (
                sum(t1_times) / len(t1_times)
                if t1_times else None
            )
            tp = run_trial(p, trial, k1, baseline)

            if p == 1:
                t1_times.append(tp)


if __name__ == "__main__":
    main()
