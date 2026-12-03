import json
import sys
from pathlib import Path

LOG_FILES = [
    "logs/task1.jsonl",
    "logs/task2.jsonl",
    "logs/task3.jsonl",
    "logs/task4.jsonl",
]
MIN_CUMULATIVE_SECONDS = 5700.0


def load_records(path_str: str) -> list[dict]:
    path = Path(path_str)
    if not path.exists():
        raise FileNotFoundError(f"Missing required log file: {path_str}")
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Corrupt JSON in {path_str}:{line_num}: {exc}") from exc
            required_keys = {
                "task", "p", "W_ratio", "parent_pid", "worker_pids",
                "T_setup_s", "T_parallel_s", "T_reduce_s", "T_p_s",
                "alpha_p", "E_weak", "S_scaled", "state_sha256", "rusage"
            }
            missing = required_keys - set(rec.keys())
            if missing:
                raise ValueError(f"Missing keys {missing} in {path_str}:{line_num}")
            records.append(rec)
    if not records:
        raise ValueError(f"Log file {path_str} is empty")
    return records


def verify_task4_hashes(task4_records: list[dict]) -> None:
    by_p = {}
    for rec in task4_records:
        by_p.setdefault(rec["p"], {})[rec["mode"]] = rec["state_sha256"]

    for p, modes in sorted(by_p.items()):
        ipc_hash = modes.get("ipc_pool_map")
        shm_hash = modes.get("shared_memory")
        if not ipc_hash or not shm_hash:
            raise ValueError(f"Task 4 missing IPC or SharedMemory record for p={p}")
        if ipc_hash != shm_hash:
            raise AssertionError(
                f"Task 4 hash mismatch at p={p}: IPC={ipc_hash} != SHM={shm_hash}"
            )


def main() -> None:
    all_records = []
    for lf in LOG_FILES:
        recs = load_records(lf)
        all_records.extend(recs)
        if lf.endswith("task4.jsonl"):
            verify_task4_hashes(recs)

    total_seconds = sum(r["T_p_s"] for r in all_records)

    header = (
        f"{'Task':<20} | {'Mode':<13} | {'p':>2} | {'W(p)/W1':>7} | "
        f"{'Tp (s)':>9} | {'alpha_p':>9} | {'E_weak':>8} | {'S_scaled':>8}"
    )
    sep = "-" * len(header)
    print(sep)
    print(header)
    print(sep)

    for r in all_records:
        mode = r.get("mode", "standard")
        print(
            f"{r['task']:<20} | {mode:<13} | {r['p']:>2} | {r['W_ratio']:>7} | "
            f"{r['T_p_s']:>9.2f} | {r['alpha_p']:>9.5f} | {r['E_weak']:>8.4f} | "
            f"{r['S_scaled']:>8.4f}"
        )

    print(sep)
    print(f"Total Validated Trials : {len(all_records)}")
    print(f"Task 4 Hash Consistency: PASSED (IPC == SharedMemory for all p)")
    print(f"Cumulative Runtime     : {total_seconds:.2f} s ({total_seconds / 60.0:.2f} min)")

    if total_seconds < MIN_CUMULATIVE_SECONDS:
        print(
            f"STATUS: FAILED - Runtime below 5700s threshold "
            f"({MIN_CUMULATIVE_SECONDS - total_seconds:.2f}s short)",
            file=sys.stderr,
        )
        sys.exit(1)

    print("STATUS: PASSED - All telemetry, hash, and 95-minute gates satisfied.")


if __name__ == "__main__":
    main()