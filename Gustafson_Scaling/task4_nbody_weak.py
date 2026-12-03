        p, t_total, baseline, t_setup + t_reduce
    )

    record = {
        "task": "task4_nbody_weak",
        "mode": "shared_memory",
        "p": p,
        "N_p": n_particles,
        "W_1": n_particles,
        "W_p": n_particles * n_particles,
        "W_ratio": round(
            (n_particles * n_particles)
            / ((n_particles / math.sqrt(p)) ** 2),
            4,
        ),
        "parent_pid": os.getpid(),
        "worker_pids": worker_pids,
        "T_setup_s": round(t_setup, 6),
        "T_parallel_s": round(t_parallel, 6),
        "T_reduce_s": round(t_reduce, 6),
        "T_p_s": round(t_total, 6),
        "state_sha256": final_hash,
        "rusage": compute_rusage_delta(ru_before, ru_after),
        **metrics,
    }
    append_jsonl(LOG_PATH, record)

    print(
        f"[Task 4 - SHM] p={p} N={n_particles} | "
        f"Tp={t_total:.2f}s | hash={final_hash[:12]}"
    )
    return t_total, final_hash


def calibrate_n1() -> int:
    print(
        "[Task 4] Calibrating N1 to target ~155s "
        f"across {TIMESTEPS} timesteps..."
    )

    probe_n = 400
    state = init_particles(probe_n)
    start_ns = time.perf_counter_ns()

    for _ in range(3):
        state = calculate_particle_chunk(0, probe_n, state)

    elapsed_s = (time.perf_counter_ns() - start_ns) / 1e9
    full_probe_s = elapsed_s * (TIMESTEPS / 3.0)

    if full_probe_s <= 0:
        raise RuntimeError("Calibration duration was too small to measure.")

    scale = math.sqrt(155.0 / full_probe_s)
    n1 = max(2, int(round(probe_n * scale)))

    print(f"[Task 4] Calibrated N1 = {n1} particles")
    return n1


def main() -> None:
    global LOG_PATH, TIMESTEPS

    parser = argparse.ArgumentParser(
        description="N-body weak-scaling benchmark (IPC and shared memory)"
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run a small correctness test; results are not official.",
    )
    args = parser.parse_args()

    if args.smoke:
        print("[Task 4] QUICK TEST MODE - not official results")
        n1 = 12
        TIMESTEPS = 2
        worker_counts = [1, 2]
        LOG_PATH = "logs/task4_smoke.jsonl"
    else:
        print("[Task 4] OFFICIAL BENCHMARK MODE")
        worker_counts = WORKER_COUNTS
        LOG_PATH = "logs/task4.jsonl"
        n1 = calibrate_n1()

    t1_ipc = None
    t1_shm = None

    for p in worker_counts:
        n_particles = int(round(math.sqrt(p) * n1))
        init_state = init_particles(n_particles)

        tp_ipc, hash_ipc = run_ipc_mode(
            p, n_particles, init_state, t1_ipc
        )
        if p == 1:
            t1_ipc = tp_ipc

        tp_shm, hash_shm = run_shm_mode(
            p, n_particles, init_state, t1_shm
        )
        if p == 1:
            t1_shm = tp_shm

        if hash_ipc != hash_shm:
            raise AssertionError(
                f"State hash mismatch at p={p}: "
                f"IPC={hash_ipc} vs SHM={hash_shm}"
            )

        print(f"[Task 4] p={p}: IPC and SHM hashes match")


if __name__ == "__main__":
    mp.freeze_support()
    main()
