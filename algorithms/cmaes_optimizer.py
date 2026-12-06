import os
import cma
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from morphing_udp import (
    udp,
    NUM_MODE_PARAMETERS,
    NUM_BIASES,
    NUM_WEIGHTS,
    MASK_CENTRES,
)

PRIMARY_SOURCE = "final_results\parallel_differential_evolution_rover.npy"
OUTPUT = "final_results/cmaes_optimizer_rover.npy"

RANDOM_SEED = 2048
MAX_WORKERS = os.cpu_count() or 8

INITIAL_SIGMA = 0.05
BASE_POP_SIZE = 40
MAX_ITER_PER_RUN = 250
MAX_RESTARTS = 1

_global_base_rover = None
_global_active_indices = None
_global_lower_bound = None
_global_upper_bound = None


def _init_worker(base_rover, active_indices, lower_b, upper_b):
    global _global_base_rover, _global_active_indices, _global_lower_bound, _global_upper_bound
    _global_base_rover = base_rover.copy()
    _global_active_indices = active_indices
    _global_lower_bound = lower_b
    _global_upper_bound = upper_b


def _evaluate_active_candidate(candidate_active):
    cand_clipped = np.clip(candidate_active, _global_lower_bound, _global_upper_bound)

    full_candidate = _global_base_rover.copy()
    full_candidate[_global_active_indices] = cand_clipped

    fit = udp.fitness(full_candidate)[0]
    return float(fit) if np.isfinite(fit) else 1e9


def resolve_source_file():
    if os.path.isfile(PRIMARY_SOURCE):
        return PRIMARY_SOURCE
    raise SystemExit(f"Source file not found: {PRIMARY_SOURCE}")


def main():
    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
    source_file = resolve_source_file()

    lower_full, upper_full = udp.get_bounds()
    lower_full = np.asarray(lower_full, dtype=float)
    upper_full = np.asarray(upper_full, dtype=float)

    best_full = np.load(source_file, allow_pickle=False).copy()
    initial_fitness = float(udp.fitness(best_full)[0])

    if not np.isfinite(initial_fitness):
        raise SystemExit("Initial fitness is not a finite number.")

    mask_set = set(MASK_CENTRES)
    active_indices = np.array([i for i in range(len(best_full)) if i not in mask_set])

    lower_active = lower_full[active_indices]
    upper_active = upper_full[active_indices]
    x0_active = best_full[active_indices]

    global_best_fitness = initial_fitness
    global_best_full = best_full.copy()
    total_improvements = 0

    print("\n" + "=" * 72)
    print("IPOP-CMA-ES DEEP OPTIMIZER")
    print("=" * 72)
    print(f"Source File         : {source_file}")
    print(f"Initial Fitness     : {initial_fitness:.9f}")
    print(f"Full Dimension      : {len(best_full)} | Active Dimension: {len(active_indices)}")
    print(f"CPU Cores           : {MAX_WORKERS} | Max Restarts (IPOP): {MAX_RESTARTS}")
    print("=" * 72)

    with ProcessPoolExecutor(
        max_workers=MAX_WORKERS,
        initializer=_init_worker,
        initargs=(best_full, active_indices, lower_active, upper_active),
    ) as executor:

        popsize = BASE_POP_SIZE

        for restart_idx in range(MAX_RESTARTS + 1):
            sigma = INITIAL_SIGMA * (1.2 ** restart_idx)

            opts = {
                "bounds": [lower_active, upper_active],
                "seed": RANDOM_SEED + restart_idx * 100,
                "popsize": popsize,
                "maxiter": MAX_ITER_PER_RUN,
                "verbose": -1,
                "tolfun": 1e-10,
                "tolx": 1e-10,
            }

            start_x = global_best_full[active_indices]
            es = cma.CMAEvolutionStrategy(start_x, sigma, opts)
            iteration = 0

            print(f"\n--- Starting Phase/Restart #{restart_idx + 1} (Popsize: {popsize}, Sigma: {sigma:.4f}) ---")

            while not es.stop():
                iteration += 1
                candidates = es.ask()

                fitnesses = list(
                    executor.map(_evaluate_active_candidate, candidates, chunksize=1)
                )

                es.tell(candidates, fitnesses)

                min_gen_fit = min(fitnesses)
                min_gen_idx = fitnesses.index(min_gen_fit)

                if min_gen_fit < global_best_fitness - 1e-6:
                    global_best_fitness = min_gen_fit

                    best_cand_active = np.clip(candidates[min_gen_idx], lower_active, upper_active)
                    global_best_full[active_indices] = best_cand_active
                    total_improvements += 1

                    tmp = OUTPUT + ".tmp.npy"
                    np.save(tmp, global_best_full)
                    os.replace(tmp, OUTPUT)

                    print(
                        f"*** NEW BEST FITNESS: {global_best_fitness:.9f} (Restart {restart_idx + 1}, Iter {iteration}) ***"
                    )

                if iteration % 10 == 0 or min_gen_fit == global_best_fitness:
                    print(
                        f"Restart {restart_idx + 1} | Iter {iteration:3d}/{MAX_ITER_PER_RUN} | "
                        f"Gen Best: {min_gen_fit:.7f} | Global Best: {global_best_fitness:.9f} | "
                        f"Sigma: {es.sigma:.6f}"
                    )

            popsize = int(popsize * 1.5)

    print("\n" + "=" * 72)
    print("IPOP-CMA-ES OPTIMIZATION SUMMARY")
    print("=" * 72)
    print(f"Initial Fitness     : {initial_fitness:.9f}")
    print(f"Best Fitness        : {global_best_fitness:.9f}")
    print(f"Total Improvement   : {initial_fitness - global_best_fitness:.9f}")
    print(f"Successful Improvements: {total_improvements}")
    if total_improvements > 0:
        print(f"Saved File          : {OUTPUT}")
    print("=" * 72)


if __name__ == "__main__":
    main()