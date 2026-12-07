import csv
import time
from pathlib import Path

import numpy as np
from morphing_udp import udp

ROOT = Path(__file__).resolve().parent.parent
OUTPUTS = ROOT / "analysis" / "outputs"

ALGORITHMS = [
    ("Hill Climbing", "hill_climbing_rover.npy"),
    ("Adaptive Hill Climbing", "adaptive_hill_climbing_rover.npy"),
    ("Genetic Algorithm", "genetic_algorithm_rover.npy"),
    ("Small-Step Morphology Search", "small_step_morphology_rover.npy"),
    ("Parallel Differential Evolution", "parallel_differential_evolution_rover.npy"),
    ("CMA-ES Optimizer", "cmaes_optimizer_rover.npy"),
    ("Terrain Replay Morphology", "terrain_replay_morphology_rover.npy"),
    ("Imitation Controller", "imitation_controller_rover.npy"),
]


def main():
    lower, upper = (np.asarray(bounds, dtype=float) for bounds in udp.get_bounds())
    integer_count = int(udp.get_nix())
    results = []

    print("ESA Morphing Rovers - Eight Final Algorithms")
    print("Fitness: lower is better")
    print("Evaluation time: one complete evaluation of 30 ESA scenarios")
    print("=" * 65)

    for name, filename in ALGORITHMS:
        source = ROOT / "final_results" / filename

        if not source.is_file():
            raise FileNotFoundError(f"Missing rover: {source}")

        rover = np.load(source, allow_pickle=False)

        if rover.shape != lower.shape or not np.all(np.isfinite(rover)):
            raise ValueError(f"Invalid parameter shape or nonfinite values: {source}")

        if np.any(rover < lower) or np.any(rover > upper):
            raise ValueError(f"Parameters outside ESA bounds: {source}")

        if integer_count and not np.array_equal(
            rover[-integer_count:],
            np.trunc(rover[-integer_count:])
        ):
            rover = rover.copy()
            rover[-integer_count:] = np.trunc(rover[-integer_count:])
            print(f"Integer architecture normalized for {name}")

        start = time.perf_counter()
        fitness = float(udp.fitness(rover)[0])
        seconds = time.perf_counter() - start

        if not np.isfinite(fitness):
            raise ValueError(f"Nonfinite fitness for {name}: {source}")

        results.append({
            "Algorithm": name,
            "Fitness": f"{fitness:.12f}",
            "Evaluation Time (s)": f"{seconds:.6f}",
        })

        print(
            f"{name:<34} "
            f"Fitness: {fitness:.9f} | "
            f"Evaluation: {seconds:.2f} s",
            flush=True
        )

    OUTPUTS.mkdir(parents=True, exist_ok=True)

    output = OUTPUTS / "evaluation_results.csv"

    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=[
            "Algorithm", "Fitness", "Evaluation Time (s)"
        ])
        writer.writeheader()
        writer.writerows(results)

    print(f"\nSaved 8 final results: {output.name}")
    print("No optimized rover .npy files were modified.")


if __name__ == "__main__":
    main()