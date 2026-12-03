# ESA Morphing Rovers

This project explores six optimization algorithms for the **ESA SpOC 2 – Morphing Rovers** challenge.

The goal is to find a rover configuration that travels efficiently across different terrains and collects samples. The ESA simulator evaluates rover performance across **30 scenarios on 6 maps**. Each rover has **4 movement modes** controlled by a neural network.

## Algorithms

The project includes six optimization methods:

1. **Hill Climbing** – makes small random changes to improve a rover.
2. **Adaptive Hill Climbing** – adjusts the size of those changes during the search.
3. **Genetic Algorithm** – uses a population, mutation, and crossover.
4. **Small-Step Morphology Search** – refines the rover's terrain-mode parameters.
5. **Parallel Differential Evolution** – searches with a population and evaluates candidates in parallel.
6. **CMA-ES (Covariance Matrix Adaptation Evolution Strategy)** – adapts its search distribution to optimize the rover's parameters, using repeated optimization runs to explore better configurations.

The optimization scripts are organized in `algorithms/` and the project root.

## Results

The results below show the fitness of saved rover configurations evaluated with the ESA simulator. **Lower fitness is better.**

| **Rank** | **Algorithm** | **Fitness** |
| --- | --- | ---: |
| 1 | **CMA-ES** | **2.224466** |
| 2 | Parallel Differential Evolution | 3.743782 |
| 3 | Small-Step Morphology Search | 6.482726 |
| 4 | Genetic Algorithm | 6.613619 |
| 5 | Adaptive Hill Climbing | 7.374997 |
| 6 | Hill Climbing | 7.417877 |

The best saved rover is **`final_results/cmaes_deep_best_rover.npy`**, with a reported fitness of **2.224465609** from `udp.fitness()`.

These numbers compare **saved rover configurations**, not the average performance of each algorithm over repeated runs.

## Project Structure

```text
algorithms/             Optimization scripts and seeds/
analysis/               Scripts for evaluation and comparison
analysis/outputs/       Evaluation data and CSV results
final_results/          Saved rover configurations (.npy)
data/                   ESA maps and coordinates (local only)
morphing_udp.py         ESA simulation code
test_rover.py           Basic simulator test
morphing_description.md ESA challenge description
requirements.txt       Python dependencies
README.md              Project documentation
```

## How to Run

Use **Python 3.11**. In Windows PowerShell, from the project folder:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The ESA input data must be placed in `data/` (`Maps/`, `coordinates.txt`, and `example_rover.npy`).

This folder is not included in GitHub. See `morphing_description.md` for the challenge data information.

If the CPU-specific PyTorch packages cannot be installed directly, use the [official PyTorch installation instructions](https://pytorch.org/get-started/locally/).

To test the simulator and run the evaluation scripts:

```powershell
python test_rover.py
python -m analysis.evaluate_results
python -m analysis.compare_algorithms
python -m analysis.analyze_comparison
```

To verify the saved morphology refinement without starting a new optimization:

```powershell
python -m algorithms.small_step_morphology --verify
```

Full optimization runs can take much longer. Saved `.npy` configurations in `final_results/` are kept separate from experimental trial files.

## Credits

The challenge description and simulation code are provided by the **European Space Agency (ESA), Advanced Concepts Team**, for the **SpOC 2 – Morphing Rovers** challenge.

The optimization methods and comparison scripts are the work in this repository.

Challenge resources: [ESA SpOC2 GitHub](https://github.com/esa/SpOC2).
