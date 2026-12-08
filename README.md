# ESA SpOC 2 — Morphing Rovers

Optimization and evaluation of autonomous morphing rovers for the **ESA SpOC 2 (GECCO 2023) Morphing Rovers challenge**.

The objective is to design a rover that travels efficiently across varied terrain to collect samples. A rover has **four morphology modes** and a **neural-network controller** that determines its steering and when to switch modes. The ESA simulator evaluates each configuration on **30 scenarios across six terrain maps** (five scenarios per map).

This repository documents the implementation, optimization, evaluation, and comparison of **eight optimization approaches**. **Lower fitness is better.**

## Optimization Algorithms

1. **Hill Climbing** — improves the initial rover through small random parameter changes.
2. **Adaptive Hill Climbing** — varies the mutation strength while searching for better solutions.
3. **Genetic Algorithm** — explores candidate configurations using evolutionary population-based search.
4. **Small-Step Morphology Search** — locally refines parameters that describe the rover's terrain-adapted forms.
5. **Parallel Differential Evolution** — evaluates population-based candidate updates in parallel.
6. **CMA-ES Optimizer** — adapts a probability distribution to search the rover's continuous parameters.
7. **Terrain Replay Morphology** — uses terrain observations from simulated routes to improve morphology masks.
8. **Imitation Controller** — trains the neural controller using decisions derived from recorded routes, alongside morphology refinement.

Implementation files are located in [`algorithms/`](algorithms/).

## Final Results

| Rank | Algorithm | Fitness ↓ | Improvement over Original ESA Rover |
| ---: | --- | ---: | ---: |
| **1** | **Imitation Controller** | **1.715553522** | **78.5147%** |
| 2 | Terrain Replay Morphology | 2.105077267 | 73.6363% |
| 3 | CMA-ES Optimizer | 2.252997398 | 71.7838% |
| 4 | Parallel Differential Evolution | 3.761159420 | 52.8958% |
| 5 | Small-Step Morphology Search | 6.873684883 | 13.9150% |
| 6 | Genetic Algorithm | 6.981206894 | 12.5684% |
| 7 | Adaptive Hill Climbing | 7.374997139 | 7.6367% |
| 8 | Hill Climbing | 7.417876720 | 7.0997% |

**Best selected rover:** [`final_results/imitation_controller_rover.npy`](final_results/imitation_controller_rover.npy) — **fitness 1.715553522**.

Improvement is calculated relative to the original ESA example rover, whose fitness is **7.984767437**:

`Improvement (%) = 100 × (Original ESA Rover fitness − Algorithm fitness) / Original ESA Rover fitness`

These numbers compare **saved best configurations**, not average algorithm performance over repeated independent runs or a fixed optimization-time budget. Evaluation time is the time needed to assess one saved rover on the 30 scenarios; it is not the total time spent optimizing it.

## Comparison Charts

The following charts are generated from the final results of all eight saved rover configurations. They are displayed directly in this README using the images stored in `analysis/outputs/`.

### Fitness Comparison

Lower fitness indicates better performance. The **Imitation Controller** achieved the best verified fitness, **1.715553522**.

![Fitness comparison of all eight optimization algorithms](analysis/outputs/fitness_comparison.png)

### Improvement over Original ESA Rover

The percentages compare each saved rover configuration with the original ESA example rover (fitness **7.984767437**). The Imitation Controller improved on that baseline by **78.51%**.

![Percentage fitness improvement over Original ESA Rover](analysis/outputs/comparison_summary.png)

### Evaluation Time

Each bar shows the time for **one complete 30-scenario ESA fitness evaluation** of the saved rover, **not** the total runtime of its optimization algorithm.

![ESA fitness evaluation times for the eight saved rover configurations](analysis/outputs/evaluation_time.png)

## Repository Structure

```text
Leonora-Haxhijaj-Morphing-Rovers/
├── algorithms/                 # Eight optimization implementations
│   ├── hill_climbing.py
│   ├── adaptive_hill_climbing.py
│   ├── genetic_algorithm.py
│   ├── small_step_morphology.py
│   ├── parallel_differential_evolution.py
│   ├── cmaes_optimizer.py
│   ├── terrain_replay_morphology.py
│   └── imitation_controller.py
├── analysis/
│   ├── evaluate_results.py     # Re-evaluate saved rovers
│   ├── compare_algorithms.py   # Rank rovers by fitness
│   ├── analyze_comparison.py   # Improvement relative to Original ESA Rover
│   ├── plot_results.py         # Fitness and evaluation-time charts
│   └── outputs/                # Generated CSV tables and charts
├── final_results/             # Saved rover chromosomes (.npy)
├── rover_visualizations/      # Trajectories, masks, modes, efficiency
├── data/                      # ESA input data (local, not in repository)
├── morphing_udp.py            # ESA rover simulator / fitness function
├── morphing_description.md    # Challenge description
├── test_rover.py              # Basic example-rover simulator test
├── requirements.txt           # Python dependencies
└── README.md
```

## Installation

**Recommended environment:** Windows, Python **3.11**, and a CPU-based PyTorch installation (as specified in `requirements.txt`).

From Windows PowerShell:

```powershell
git clone https://github.com/leonorahaxhijaj/Leonora-Haxhijaj-Morphing-Rovers.git
cd Leonora-Haxhijaj-Morphing-Rovers
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
```

## Reproduce the Evaluation and Charts

After installing dependencies and adding the ESA data, run these commands **in order**:

```powershell
python test_rover.py
python -m analysis.evaluate_results
python -m analysis.compare_algorithms
python -m analysis.analyze_comparison
python -m analysis.plot_results
```

`test_rover.py` tests the ESA-provided example rover; it does not evaluate the final Imitation Controller result. The subsequent analysis commands use the saved rover files from `final_results/`.

The analysis pipeline creates or updates these files under `analysis/outputs/`:

| Output file | Description |
| --- | --- |
| `evaluation_results.csv` | Fitness and full-evaluation time for each saved rover |
| `comparison_results.csv` | Fitness ranking and percentage gap to the best result |
| `comparison_summary.csv` | Improvement relative to Original ESA Rover |
| `comparison_summary.png` | Improvement comparison chart |
| `fitness_comparison.png` | Fitness comparison chart |
| `evaluation_time.png` | Time to evaluate each saved rover on 30 scenarios |

### Rover Mode Masks

The four morphology masks used to adapt the rover to different terrain conditions.

![Four rover morphology mode masks](rover_visualizations/rover_modes.png)

### Rover Mode Changes

The active morphology mode (0–3) over simulation steps for each of the 30 scenarios.

![Rover mode changes across 30 ESA scenarios](rover_visualizations/rover_mode_changes.png)

### Rover Mode Efficiency

The efficiency of the rover's active morphology mode throughout each scenario.

![Rover mode efficiency across 30 ESA scenarios](rover_visualizations/rover_mode_efficiency.png)

### Rover Trajectories

The rover's trajectories on the six terrain maps, with five scenarios per map.

![Rover trajectories across six ESA maps and 30 scenarios](rover_visualizations/rover_trajectories.png)

These figures visualize simulated behavior; the numerical fitness values in the results table come from the ESA fitness evaluation.

## Running Optimization Experiments

Optimization scripts can require substantial CPU time and may create or update saved candidate files. Review each script's source and output paths before rerunning it.

## Project Documentation

The complete project report is available in Albanian.

📄 [View Project Documentation (PDF)](documentation/Morphing-Rovers.pdf)

## Acknowledgments

The **Morphing Rovers challenge**, simulation environment, problem definition, and example rover originate from the **European Space Agency (ESA), Advanced Concepts Team**, as part of the **GECCO 2023 Space Optimisation Competition (SpOC 2)**.

The optimization implementations, experiments, analysis scripts, and results documented here are part of this independent project and should not be interpreted as an official ESA competition ranking.

**Official challenge:** https://github.com/esa/SpOC2
