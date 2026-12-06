import os
import time
from concurrent.futures import ProcessPoolExecutor

import cma
import numpy as np
import torch

SOURCE = "final_results/cmaes_optimizer_rover.npy"
OUTPUT_FILE = "final_results/terrain_replay_morphology_rover.npy"
ROUNDS = 12
CANDIDATE_RUNS = 4          
SURROGATE_EVALS = 4000      
START_SIGMA = 0.05
MAX_WORKERS = os.cpu_count() or 4

MASK_PARAMS = 484
MASK_CENTRES = [60, 181, 302, 423]


def _udp():
    torch.set_num_threads(1)
    import morphing_udp as M
    return M


def clean(x, M):
    lo, hi = (np.asarray(b, dtype=float) for b in M.udp.get_bounds())
    x = np.clip(np.asarray(x, dtype=float), lo, hi)
    x[-7:] = np.trunc(x[-7:]) 
    return x


def real_fitness(x):
    M = _udp()
    return float(M.udp.fitness(x)[0])


def record_scenario(args):
    x, m, s = args
    M = _udp()
    udp = M.udp
    rover = M.Rover(x)
    pos = M.SCENARIO_POSITIONS[m][s][0:2]
    sample = M.SCENARIO_POSITIONS[m][s][2:4]
    rover.reset(pos.clone())
    dv = sample - rover.position
    original = dv.norm()
    min_time = original / M.MAX_VELOCITY
    H, W = udp.env.heightmap_sizes[m]
    lo = M.MIN_BORDER_DISTANCE
    views = []
    result = None
    for t in range(M.SIM_TIME_STEPS):
        rover_view, mode_view = udp.env.extract_local_view(rover.position, rover.angle, m)
        views.append(mode_view.numpy().copy())
        rover.update_rover_state(rover_view, mode_view, dv, original)
        dv = sample - rover.position
        dist = dv.norm()
        if not (lo <= rover.position[0] <= W - lo and lo <= rover.position[1] <= H - lo):
            result = (dist / original, M.MAX_TIME / min_time)
            break
        if dist <= M.SAMPLE_RADIUS:
            result = (0, t * M.DELTA_TIME / min_time)
            break
    if result is None:
        result = (dist / original, M.MAX_TIME / min_time)
    fit = float((1 + result[0]) * result[1])
    return np.array(views, dtype=np.float32).reshape(-1, 121), fit


def velocity(F, V, M):
    fn = F.norm(dim=1)[None]
    vn = V.norm(dim=1)[:, None]
    lum = (2 * fn * vn + M.EPS_C) / (fn ** 2 + vn ** 2 + M.EPS_C)
    dist = (2 - (F[None] / fn[..., None] - V[:, None] / vn[..., None]).norm(dim=2)) * 0.5
    metric = (1 - dist * lum.sqrt()) * 2
    return 1 / (1 + metric ** 3)


class Replay:
    def __init__(self, views, scen_fit, masks_ref, M):
        self.M = M
        self.V = torch.tensor(np.concatenate(views))
        sizes = [len(v) for v in views]
        ends = np.cumsum(sizes)
        self.bounds = [np.arange(e - n, e) for n, e in zip(sizes, ends)]
        self.scen_fit = np.asarray(scen_fit)
        self.v_ref = self.speeds(masks_ref)

    def speeds(self, masks):
        F = torch.tensor(np.asarray(masks).reshape(4, 121), dtype=torch.float32)
        with torch.no_grad():
            v = velocity(F, self.V, self.M).numpy()
        best = v.argmax(1)
        out = np.empty(len(v))
        for idx in self.bounds:
            mode, cooldown = 0, 0
            for t in idx:
                out[t] = v[t, mode]
                if cooldown == 0:
                    if best[t] != mode:
                        cooldown = self.M.MODE_COOLDOWN + 1
                    mode = best[t]
                if cooldown > 0:
                    cooldown -= 1
        return out

    def predict(self, masks):
        v_new = self.speeds(masks)
        ratio = [np.mean(self.v_ref[i] / np.maximum(v_new[i], 1e-6)) for i in self.bounds]
        return float(np.mean(self.scen_fit * np.array(ratio)))


def surrogate_cma(args):
    views, scen_fit, x, sigma, seed = args
    M = _udp()
    R = Replay(views, scen_fit, x[:MASK_PARAMS], M)
    es = cma.CMAEvolutionStrategy(x[:MASK_PARAMS], sigma, {
        "CMA_diagonal": True, "popsize": 40, "maxfevals": SURROGATE_EVALS,
        "verbose": -9, "seed": seed, "bounds": [-100, 100]})
    while not es.stop():
        X = [c.copy() for c in es.ask()]
        for c in X:
            c[MASK_CENTRES] = np.maximum(c[MASK_CENTRES], 1e-16)
        es.tell(X, [R.predict(c) for c in X])
    return es.result.xbest


def main():
    M = _udp()
    best = clean(np.load(SOURCE, allow_pickle=False), M)

    with ProcessPoolExecutor(MAX_WORKERS) as ex:
        best_fit = list(ex.map(real_fitness, [best]))[0]
        print(f"Start: {SOURCE}  fitness {best_fit:.9f}")
        saved_fit = float("inf")
        if os.path.exists(OUTPUT_FILE):
            saved_fit = list(ex.map(real_fitness, [np.load(OUTPUT_FILE, allow_pickle=False)]))[0]
            print(f"Existing {OUTPUT_FILE}: fitness {saved_fit:.9f} (kept unless beaten)")
        sigma = START_SIGMA
        for r in range(ROUNDS):
            t0 = time.time()
            jobs = [(best, m, s) for m in range(6) for s in range(5)]
            rec = list(ex.map(record_scenario, jobs))
            views = [v for v, _ in rec]
            scen_fit = [f for _, f in rec]

            runs = [(views, scen_fit, best, sigma, 1000 * r + k) for k in range(CANDIDATE_RUNS)]
            masks = list(ex.map(surrogate_cma, runs))
            candidates = []
            for xm in masks:
                for step in (1.0, 0.5):
                    c = best.copy()
                    c[:MASK_PARAMS] = best[:MASK_PARAMS] + step * (xm - best[:MASK_PARAMS])
                    candidates.append(clean(c, M))
            fits = list(ex.map(real_fitness, candidates))
            i = int(np.argmin(fits))
            print(f"Round {r + 1}/{ROUNDS}: best candidate {fits[i]:.6f} | current best {best_fit:.6f} "
                  f"| {time.time() - t0:.0f} s")
            if fits[i] < best_fit - 1e-9:
                best, best_fit = candidates[i], fits[i]
                if best_fit < saved_fit - 1e-9:
                    tmp = OUTPUT_FILE + ".tmp.npy"
                    np.save(tmp, best)
                    os.replace(tmp, OUTPUT_FILE)
                    saved_fit = best_fit
                    print(f"  New best saved to {OUTPUT_FILE}")
                else:
                    print(f"  New best of this run, but {OUTPUT_FILE} is better ({saved_fit:.6f}); kept")
            else:
                sigma = max(sigma * 0.6, 0.005)

    print(f"Final best fitness: {best_fit:.9f}")
    print(f"Result file: {OUTPUT_FILE} (fitness {saved_fit:.9f})")


if __name__ == "__main__":
    main()
