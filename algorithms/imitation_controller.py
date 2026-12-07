import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

SOURCE = "final_results/terrain_replay_morphology_rover.npy"
OUTPUT_FILE = "final_results/imitation_controller_rover.npy"

HOURS = 10.0
TARGET = 1.70
MEMORY = 4
EPOCHS = 30
BATCH = 128
LEARNING_RATE = 1e-3
MASK_ROUNDS = 6
MASK_STEPS = 200
MASK_LR = 0.003
CODE_WEIGHT = 50.0
ANGLE_GRID = [-0.4, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4]
ANGLE_EVERY = 10
STEER_GAIN = 4.0
PATIENCE = 8
SEED = 0
MAX_WORKERS = os.cpu_count() or 4

MASK_PARAMS = 484
MASK_CENTRES = [60, 181, 302, 423]
ARCHITECTURE = [0, 0, 6, 3, 6, 3, 3]

def _sim():
    torch.set_num_threads(1)
    import morphing_udp as M
    return M

def clean(x, M):
    lo, hi = (np.asarray(b, dtype=float) for b in M.udp.get_bounds())
    x = np.clip(np.asarray(x, dtype=float), lo, hi)
    x[-7:] = np.trunc(x[-7:])
    return x

def official_fitness(x):
    M = _sim()
    return float(M.udp.fitness(x)[0])

CODE, LATCH, ON, UP, DOWN = 1, 1, 2, 3, 4
RESERVED_H2 = [0, LATCH, ON, UP, DOWN]

def steering_entries(net):
    fixed = []

    def row(p, r, values):
        for c in range(p.shape[1]):
            fixed.append((p, (r, c), values.get(c, 0.0)))

    row(net.inp.weight, 0, {2: 1.0})
    fixed.append((net.inp.bias, (0,), 0.0))
    row(net.lin2.weight, 0, {})
    row(net.lin3.weight, 0, {0: 1.0})
    fixed.append((net.lin3.bias, (0,), 0.0))
    row(net.lin4.weight, 0, {0: 1.0})
    row(net.recurr.weight, 0, {LATCH: 1.0})
    fixed.append((net.lin4.bias, (0,), 0.0))
    row(net.lin4.weight, LATCH, {})
    row(net.recurr.weight, LATCH, {LATCH: 1.0, UP: 0.5, DOWN: -0.5})
    fixed.append((net.lin4.bias, (LATCH,), 0.0))
    row(net.lin4.weight, ON, {})
    row(net.recurr.weight, ON, {})
    fixed.append((net.lin4.bias, (ON,), 1.0))
    row(net.lin4.weight, UP, {CODE: 1.0})
    row(net.recurr.weight, UP, {ON: -3.0})
    fixed.append((net.lin4.bias, (UP,), 0.0))
    row(net.lin4.weight, DOWN, {CODE: -1.0})
    row(net.recurr.weight, DOWN, {ON: -3.0})
    fixed.append((net.lin4.bias, (DOWN,), 0.0))
    row(net.output.weight, 1, {0: STEER_GAIN})
    fixed.append((net.output.bias, (1,), 0.0))
    return fixed

def apply_steering(net):
    with torch.no_grad():
        for p, i, v in steering_entries(net):
            p[i] = v

def hidden1(net, V, S):
    x, y = net.conv(V), net.inp(S)
    x, y = net.activation1(x), net.activation2(y)
    x = net.pool1(x)
    x = net.activation3(net.conv2(x))
    x = net.pool2(x).flatten(1)
    return net.activation4(net.lin2(x) + net.lin3(y))

def set_code_exactly(net, FV, FS, code_target):

    with torch.no_grad():
        x, y = net.conv(FV), net.inp(FS)
        x, y = net.activation1(x), net.activation2(y)
        x = net.pool1(x)
        x = net.pool2(net.activation3(net.conv2(x))).flatten(1)
        A = torch.cat([x, y, torch.ones(len(y), 1)], 1).double().numpy()
        w = np.linalg.lstsq(A, code_target.double().numpy(), rcond=None)[0]
        n2 = net.lin2.weight.shape[1]
        net.lin2.weight[CODE] = torch.as_tensor(w[:n2], dtype=torch.float32)
        net.lin3.weight[CODE] = torch.as_tensor(w[n2:-1], dtype=torch.float32)
        net.lin3.bias[CODE] = float(w[-1])

def with_constant_angle(x, angle, M):
    net = M.Controller(x[MASK_PARAMS:])
    with torch.no_grad():
        net.lin2.weight[CODE] = 0
        net.lin3.weight[CODE] = 0
        net.lin3.bias[CODE] = angle / np.pi
    y = x.copy()
    y[MASK_PARAMS:-7] = np.array(net.chromosome[:-7], dtype=float)
    return y

def build_network(masks, M, seed):
    x = np.zeros(MASK_PARAMS + M.NUM_NN_PARAMS + 7)
    x[:MASK_PARAMS] = masks
    x[-7:] = ARCHITECTURE
    net = M.Controller(x[MASK_PARAMS:])
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in net.parameters():
            if p.dim() > 1:
                fan_in = p[0].numel()
                p.copy_(torch.randn(p.shape, generator=g) / np.sqrt(fan_in))
            else:
                p.zero_()
        net.output.weight[0].mul_(0.1)
        net.output.bias[0] = 1.0
        net.lin2.weight[CODE] = 0
        net.lin3.weight[CODE] = 0
        net.lin3.bias[CODE] = 0
    apply_steering(net)
    x[MASK_PARAMS:-7] = np.array(net.chromosome[:-7], dtype=float)
    return clean(x, M)

def record_scenario(args):
    x, m, s = args
    M = _sim()
    udp = M.udp
    rover = M.Rover(x)
    inputs = []
    real_forward = rover.Control.forward

    def recording_forward(landscape, state, past):
        out = real_forward(landscape, state, past)
        inputs.append((landscape.numpy(), state.numpy().copy(), past.numpy().reshape(-1).copy()))
        return out

    rover.Control.forward = recording_forward
    pos = M.SCENARIO_POSITIONS[m][s][0:2]
    sample = M.SCENARIO_POSITIONS[m][s][2:4]
    rover.reset(pos.clone())
    dv = sample - rover.position
    original = dv.norm()
    min_time = original / M.MAX_VELOCITY
    H, W = udp.env.heightmap_sizes[m]
    lo = M.MIN_BORDER_DISTANCE
    mode_views, modes, cooldowns = [], [], []
    result = None
    for t in range(M.SIM_TIME_STEPS):
        rover_view, mode_view = udp.env.extract_local_view(rover.position, rover.angle, m)
        mode_views.append(mode_view.numpy().reshape(-1).copy())
        modes.append(rover.current_mode)
        cooldowns.append(rover.cooldown)
        rover.update_rover_state(rover_view, mode_view, dv, original)
        dv = sample - rover.position
        dist = dv.norm()
        if not (lo <= rover.position[0] <= W - lo and lo <= rover.position[1] <= H - lo):
            result = (float(dist / original), float(M.MAX_TIME / min_time))
            break
        if dist <= M.SAMPLE_RADIUS:
            result = (0.0, float(t * M.DELTA_TIME / min_time))
            break
    if result is None:
        result = (float(dist / original), float(M.MAX_TIME / min_time))
    cooldowns = np.array(cooldowns)
    free = np.nonzero(cooldowns == 0)[0]
    return {
        "first": (inputs[0][0].astype(np.float32), inputs[0][1].copy()),
        "free": free,
        "views": np.stack([inputs[i][0] for i in free]).astype(np.float16),
        "states": np.stack([inputs[i][1] for i in free]).astype(np.float32),
        "pasts": np.stack([inputs[i][2] for i in free]).astype(np.float32),
        "mode_views": np.array(mode_views, dtype=np.float32),
        "modes": np.array(modes),
        "cooldowns": cooldowns,
        "fitness": float((1 + result[0]) * result[1]),
    }

def record_all(x, ex, M):
    routes = list(ex.map(record_scenario, [(x, m, s) for m in range(6) for s in range(5)]))
    for r in routes:
        v = speeds(x[:MASK_PARAMS], r["mode_views"], M).numpy().astype(float)
        r["v_drive"] = v[np.arange(len(v)), r["modes"]]
    return routes

def _speeds_t(F, V, M):
    F = F.reshape(4, 121)
    fn = F.norm(dim=1)[None]
    vn = V.norm(dim=1)[:, None]
    lum = (2 * fn * vn + M.EPS_C) / (fn ** 2 + vn ** 2 + M.EPS_C)
    dist = (2 - (F[None] / fn[..., None] - V[:, None] / vn[..., None]).norm(dim=2)) * 0.5
    metric = (1 - dist * lum.sqrt()) * 2
    return 1 / (1 + metric ** 3)

def speeds(masks, mode_views, M):
    with torch.no_grad():
        return _speeds_t(torch.as_tensor(np.asarray(masks, dtype=np.float32)), torch.as_tensor(mode_views), M)

def switch_values(v, best, v_drive, cooldown_len):
    n = len(v)
    cost = v_drive[:, None] / v
    J = np.zeros((4, cooldown_len + 1))
    gain = np.zeros((n, 4))
    for t in range(n - 1, -1, -1):
        Jn = J
        J = np.empty_like(Jn)
        J[:, 1:] = cost[t][:, None] + Jn[:, :-1]
        wait = cost[t] + Jn[:, 0]
        morph = cost[t] + Jn[best[t], cooldown_len]
        g = morph - wait
        g[best[t]] = 0.0
        gain[t] = g
        J[:, 0] = np.minimum(wait, morph)
    return gain, J[0, 0]

def schedule(best, gain, cooldown_len):
    m, c = 0, 0
    modes = np.empty(len(best), dtype=int)
    for t in range(len(best)):
        modes[t] = m
        if c == 0:
            if gain[t, m] < 0:
                m, c = best[t], cooldown_len
        else:
            c -= 1
    return modes

def plan(masks, routes, M):
    total, plans = 0.0, []
    for r in routes:
        v = speeds(masks, r["mode_views"], M).numpy().astype(float)
        best = v.argmax(1)
        gain, steps = switch_values(v, best, r["v_drive"], M.MODE_COOLDOWN)
        total += r["fitness"] * steps / len(v)
        plans.append((best, gain))
    return total / len(routes), plans

def refit_masks(masks, routes, plans, M):

    V, W, used, morph_at, morph_to = [], [], [], [], []
    offset = 0
    for r, (best, gain) in zip(routes, plans):
        modes = schedule(best, gain, M.MODE_COOLDOWN)
        n = len(modes)
        V.append(r["mode_views"])
        W.append(r["v_drive"] * r["fitness"] / n)
        used.append(modes)
        changes = np.nonzero(modes[1:] != modes[:-1])[0]
        morph_at.append(changes + offset)
        morph_to.append(modes[changes + 1])
        offset += n
    V = torch.as_tensor(np.concatenate(V))
    W = torch.as_tensor(np.concatenate(W).astype(np.float32))
    used = torch.as_tensor(np.concatenate(used))
    morph_at = torch.as_tensor(np.concatenate(morph_at))
    morph_to = torch.as_tensor(np.concatenate(morph_to))
    rows = torch.arange(len(V))
    F = torch.tensor(np.asarray(masks, dtype=np.float32), requires_grad=True)
    opt = torch.optim.Adam([F], lr=MASK_LR)
    for _ in range(MASK_STEPS):
        v = _speeds_t(F, V, M)
        time_spent = (W / v[rows, used]).sum() / len(routes)
        at = v[morph_at]
        penalty = torch.relu(at.max(1).values - at[torch.arange(len(morph_at)), morph_to]).sum()
        opt.zero_grad()
        (time_spent + penalty).backward()
        opt.step()
        with torch.no_grad():
            F[MASK_CENTRES] = F[MASK_CENTRES].clamp(min=1e-16)
    return F.detach().numpy().astype(float)

def cluster_masks(masks, routes, M):

    V = torch.as_tensor(np.concatenate([r["mode_views"] for r in routes]))
    VD = torch.as_tensor(np.concatenate([r["v_drive"] for r in routes]).astype(np.float32))
    W = torch.as_tensor(np.concatenate([np.full(len(r["modes"]), r["fitness"] / len(r["modes"]))
                                        for r in routes]).astype(np.float32))
    F = torch.tensor(np.asarray(masks, dtype=np.float32), requires_grad=True)
    opt = torch.optim.Adam([F], lr=0.01)
    for _ in range(1500):
        t = VD[:, None] / _speeds_t(F, V, M)
        loss = (W * (-torch.logsumexp(-20 * t, 1) / 20)).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            F[MASK_CENTRES] = F[MASK_CENTRES].clamp(min=1e-16)
    return F.detach().numpy().astype(float)

def improve_masks(masks, routes, M, try_clustering):
    best_fit, plans = plan(masks, routes, M)
    starts = [masks]
    if try_clustering:
        starts.append(cluster_masks(masks, routes, M))
    best_masks = masks
    for start in starts:
        m = start
        f, p = plan(m, routes, M)
        for _ in range(MASK_ROUNDS):
            m2 = refit_masks(m, routes, p, M)
            f2, p2 = plan(m2, routes, M)
            if f2 >= f:
                break
            m, f, p = m2, f2, p2
        if f < best_fit:
            best_masks, best_fit, plans = m, f, p
    return best_masks, best_fit, plans

def labels(routes, plans):
    out = {k: [] for k in ("views", "states", "pasts", "target", "weight")}
    for r, (best, gain) in zip(routes, plans):
        f = r["free"]
        modes = r["modes"][f]
        g = gain[f, modes]
        decide = best[f] != modes
        out["views"].append(r["views"])
        out["states"].append(r["states"])
        out["pasts"].append(r["pasts"])
        out["target"].append(np.where(g < 0, 1.0, -1.0))
        out["weight"].append(np.where(decide, np.abs(g) * r["fitness"] / len(r["modes"]), 0.0))
    data = {k: np.concatenate(v) for k, v in out.items()}
    keep = data["weight"] > 0
    return {k: v[keep] for k, v in data.items()}

def train_network(x, data, first, angles, M, seed):
    torch.set_num_threads(MAX_WORKERS)
    net = M.Controller(x[MASK_PARAMS:])
    params = list(net.parameters())
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=LEARNING_RATE)
    n = len(data["target"])
    w = data["weight"] / data["weight"].mean()
    V = torch.as_tensor(data["views"].astype(np.float32)).unsqueeze(1)
    S = torch.as_tensor(data["states"])
    P = torch.as_tensor(data["pasts"])
    Y = torch.as_tensor(data["target"].astype(np.float32))
    Wt = torch.as_tensor(w.astype(np.float32))
    FV = torch.as_tensor(first["views"].astype(np.float32)).unsqueeze(1)
    FS = torch.as_tensor(first["states"])
    code_target = torch.as_tensor((np.asarray(angles) / np.pi).astype(np.float32))
    rng = np.random.default_rng(seed)
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for i in range(0, n, BATCH):
            b = torch.as_tensor(order[i:i + BATCH])
            mode_out, _, _ = net(V[b], S[b], P[b])
            loss = (Wt[b] * torch.relu(1 - Y[b] * mode_out)).mean()
            loss = loss + CODE_WEIGHT * ((hidden1(net, FV, FS)[:, CODE] - code_target) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                for p in params:
                    p.clamp_(-100, 100)
            apply_steering(net)
    set_code_exactly(net, FV, FS, code_target)
    with torch.no_grad():
        mode_out, _, _ = net(V, S, P)
        accuracy = float((Wt * (torch.sign(mode_out) == Y)).sum() / Wt.sum())
        code_error = float((hidden1(net, FV, FS)[:, CODE] - code_target).abs().max() * np.pi)
    torch.set_num_threads(1)
    new = x.copy()
    new[MASK_PARAMS:-7] = np.array(net.chromosome[:-7], dtype=float)
    return clean(new, M), accuracy, code_error

def scenario_plans(masks, routes, M):
    return np.array([plan(masks, [r], M)[0] for r in routes])

def search_angles(current, angles, masks, routes, ex, M):
    best = scenario_plans(masks, routes, M)
    new = np.array(angles, dtype=float)
    for a in ANGLE_GRID:
        trial = scenario_plans(masks, record_all(with_constant_angle(current, a, M), ex, M), M)
        better = trial < best - 0.005
        new[better], best[better] = a, trial[better]
    return new, float(best.mean())

def save_atomic(path, x):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp.npy"
    np.save(tmp, x)
    os.replace(tmp, path)

def parse_args():
    p = argparse.ArgumentParser(description="Imitation Controller Training")
    p.add_argument("--source", default=SOURCE)
    p.add_argument("--output", default=OUTPUT_FILE)
    p.add_argument("--hours", type=float, default=HOURS)
    p.add_argument("--target", type=float, default=TARGET)
    p.add_argument("--workers", type=int, default=MAX_WORKERS)
    p.add_argument("--seed", type=int, default=SEED)
    return p.parse_args()

def main():
    global MAX_WORKERS
    args = parse_args()
    MAX_WORKERS = args.workers
    M = _sim()
    if os.path.abspath(args.output) == os.path.abspath(args.source):
        raise SystemExit("--output must be a different file from --source.")
    t_start = time.time()

    with ProcessPoolExecutor(args.workers) as ex:
        source = clean(np.load(args.source, allow_pickle=False), M)
        source_fit = list(ex.map(official_fitness, [source]))[0]
        print(f"Source: {args.source}  fitness {source_fit:.9f}")
        current = build_network(source[:MASK_PARAMS], M, args.seed)
        best, best_fit, rnd = source.copy(), source_fit, 0
        angles = np.zeros(30)
        best_angles, since_best = angles.copy(), 0

        saved_fit = float("inf")
        if os.path.exists(args.output):
            saved_fit = list(ex.map(official_fitness, [np.load(args.output, allow_pickle=False)]))[0]
            print(f"Existing {args.output}: fitness {saved_fit:.9f} (kept unless beaten)")

        memory = []
        while (time.time() - t_start) / 3600 < args.hours and best_fit > args.target:
            t0 = time.time()
            rnd += 1
            routes = record_all(current, ex, M)
            drive_fit = float(np.mean([r["fitness"] for r in routes]))
            since_best += 1
            if drive_fit < best_fit - 1e-9:
                check = list(ex.map(official_fitness, [current]))[0]
                if check < best_fit - 1e-9:
                    best, best_fit, best_angles, since_best = current.copy(), check, angles.copy(), 0
                    if best_fit < saved_fit - 1e-9:
                        save_atomic(args.output, best)
                        saved_fit = best_fit
                        print(f"  New best {best_fit:.9f} saved to {args.output}")

            if since_best >= PATIENCE and best_fit < source_fit:
                current, angles, since_best = best.copy(), best_angles.copy(), 0
                routes = record_all(current, ex, M)
                print("  No new best for a while: continuing from the best rover")
            masks, plan_fit, plans = improve_masks(current[:MASK_PARAMS], routes, M, try_clustering=(rnd % 10 == 1))
            if rnd % ANGLE_EVERY == 1:
                angles, angle_plan = search_angles(current, angles, masks, routes, ex, M)
                print(f"  Steering angles searched: planned {angle_plan:.6f}, angles {np.round(angles, 2).tolist()}")
            first = {"views": np.stack([r["first"][0] for r in routes]), "states": np.stack([r["first"][1] for r in routes])}
            memory.append(routes)
            memory = memory[-MEMORY:]
            data = [labels(r, plan(masks, r, M)[1]) for r in memory]
            data = {k: np.concatenate([d[k] for d in data]) for k in data[0]}
            current = current.copy()
            current[:MASK_PARAMS] = masks
            current, accuracy, code_error = train_network(clean(current, M), data, first, angles, M, args.seed + rnd)

            print(f"Round {rnd}: rover {drive_fit:.6f} | plan {plan_fit:.6f} | decisions {len(data['target'])} "
                  f"learned {accuracy:.1%} | angle error {code_error:.3f} | best {best_fit:.6f} | {time.time() - t0:.0f} s "
                  f"| total {(time.time() - t_start) / 3600:.2f} h", flush=True)

    print(f"Final best fitness: {best_fit:.9f}  ({(time.time() - t_start) / 3600:.2f} h)")
    print(f"Result file: {args.output} (fitness {saved_fit:.9f})")

if __name__ == "__main__":
    main()