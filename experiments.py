"""
experiments.py - Experiments for the report.

    python experiments.py            # 5 seeds, 60 generations  (~25 minutes)
    python experiments.py --quick    # 3 seeds, 30 generations  (~6 minutes)

Compares, with the SAME number of level evaluations:
    * NSGA-II                         (multi-objective, constrained domination)
    * Weighted-sum GA                 (3 single-objective runs, weights 0.2 / 0.5 / 0.8)
    * Random search                   (random levels, keep the non-dominated ones)
on the two default objectives (challenge, exploration).

Outputs in results/:
    hypervolume.png     hypervolume vs. number of evaluations (mean ± std)
    fronts.png          final Pareto fronts of the three methods (seed 0)
    front_levels.png    three levels from the NSGA-II front (extremes and knee)
    summary.csv         final hypervolume and front size per method
    level_*.stl         those three levels as SuperTux files
"""
import argparse
import csv
import os
import numpy as np
from matplotlib.figure import Figure

from level import random_genome
from nsga2 import (Config, Individual, run, crossover, mutate, pareto_front,
                   objective_matrix, hypervolume_2d)
from render import draw_level
from supertux_export import save_stl

OUT = "results"
NAMES = ["challenge", "exploration"]
SCALE = np.array([40.0, 35.0])        # rough maxima, used to normalise the weighted sum


def hv_of(inds):
    front = pareto_front(inds, NAMES)
    return hypervolume_2d(objective_matrix(front, NAMES)) if front else 0.0, front


def run_nsga(seed, pop, gens):
    curve = []
    def cb(gen, p, front, hist):
        curve.append(((gen + 2) * pop, hist["hypervolume"][-1]))
    _, front, _ = run(Config(objectives=tuple(NAMES), pop_size=pop, generations=gens, seed=seed), callback=cb)
    return curve, front


def run_random(seed, pop, gens):
    rng = np.random.default_rng(seed + 1000)
    archive, curve = [], []
    for g in range(gens + 1):
        archive = pareto_front(archive + [Individual(random_genome(rng)) for _ in range(pop)], NAMES)
        if g > 0:
            curve.append(((g + 1) * pop, hv_of(archive)[0]))
    return curve, archive


def run_weighted(seed, pop, gens, weights=(0.2, 0.5, 0.8)):
    """Single-objective GA (tournament + elitism, same operators) once per weight."""
    rng = np.random.default_rng(seed + 2000)
    cfg = Config()
    w_gens = max(1, (gens + 1) // len(weights) - 1)
    finals, curve, evals = [], [], 0

    def fitness(ind, w):
        if ind.violation > 0:
            return -ind.violation
        v = np.array([ind.obj[k] for k in NAMES]) / SCALE
        return w * v[0] + (1 - w) * v[1]

    for w in weights:
        P = [Individual(random_genome(rng)) for _ in range(pop)]
        evals += pop
        for _ in range(w_gens):
            fit = np.array([fitness(p, w) for p in P])
            elite = [P[i] for i in np.argsort(-fit)[:2]]
            kids = []
            while len(kids) < pop - 2:
                a, b = [P[max(rng.choice(pop, 2), key=lambda i: fit[i])] for _ in range(2)]
                g = crossover(a.genome, b.genome, rng) if rng.random() < cfg.crossover_rate else a.genome.copy()
                kids.append(Individual(mutate(g, cfg, rng)))
            P = elite + kids
            evals += pop - 2
            curve.append((evals, hv_of(finals + P)[0]))
        finals += P
    return curve, pareto_front(finals, NAMES)


def mean_curve(curves, grid):
    ys = np.array([np.interp(grid, [e for e, _ in c], [h for _, h in c]) for c in curves])
    return ys.mean(0), ys.std(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    seeds = range(3) if args.quick else range(5)
    pop, gens = 60, (30 if args.quick else 60)
    os.makedirs(OUT, exist_ok=True)

    methods = {"NSGA-II": run_nsga, "Weighted-sum GA": run_weighted, "Random search": run_random}
    curves = {m: [] for m in methods}
    fronts0 = {}
    for m, fn in methods.items():
        for s in seeds:
            print(f"{m}, seed {s}", flush=True)
            c, front = fn(s, pop, gens)
            curves[m].append(c)
            if s == 0:
                fronts0[m] = front

    grid = np.linspace(2 * pop, (gens + 1) * pop, 50)
    fig = Figure(figsize=(6.5, 4)); ax = fig.add_subplot(111)
    rows = []
    for m, cs in curves.items():
        mu, sd = mean_curve(cs, grid)
        ax.plot(grid, mu, label=m); ax.fill_between(grid, mu - sd, mu + sd, alpha=0.2)
        finals = [c[-1][1] for c in cs]
        rows.append((m, np.mean(finals), np.std(finals)))
    ax.set_xlabel("level evaluations"); ax.set_ylabel("hypervolume (challenge x exploration)")
    ax.set_title(f"Hypervolume, mean ± std over {len(seeds)} seeds"); ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(f"{OUT}/hypervolume.png", dpi=150)

    fig = Figure(figsize=(6.5, 4.5)); ax = fig.add_subplot(111)
    for (m, front), mk in zip(fronts0.items(), ("o", "s", "^")):
        F = objective_matrix(front, NAMES); o = np.argsort(F[:, 0])
        ax.plot(F[o, 0], F[o, 1], "-" + mk, label=f"{m} ({len(front)} levels)", ms=5)
    ax.set_xlabel("challenge"); ax.set_ylabel("exploration"); ax.grid(alpha=0.3); ax.legend()
    ax.set_title("Final Pareto fronts (seed 0)")
    fig.tight_layout(); fig.savefig(f"{OUT}/fronts.png", dpi=150)

    # three levels from the NSGA-II front: max exploration, knee, max challenge
    front = sorted(fronts0["NSGA-II"], key=lambda p: p.obj["challenge"])
    F = objective_matrix(front, NAMES)
    Fn = (F - F.min(0)) / (np.ptp(F, 0) + 1e-9)
    knee = int(np.argmax(Fn.sum(1)))
    picks = [("explorer", front[0]), ("balanced", front[knee]), ("challenger", front[-1])]
    fig = Figure(figsize=(12, 6))
    for i, (tag, ind) in enumerate(picks):
        draw_level(fig.add_subplot(3, 1, i + 1), ind,
                   f"{tag}: challenge {ind.obj['challenge']:.0f}, exploration {ind.obj['exploration']:.1f}, "
                   f"forced jumps {ind.info['forced_jumps']}, hazards on route {ind.info['hazards_near_route']}")
        save_stl(ind.level, f"{OUT}/level_{tag}.stl", name=f"Evolved ({tag})")
    fig.tight_layout(); fig.savefig(f"{OUT}/front_levels.png", dpi=150)

    with open(f"{OUT}/summary.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["method", "final_hypervolume_mean", "final_hypervolume_std", "front_size_seed0"])
        for m, mu, sd in rows:
            w.writerow([m, f"{mu:.1f}", f"{sd:.1f}", len(fronts0[m])])
            print(f"{m:<16} HV {mu:8.1f} ± {sd:6.1f}   front size {len(fronts0[m])}")


if __name__ == "__main__":
    main()
