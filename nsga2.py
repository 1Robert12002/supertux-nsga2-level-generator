"""
nsga2.py - NSGA-II (Deb et al., 2002) for multi-objective level generation.

One generation:
    1. parents are chosen by binary tournament using the CROWDED COMPARISON
       (feasible beats infeasible, then lower front rank, then larger crowding)
    2. children = two-point column crossover + several mutation operators + repair
    3. parents and children are merged (size 2N), sorted into non-dominated
       fronts with CONSTRAINED DOMINATION, and the best N survive
       (whole fronts first, the last front is cut by crowding distance).

Constrained domination (Deb 2000): a playable level always dominates an
unplayable one; two unplayable levels are compared by how far Tux gets;
two playable levels by ordinary Pareto dominance on the objectives.
"""
from dataclasses import dataclass, field
import numpy as np

from level import Level, random_genome, repair, MAX_GROUND, HEIGHT, LENGTH, BIOME_NAMES
from agent import analyse
from objectives import evaluate


@dataclass
class Config:
    objectives: tuple = ("challenge", "exploration")
    pop_size: int = 60
    generations: int = 60
    crossover_rate: float = 0.9
    gene_mutation_rate: float = 0.01      # per gene
    segment_mutation_rate: float = 0.5    # chance of one structural (segment) mutation per child
    novelty_k: int = 5
    biome: str = "snow"                   # a biome name, or "mixed" = one island per biome
    biome_mutation_rate: float = 0.1      # migration: chance that parent B comes from another biome island
    seed: int = 0


class Individual:
    __slots__ = ("genome", "biome", "level", "analysis", "obj", "violation", "info", "f", "rank", "crowd")

    def __init__(self, genome, biome="snow"):
        self.genome = genome
        self.biome = biome
        self.level = Level(genome, biome)
        self.analysis = analyse(self.level)
        self.obj, self.violation, self.info = evaluate(self.analysis)
        self.rank, self.crowd = 0, 0.0


# ------------------------------------------------------------------ variation
def crossover(a, b, rng, log=None):
    """Two-point crossover on columns: the middle section of level b is put into level a."""
    L = a.shape[1]
    i, j = sorted(rng.choice(np.arange(1, L), size=2, replace=False))
    child = a.copy()
    child[:, i:j] = b[:, i:j]
    if log is not None:
        log["cut"] = (int(i), int(j))
    return child


SEGMENT_OPS = ("raise/lower ground", "make/fill pit", "add/remove platform", "copy segment", "flatten")


def mutate(g, cfg, rng, log=None):
    g = g.copy()
    before = g.copy()
    L = g.shape[1]
    # 1) point mutation: every gene redrawn with a small probability
    m = rng.random(g.shape) < cfg.gene_mutation_rate
    g[0][m[0]] = rng.integers(0, MAX_GROUND + 1, m[0].sum())
    g[1][m[1]] = np.where(rng.random(m[1].sum()) < 0.5, 0, rng.integers(5, HEIGHT - 6, m[1].sum()))
    g[2][m[2]] = rng.choice(5, size=m[2].sum(), p=[0.6, 0.12, 0.08, 0.1, 0.1])
    # 2) one structural mutation on a segment of columns
    if rng.random() < cfg.segment_mutation_rate:
        i = rng.integers(0, L - 2)
        j = min(L, i + rng.integers(2, 9))
        op = rng.integers(5)
        if op == 0:      # raise / lower the ground in a segment
            g[0, i:j] = np.where(g[0, i:j] > 0, np.clip(g[0, i:j] + rng.choice([-2, -1, 1, 2]), 1, MAX_GROUND), 0)
        elif op == 1:    # make a pit / fill a pit
            g[0, i:min(j, i + 4)] = 0 if rng.random() < 0.5 else rng.integers(1, MAX_GROUND + 1)
        elif op == 2:    # add / remove a floating platform
            g[1, i:j] = 0 if rng.random() < 0.4 else rng.integers(5, HEIGHT - 6)
        elif op == 3:    # copy a segment from another place (reuse good patterns)
            k = rng.integers(0, L - (j - i))
            g[:, i:j] = g[:, k:k + (j - i)].copy()
        else:            # flatten a segment (smooth the terrain)
            g[0, i:j] = g[0, i]
        if log is not None:
            log["segment"] = (SEGMENT_OPS[op], int(i), int(j))
    if log is not None:
        log["point_cols"] = sorted(set(np.flatnonzero(m.any(axis=0)).tolist()))
        log["changed_cols"] = sorted(set(np.flatnonzero((g != before).any(axis=0)).tolist()))
    return repair(g, rng)


# ------------------------------------------------------------------ sorting
def objective_matrix(pop, names):
    return np.array([[ind.obj[k] for k in names] for ind in pop], dtype=float)


def dominates(a, b, Fa, Fb):
    """Constrained domination for maximisation."""
    if a.violation == 0 and b.violation > 0:
        return True
    if a.violation > 0 and b.violation > 0:
        return a.violation < b.violation
    if a.violation > 0 and b.violation == 0:
        return False
    return np.all(Fa >= Fb) and np.any(Fa > Fb)


def non_dominated_sort(pop, F):
    n = len(pop)
    S = [[] for _ in range(n)]
    count = np.zeros(n, dtype=int)
    fronts = [[]]
    for p in range(n):
        for q in range(p + 1, n):
            if dominates(pop[p], pop[q], F[p], F[q]):
                S[p].append(q); count[q] += 1
            elif dominates(pop[q], pop[p], F[q], F[p]):
                S[q].append(p); count[p] += 1
    for p in range(n):
        if count[p] == 0:
            pop[p].rank = 0
            fronts[0].append(p)
    i = 0
    while fronts[i]:
        nxt = []
        for p in fronts[i]:
            for q in S[p]:
                count[q] -= 1
                if count[q] == 0:
                    pop[q].rank = i + 1
                    nxt.append(q)
        i += 1
        fronts.append(nxt)
    return fronts[:-1]


def crowding(pop, F, front):
    if len(front) <= 2:
        for i in front:
            pop[i].crowd = np.inf
        return
    d = np.zeros(len(front))
    sub = F[front]
    for m in range(F.shape[1]):
        order = np.argsort(sub[:, m])
        span = sub[order[-1], m] - sub[order[0], m]
        d[order[0]] = d[order[-1]] = np.inf
        if span > 0:
            d[order[1:-1]] += (sub[order[2:], m] - sub[order[:-2], m]) / span
    for k, i in enumerate(front):
        pop[i].crowd = d[k]


def better(a, b):
    """Crowded comparison operator."""
    if (a.violation == 0) != (b.violation == 0):
        return a.violation == 0
    if a.violation > 0:
        return a.violation < b.violation
    if a.rank != b.rank:
        return a.rank < b.rank
    return a.crowd > b.crowd


def tournament(pop, rng):
    a, b = rng.choice(len(pop), 2, replace=False)
    return pop[a] if better(pop[a], pop[b]) else pop[b]


# ------------------------------------------------------------------ novelty
def update_novelty(pop, archive, k):
    """'variety' objective: mean Hamming distance to the k nearest genomes
    in the population + archive (novelty search, Lehman & Stanley 2011)."""
    G = np.array([ind.genome.ravel() for ind in pop])
    ref = G if not archive else np.vstack([G, np.array(archive)])
    D = (G[:, None, :] != ref[None, :, :]).mean(axis=2)
    D.sort(axis=1)
    nov = D[:, 1:k + 1].mean(axis=1)                 # skip distance to itself
    for ind, v in zip(pop, nov):
        if ind.violation == 0:
            ind.obj["variety"] = float(v)


# ------------------------------------------------------------------ hypervolume
def hypervolume_2d(points, ref=(0.0, 0.0)):
    """Area dominated by a set of 2D points (maximisation) w.r.t. the reference point."""
    pts = sorted({(float(x), float(y)) for x, y in points if x > ref[0] and y > ref[1]}, key=lambda p: -p[0])
    hv, best_y = 0.0, ref[1]
    for x, y in pts:
        if y > best_y:
            hv += (x - ref[0]) * (y - best_y)
            best_y = y
    return hv


def pareto_front(pop, names):
    """Playable, non-dominated individuals."""
    feas = [p for p in pop if p.violation == 0]
    if not feas:
        return []
    F = objective_matrix(feas, names)
    return [feas[i] for i in non_dominated_sort(feas, F)[0]]


# ------------------------------------------------------------------ main loop
def environmental_selection(union, names, size):
    """NSGA-II survival: whole fronts first, the last front is cut by crowding distance."""
    F = objective_matrix(union, names)
    new = []
    for front in non_dominated_sort(union, F):
        crowding(union, F, front)
        if len(new) + len(front) <= size:
            new += [union[i] for i in front]
        else:
            rest = sorted(front, key=lambda i: -union[i].crowd)
            new += [union[i] for i in rest[:size - len(new)]]
            break
    return new


def run(cfg: Config, callback=None, should_stop=None):
    """
    NSGA-II. With biome="mixed" it becomes an ISLAND MODEL: one sub-population
    (island) per biome, each evolved by NSGA-II on its own, so every biome
    survives. With probability `biome_mutation_rate` the second parent comes
    from ANOTHER island (migration), mixing structure between biomes.
    The Pareto front is taken over all islands together.
    """
    rng = np.random.default_rng(cfg.seed)
    names = list(cfg.objectives)
    use_novelty = "variety" in names
    archive = []
    mixed = cfg.biome == "mixed"
    biomes = BIOME_NAMES if mixed else [cfg.biome]
    size = max(4, cfg.pop_size // len(biomes))           # individuals per island

    islands = {b: [Individual(random_genome(rng, biome=b), b) for _ in range(size)] for b in biomes}
    pop = [p for isl in islands.values() for p in isl]
    if use_novelty:
        update_novelty(pop, archive, cfg.novelty_k)
    for b in biomes:
        F = objective_matrix(islands[b], names)
        for front in non_dominated_sort(islands[b], F):
            crowding(islands[b], F, front)
    history = {"hypervolume": [], "playable": [], "front_size": [], "best": {k: [] for k in names}}

    for gen in range(cfg.generations):
        example = None
        all_children = {}
        # --- variation, island by island
        for b in biomes:
            isl = islands[b]
            children = []
            while len(children) < size:
                log = {} if example is None and (gen + len(children)) % len(biomes) == biomes.index(b) else None
                p1 = tournament(isl, rng)
                migrant = mixed and rng.random() < cfg.biome_mutation_rate
                if migrant:
                    other = biomes[(biomes.index(b) + rng.integers(1, len(biomes))) % len(biomes)]
                    p2 = tournament(islands[other], rng)
                else:
                    p2 = tournament(isl, rng)
                if rng.random() < cfg.crossover_rate:
                    g = crossover(p1.genome, p2.genome, rng, log)
                else:
                    g = p1.genome.copy()
                if migrant and log is not None:
                    log["migrant_from"] = p2.biome
                child = Individual(mutate(g, cfg, rng, log), b)
                children.append(child)
                if log is not None:     # remember one child of the generation for the GUI
                    example = dict(log, parent1=p1, parent2=p2, child=child)
            all_children[b] = children
        if use_novelty:
            update_novelty([p for b in biomes for p in islands[b] + all_children[b]], archive, cfg.novelty_k)
        # --- environmental selection, island by island
        for b in biomes:
            islands[b] = environmental_selection(islands[b] + all_children[b], names, size)
        pop = [p for b in biomes for p in islands[b]]
        if use_novelty:   # remember a few random levels for the novelty archive
            for ind in rng.choice(pop, 2, replace=False):
                archive.append(ind.genome.ravel().copy())

        # --- statistics (global ranks, for display)
        front = pareto_front(pop, names)
        Fr = objective_matrix(front, names) if front else np.zeros((0, len(names)))
        history["hypervolume"].append(hypervolume_2d(Fr[:, :2]) if len(front) else 0.0)
        history["playable"].append(float(np.mean([p.violation == 0 for p in pop])))
        history["front_size"].append(len(front))
        for k, name in enumerate(names):
            history["best"][name].append(float(Fr[:, k].max()) if len(front) else 0.0)
        if example is not None:
            example["survived"] = example["child"] in pop
        history["example"] = example
        if callback:
            callback(gen, pop, front, history)
        if should_stop and should_stop():
            break
    return pop, pareto_front(pop, names), history
