<div align="center">

# 🐧 SuperTux NSGA-II Level Generator

**Multi-objective evolution of playable levels for the open-source platformer [SuperTux](https://www.supertux.org/)**

![Python](https://img.shields.io/badge/python-3.10%2B-blue?logo=python&logoColor=white)
![Algorithm](https://img.shields.io/badge/algorithm-NSGA--II-orange)
![Game](https://img.shields.io/badge/game-SuperTux%200.6.3%20%7C%200.7.x-2ea44f)
![GUI](https://img.shields.io/badge/GUI-Tkinter-lightgrey)

<img src="results/supertux_gameplay.png" alt="An evolved level running in SuperTux" width="760">

*An evolved level, exported as a real `.stl` file and played in SuperTux.*

</div>

---

Good levels pull in several directions at once: a level can be **hard**, or it can leave
**room to explore**, but rarely both. Folding these goals into one weighted fitness hides
the trade-off. This project uses **NSGA-II** to evolve a whole **Pareto front** of SuperTux
levels instead, from calm "explorer" levels to tough "challenger" ones, so a designer can
pick the trade-off they want.

Every level is checked by a **simulated Tux** that uses the jump physics taken from the
SuperTux 0.7.0 source code. Only levels he can finish count as playable. The results are
written as real SuperTux level files that you can play in the game or open in its level editor.

Built for the *Evolutionary Computing* course (Master's, year 2), topic (c):
*Automatic Video Game Level Generation*.

## ✨ Highlights

- **Multi-objective search:** NSGA-II with fast non-dominated sorting, crowding distance and
  constrained domination over 2 to 4 objectives (challenge, exploration, difficulty progression, novelty).
- **Physics-based playability check:** 60 precomputed jump and fall arcs from SuperTux's real
  movement constants, a reachability graph and a 0-1 BFS for the route with the fewest jumps.
- **Plays in the real game:** one click installs a level (or the whole front) into SuperTux as a level set.
- **Five biomes:** snow fields, green forest, crystal cave, stone castle and haunted forest, evolved
  together with an **island model** so no biome dies out.
- **A very visual app:** a live Pareto front, hypervolume curve, population gallery, a
  crossover and mutation explainer, and an animated Tux running each level.

## 🖥️ The app

<img src="docs/app_screenshot.png" alt="Evolution (live) tab" width="100%">

The **Evolution (live)** tab shows the objective space with the Pareto front (blue), the
hypervolume and share of playable levels per generation, and every level in the
population (gold frame = on the Pareto front, red = not playable). On the right,
*What evolution just did* shows two parents, their child, the crossover segment (orange)
and the mutated columns (red ticks).

<img src="docs/app_screenshot_tux.png" alt="Simulated Tux tab" width="100%">

The **Simulated Tux** tab shows how a level is judged. *Flood fill* colours every place Tux
can reach by the number of jumps needed, and *Run Tux* animates the easiest route frame by
frame along real SuperTux jump arcs (dashed green), collecting coins on the way.

## 🌍 Biomes in SuperTux

<img src="results/supertux_biomes.png" alt="Five biomes running in SuperTux" width="760">

*Snow fields, green forest, crystal cave, stone castle and haunted forest, each evolved and played in SuperTux.*

Each biome has its own SuperTux tiles, enemies, background, music and style of random
starting levels (the forest has more platforms and gentle slopes, the cave more pits and
steep steps, the castle is flatter with more spikes). In **All biomes** mode NSGA-II runs
one island per biome, with migration probability 0.1, and takes the Pareto front over all islands.

<table>
<tr>
<td><img src="results/supertux_forest_bgfix.png" alt="Forest level in SuperTux"></td>
<td><img src="results/supertux_challenger.png" alt="Challenger level in SuperTux"></td>
</tr>
<tr>
<td align="center"><i>Green forest level</i></td>
<td align="center"><i>A "challenger" level from the end of the front</i></td>
</tr>
</table>

## 📈 Results

NSGA-II was compared with a **weighted-sum GA** (3 weight settings) and **random search**,
each with the same budget of level evaluations
(quick run: 3 seeds, population 60, 30 generations, about 1,860 evaluations each).

| Method | Final hypervolume (mean ± std) | Levels on front (seed 0) |
|---|---|---|
| **NSGA-II** | **978.7 ± 49.7** | **9** |
| Weighted-sum GA | 568.4 ± 7.9 | 3 |
| Random search | 387.6 ± 15.0 | 6 |

<table>
<tr>
<td><img src="results/hypervolume.png" alt="Hypervolume over evaluations"></td>
<td><img src="results/fronts.png" alt="Final Pareto fronts"></td>
</tr>
<tr>
<td align="center"><i>Hypervolume against evaluations</i></td>
<td align="center"><i>Final fronts in challenge / exploration space</i></td>
</tr>
</table>

NSGA-II covers the challenge/exploration trade-off far better with the same budget, and its
hypervolume is still rising at the end. The weighted sum only finds about one point per weight.

**Three levels from the NSGA-II front** (explorer, balanced knee point, challenger). Orange
circles are jump take-offs on the easiest route, red squares are spikes and purple squares enemies:

<img src="results/front_levels.png" alt="Explorer, balanced and challenger levels" width="100%">

The three levels are included as playable SuperTux files:
[`level_explorer.stl`](results/level_explorer.stl),
[`level_balanced.stl`](results/level_balanced.stl) and
[`level_challenger.stl`](results/level_challenger.stl).

<details>
<summary><b>How non-dominated sorting works (small example)</b></summary>

<img src="results/fronts_example.png" alt="Non-dominated sorting example" width="600">

Level C beats D because it is better on both objectives. A, B and C beat each other on
neither, so they form the first front (the Pareto front).
</details>

## 🚀 Getting started

**Requirements:** Python 3.10+ and, to play the levels, [SuperTux](https://www.supertux.org/download.html) 0.7.x or 0.6.3.

```bash
git clone https://github.com/1Robert12002/supertux-nsga2-level-generator.git
cd supertux-nsga2-level-generator
pip install -r requirements.txt
python app.py
```

On Windows you can just double-click **`run_app.bat`**, which installs the requirements and starts the app.

### Using the app

1. Tick at least **two objectives**, pick a **biome**, set the NSGA-II parameters and press **Evolve**.
   The *slow motion* slider lets you watch each generation.
2. Click a level in the population to select it; double-click it to watch the simulated Tux play it.
3. **Play selected level in SuperTux** installs the level into
   `%APPDATA%\SuperTux\supertux2\levels\evolved` and starts the game. Choose
   *Start Game → Contrib Levels → Evolved Levels (NSGA-II)*.
   (SuperTux 0.7 on Windows closes straight away when given a level path, so the level goes through the menu.)
4. **Export whole front to SuperTux** puts every Pareto-optimal level into the same level set.

### Reproducing the experiments

```bash
python experiments.py --quick   # 3 seeds, about 6-10 minutes
python experiments.py           # 5 seeds, about 25-40 minutes
```

Figures, `summary.csv` and three example `.stl` levels are written to `results/`.

## 🧬 How it works

**Genome.** A level is 120 columns with three integer genes each: ground height (or pit),
floating platform height, and item (none / coin / enemy / spike). A repair step keeps the
start and goal areas flat and limits coins.

**Objectives** (all maximised, pick 2 or more):

| Objective | Measures |
|---|---|
| Challenge | Jumps forced on the easiest route, plus spikes and enemies next to it |
| Exploration | Reachable places off the easiest route, plus coins you can only get by leaving it |
| Difficulty progression | Correlation between position in the level and local challenge |
| Variety (novelty) | Genome distance to the nearest levels in the population and an archive |

**Constraint.** The simulated Tux must reach the goal. With constrained domination (Deb), a
playable level always beats an unplayable one, and among unplayable levels the one where
Tux gets further wins.

**Variation.** Two-point column crossover, point mutation, and five structural segment
mutations (raise/lower, make or fill a pit, add or remove a platform, copy a segment, flatten).

### Project structure

| File | Role |
|---|---|
| `level.py` | Genome, repair operator and biome definitions |
| `physics.py` | SuperTux movement constants from the 0.7.0 source (gravity, jump speeds, early-apex gravity, acceleration, 66.67 updates/s) |
| `agent.py` | Simulated Tux: precomputed jump arcs, reachability graph, 0-1 BFS for the fewest-jump route |
| `objectives.py` | Objectives and the playability constraint |
| `nsga2.py` | NSGA-II, variation operators, novelty archive, island model, 2D hypervolume |
| `supertux_export.py` | Writes SuperTux `.stl` levels and level sets (compatible with 0.6.3 and 0.7) |
| `app.py`, `visuals.py` | Tkinter desktop app and level pictures |
| `experiments.py`, `render.py` | Experiments and figures |
| `docs/` | Screenshots and the project presentation (`SuperTux_NSGA2_Presentation.pptx`) |
| `REPORT_OUTLINE.md` | Outline of the written report |

### Known simplifications

Enemies are treated as static hazards at their spawn tile, a jump that bumps into a wall is
discarded rather than continued, and only small Tux without power-ups is simulated. This
makes the playability check **conservative**: it may miss some tricky routes, but a level it
accepts should be beatable.

## 📚 References

- K. Deb, A. Pratap, S. Agarwal, T. Meyarivan. *A fast and elitist multiobjective genetic algorithm: NSGA-II.* IEEE TEC, 2002.
- J. Togelius, G. Yannakakis, K. Stanley, C. Browne. *Search-based procedural content generation: a taxonomy and survey.* IEEE TCIAIG, 2011.
- J. Lehman, K. O. Stanley. *Abandoning objectives: evolution through the search for novelty alone.* Evolutionary Computation, 2011.
- E. Zitzler, L. Thiele. *Multiobjective evolutionary algorithms: a comparative case study and the strength Pareto approach.* IEEE TEC, 1999.

## 🙏 Acknowledgements

[SuperTux](https://github.com/SuperTux/supertux) is an open-source game by the SuperTux
team. Game screenshots show SuperTux's own assets; this repository contains only the
generator and the level files it produced.
