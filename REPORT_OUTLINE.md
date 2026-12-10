# Report outline: Multi-objective level generation for SuperTux with NSGA-II

Suggested length is 10 to 14 pages. Figures come from `python experiments.py`
(`results/`) and from screenshots of the app and of SuperTux.

## 1. Introduction
* Procedural content generation (PCG) for games: replayability, lower authoring cost.
* Search-based PCG: level design as optimisation, with an evolutionary algorithm guided by evaluation functions.
* Level quality has several aspects that pull against each other (challenge vs. room for
  exploration). One weighted fitness hides this trade-off. A multi-objective EA returns a
  whole set of trade-off levels (the Pareto front) for a designer to choose from.
* Contribution: NSGA-II generates playable levels for the real open-source game SuperTux.
  A simulation-based playability constraint uses the game's own physics.

## 2. Background and related work
* Search-based PCG taxonomy (Togelius et al., 2011).
* Platformer level generation: rhythm-based generation (Smith et al., 2009); evolutionary
  level generation for platformers, e.g. the Mario AI level generation track (Shaker et al., 2011).
* Multi-objective EAs: Pareto dominance, NSGA-II (Deb et al., 2002), hypervolume (Zitzler & Thiele, 1999).
* Multi-objective PCG, e.g. evolving StarCraft maps (Togelius et al., 2010).
* Constraint handling: constrained domination (Deb, 2000); FI-2POP (Kimbrough et al., 2008).
* Novelty search (Lehman & Stanley, 2011) as a diversity objective.

## 3. The game and the level model
* SuperTux: an open-source 2D platformer. Its level format is an S-expression `.stl` file
  with tilemaps and objects. Screenshot of an evolved level running in SuperTux.
* Genome: 3 × 120 integers (ground height / pit, platform height, item). Explain why a
  column-based encoding suits side-scrollers. Repair operator.
* Export: per-biome tile mapping (ground, platforms, spikes), coin tile 44, ledge-aware enemies, end trigger.
* Biomes: snow, forest, crystal cave, castle, haunted forest. Each has different SuperTux assets
  and a different style of random initial levels. Figure: `results/supertux_biomes.png`.

## 4. Evaluation: simulated Tux
* Physics constants taken from the SuperTux source code (table from `physics.py`).
* Precomputed jump arcs: take-off speeds and runway, hold times, steering. Body and landing events.
* Reachability graph, then 0-1 BFS for the route with the fewest jumps. Figure: preview with route.
* Objectives and their formulas: challenge, exploration, progression, variety.
* Constraint: playability, and the violation measure for unplayable levels.
* Limitations (enemies static, small Tux only, conservative arcs).

## 5. NSGA-II
* Non-dominated sorting, crowding distance, crowded tournament, elitist (μ+λ) survival.
* Constrained domination.
* Island model for biomes: one NSGA-II sub-population per biome, migration (parent B from another
  island, p = 0.1), and a global Pareto front. Why: without islands, one biome took over by
  genetic drift (observed: 28 of 40 levels in one biome after 25 generations).
* Variation: two-point column crossover; point mutation; segment mutations (raise/lower,
  pit, platform, copy segment, flatten).
* Parameter table (population 60, 60 generations, p_c = 0.9, p_m = 0.01 per gene, segment mutation 0.5).

## 6. Experiments
* E1: Hypervolume vs. evaluations: NSGA-II vs. weighted-sum GA vs. random search
  (`hypervolume.png`, table from `summary.csv`).
* E2: Final fronts (`fronts.png`). Discuss spread and coverage. The weighted sum only finds
  a few points (one per weight).
* E3: Example levels from the front: explorer, balanced (knee) and challenger
  (`front_levels.png`), plus screenshots from SuperTux after playing them.
* Optional E4: 3 objectives (add progression or variety). Show the front coloured by the 3rd objective.
* Optional: play-testing. Play the three levels yourself and report whether the ordering
  by "challenge" matched how hard they felt.

## 7. Discussion
* Why NSGA-II covers the trade-off better than weighted sums (non-convex parts of the front,
  one run instead of several).
* Effect of the constraint handling: share of playable levels over time.
* Validity of the simulated player: conservative, so it can miss tricky routes.
* What the objectives capture well and what they miss (fun, aesthetics).

## 8. Conclusion and future work
* Summary.
* Future work: an agent that also models moving enemies and power-ups, MAP-Elites for
  quality diversity, user studies, more SuperTux objects (bonus blocks, moving platforms).

## References (verify each in your library database)
* Deb, K., Pratap, A., Agarwal, S., & Meyarivan, T. (2002). A fast and elitist multiobjective genetic
  algorithm: NSGA-II. *IEEE Transactions on Evolutionary Computation*, 6(2), 182–197.
* Deb, K. (2000). An efficient constraint handling method for genetic algorithms.
  *Computer Methods in Applied Mechanics and Engineering*, 186(2–4), 311–338.
* Zitzler, E., & Thiele, L. (1999). Multiobjective evolutionary algorithms: A comparative case study and the
  strength Pareto approach. *IEEE Transactions on Evolutionary Computation*, 3(4), 257–271.
* Togelius, J., Yannakakis, G. N., Stanley, K. O., & Browne, C. (2011). Search-based procedural content
  generation: A taxonomy and survey. *IEEE Transactions on Computational Intelligence and AI in Games*, 3(3), 172–186.
* Togelius, J., Preuss, M., Beume, N., Wessing, S., Hagelbäck, J., & Yannakakis, G. N. (2010).
  Multiobjective exploration of the StarCraft map space. *IEEE Conference on Computational Intelligence and Games*, 265–272.
* Smith, G., Treanor, M., Whitehead, J., & Mateas, M. (2009). Rhythm-based level generation for 2D platformers.
  *Proceedings of the 4th International Conference on Foundations of Digital Games*, 175–182.
* Shaker, N., Togelius, J., Yannakakis, G. N., et al. (2011). The 2010 Mario AI Championship: Level generation
  track. *IEEE Transactions on Computational Intelligence and AI in Games*, 3(4), 332–347.
* Kimbrough, S. O., Koehler, G. J., Lu, M., & Wood, D. H. (2008). On a feasible–infeasible two-population
  (FI-2Pop) genetic algorithm for constrained optimization. *European Journal of Operational Research*, 190(2), 310–327.
* Lehman, J., & Stanley, K. O. (2011). Abandoning objectives: Evolution through the search for novelty alone.
  *Evolutionary Computation*, 19(2), 189–223.
* Shaker, N., Togelius, J., & Nelson, M. J. (2016). *Procedural Content Generation in Games*. Springer.
* Eiben, A. E., & Smith, J. E. (2015). *Introduction to Evolutionary Computing* (2nd ed.). Springer.
* SuperTux Development Team. SuperTux (version 0.7.0) [Computer software]. https://www.supertux.org
