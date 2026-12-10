"""
app.py - Desktop application: multi-objective evolution of SuperTux levels,
made to SEE what the algorithm is doing.

Run:  python app.py      (or double-click run_app.bat on Windows)

Tab "Evolution (live)"
    * Pareto front of the population in objective space, and hypervolume
    * the whole population as small pictures, best (Pareto front) first
    * "What evolution just did": two parents, the crossover section and the
      mutations that produced one child, and whether that child survived
Tab "Simulated Tux"
    * flood fill: every place the simulated Tux can reach, coloured by how
      many jumps it takes to get there
    * Tux running the easiest route with the real SuperTux jump arcs
    * play the level in the real SuperTux game

NSGA-II runs in a background thread; the window checks a queue every 100 ms.
"""
import os
import glob
import json
import queue
import shutil
import subprocess
import threading
import time
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib import colormaps
from PIL import ImageTk

from objectives import OBJECTIVES, LABELS
from level import BIOMES, BIOME_NAMES
from nsga2 import Config, run, objective_matrix
from agent import route_trajectory
from supertux_export import save_stl, export_levelset, install_level, supertux_user_levels_dir
from visuals import thumbnail, level_picture

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "levels_out")
BIG = 24            # pixels per tile in the "Simulated Tux" view
THUMB = 2           # pixels per tile in the population gallery
GALLERY_COLS = 3


def find_supertux():
    """Try the usual install locations of SuperTux."""
    cands = [shutil.which("supertux2"), "/usr/games/supertux2"]
    for base in (os.environ.get("ProgramFiles", r"C:\Program Files"),
                 os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")):
        cands += glob.glob(os.path.join(base, "SuperTux*", "bin", "supertux2.exe"))
        cands += glob.glob(os.path.join(base, "SuperTux*", "supertux2.exe"))
        cands += glob.glob(os.path.join(base, "Steam", "steamapps", "common", "SuperTux*", "bin", "supertux2.exe"))
    for c in cands:
        if c and os.path.isfile(c):
            return c
    return ""


class App:
    def __init__(self, root):
        self.root = root
        root.title("NSGA-II SuperTux Level Generator")
        self.q = queue.Queue()
        self.stop = threading.Event()
        self.pop, self.front, self.selected, self.history = [], [], None, None
        self.example = None
        self.anim_job = None
        self._imgs = []          # keep references to Tk images
        self._build()
        root.after(100, self._poll)

    # ================================================================ layout
    def _build(self):
        left = ttk.Frame(self.root, padding=8)
        left.grid(row=0, column=0, sticky="ns")
        self.root.columnconfigure(1, weight=1)
        self.root.rowconfigure(0, weight=1)

        ttk.Label(left, text="Objectives (maximised)", font=("", 10, "bold")).pack(anchor="w")
        self.obj_vars = {}
        for k in OBJECTIVES:
            v = tk.BooleanVar(value=k in ("challenge", "exploration"))
            ttk.Checkbutton(left, text=LABELS[k], variable=v).pack(anchor="w")
            self.obj_vars[k] = v

        ttk.Label(left, text="NSGA-II parameters", font=("", 10, "bold")).pack(anchor="w", pady=(10, 0))
        self.params = {}
        for label, key, default in (("Population size", "pop_size", 60), ("Generations", "generations", 60),
                                    ("Crossover rate", "crossover_rate", 0.9),
                                    ("Gene mutation rate", "gene_mutation_rate", 0.01),
                                    ("Segment mutation prob.", "segment_mutation_rate", 0.5),
                                    ("Random seed", "seed", 0)):
            row = ttk.Frame(left); row.pack(fill="x", pady=1)
            ttk.Label(row, text=label, width=22).pack(side="left")
            var = tk.StringVar(value=str(default))
            ttk.Entry(row, textvariable=var, width=8).pack(side="left")
            self.params[key] = var

        ttk.Label(left, text="Biome", font=("", 10, "bold")).pack(anchor="w", pady=(8, 0))
        self.biome_labels = {"All biomes (island model)": "mixed"}
        self.biome_labels.update({BIOMES[b]["label"]: b for b in BIOME_NAMES})
        self.biome = ttk.Combobox(left, values=list(self.biome_labels), state="readonly", width=30)
        self.biome.set("All biomes (island model)")
        self.biome.pack(anchor="w")

        ttk.Label(left, text="Slow motion (seconds per generation)").pack(anchor="w", pady=(8, 0))
        self.slow = tk.DoubleVar(value=0.5)
        self.slow_seconds = 0.5      # copy that the worker thread can read safely
        self.slow.trace_add("write", lambda *a: setattr(self, "slow_seconds", float(self.slow.get())))
        ttk.Scale(left, from_=0, to=3, variable=self.slow, orient="horizontal").pack(fill="x")

        ttk.Separator(left).pack(fill="x", pady=8)
        self.b_run = ttk.Button(left, text="▶  Evolve", command=self.start)
        self.b_run.pack(fill="x", pady=2)
        self.b_stop = ttk.Button(left, text="■  Stop", command=self.stop.set, state="disabled")
        self.b_stop.pack(fill="x", pady=2)

        ttk.Label(left, text="SuperTux", font=("", 10, "bold")).pack(anchor="w", pady=(12, 0))
        self.exe = tk.StringVar(value=find_supertux())
        row = ttk.Frame(left); row.pack(fill="x")
        ttk.Entry(row, textvariable=self.exe, width=26).pack(side="left")
        ttk.Button(row, text="...", width=3, command=self._browse_exe).pack(side="left")
        self.b_play = ttk.Button(left, text="Play selected level in SuperTux", command=self.play, state="disabled")
        self.b_play.pack(fill="x", pady=2)
        self.b_save = ttk.Button(left, text="Save selected as .stl ...", command=self.save, state="disabled")
        self.b_save.pack(fill="x", pady=2)
        self.b_export = ttk.Button(left, text="Export whole front to SuperTux", command=self.export, state="disabled")
        self.b_export.pack(fill="x", pady=2)

        self.status = tk.StringVar(value="Choose objectives and press Evolve.")
        ttk.Label(left, textvariable=self.status, wraplength=240, foreground="#333").pack(anchor="w", pady=8)

        self.tabs = ttk.Notebook(self.root)
        self.tabs.grid(row=0, column=1, sticky="nsew")
        self._build_evolution_tab()
        self._build_tux_tab()

    def _build_evolution_tab(self):
        tab = ttk.Frame(self.tabs, padding=4)
        self.tabs.add(tab, text="  Evolution (live)  ")
        tab.columnconfigure(0, weight=1)

        top = ttk.Frame(tab); top.grid(row=0, column=0, columnspan=2, sticky="ew")
        axes_row = ttk.Frame(top); axes_row.pack(anchor="w")
        ttk.Label(axes_row, text="x axis").pack(side="left")
        self.ax_x = ttk.Combobox(axes_row, values=list(OBJECTIVES), width=12, state="readonly")
        self.ax_x.set("challenge"); self.ax_x.pack(side="left", padx=4)
        ttk.Label(axes_row, text="y axis").pack(side="left")
        self.ax_y = ttk.Combobox(axes_row, values=list(OBJECTIVES), width=12, state="readonly")
        self.ax_y.set("exploration"); self.ax_y.pack(side="left", padx=4)
        for cb in (self.ax_x, self.ax_y):
            cb.bind("<<ComboboxSelected>>", lambda e: self._draw_plots())
        self.gen_label = tk.StringVar(value="")
        ttk.Label(axes_row, textvariable=self.gen_label, font=("", 11, "bold"), foreground="#1f4e8c").pack(side="left", padx=20)
        self.fig = Figure(figsize=(11, 3.0), dpi=90)
        self.ax_front = self.fig.add_subplot(131)
        self.ax_hv = self.fig.add_subplot(132)
        self.ax_obj = self.fig.add_subplot(133)
        self.canvas_fig = FigureCanvasTkAgg(self.fig, master=top)
        self.canvas_fig.get_tk_widget().pack(fill="x")
        self.canvas_fig.mpl_connect("button_press_event", self._on_click_plot)

        # population gallery
        gal = ttk.LabelFrame(tab, text=" Population (gold frame = Pareto front, red = not playable). "
                                       "Click: select, double-click: watch Tux ", padding=4)
        gal.grid(row=1, column=0, sticky="nsew", pady=4)
        tab.rowconfigure(1, weight=1)
        self.gallery = tk.Canvas(gal, width=GALLERY_COLS * (120 * THUMB + 10), height=330, bg="#f4f4f4",
                                 highlightthickness=0)
        sb = ttk.Scrollbar(gal, orient="vertical", command=self.gallery.yview)
        self.gallery.configure(yscrollcommand=sb.set)
        self.gallery.pack(side="left", fill="both", expand=True); sb.pack(side="right", fill="y")
        self.gallery.bind("<MouseWheel>", lambda e: self.gallery.yview_scroll(-int(e.delta / 120), "units"))

        # operator explanation
        op = ttk.LabelFrame(tab, text=" What evolution just did (one child of this generation) ", padding=4)
        op.grid(row=1, column=1, sticky="nsew", pady=4, padx=(6, 0))
        self.op_canvas = tk.Canvas(op, width=120 * 3 + 20, height=3 * 72 + 10, bg="white", highlightthickness=0)
        self.op_canvas.pack()
        self.op_text = tk.Text(op, width=50, height=10, font=("Consolas", 9), wrap="word", relief="flat")
        self.op_text.pack(fill="x")

    def _build_tux_tab(self):
        tab = ttk.Frame(self.tabs, padding=4)
        self.tabs.add(tab, text="  Simulated Tux  ")
        bar = ttk.Frame(tab); bar.pack(fill="x")
        ttk.Button(bar, text="1. Show where Tux can go (flood fill)", command=self.animate_flood).pack(side="left", padx=2)
        ttk.Button(bar, text="2. Run Tux along the easiest route", command=self.animate_tux).pack(side="left", padx=2)
        ttk.Button(bar, text="Stop", command=self._stop_anim).pack(side="left", padx=2)
        ttk.Label(bar, text="  speed").pack(side="left")
        self.speed = tk.DoubleVar(value=1.0)
        ttk.Scale(bar, from_=0.25, to=4, variable=self.speed, orient="horizontal", length=120).pack(side="left")
        self.show_arcs = tk.BooleanVar(value=True)
        ttk.Checkbutton(bar, text="draw jump arcs", variable=self.show_arcs,
                        command=lambda: self._draw_big(self.selected)).pack(side="left", padx=8)
        ttk.Button(bar, text="Play this level in SuperTux", command=self.play).pack(side="right", padx=2)

        wrap = ttk.Frame(tab); wrap.pack(fill="both", expand=True, pady=4)
        self.big = tk.Canvas(wrap, width=1100, height=20 * BIG, bg="#dbe9f7", highlightthickness=0)
        hs = ttk.Scrollbar(wrap, orient="horizontal", command=self.big.xview)
        self.big.configure(xscrollcommand=hs.set)
        self.big.pack(fill="x"); hs.pack(fill="x")
        legend = tk.Canvas(tab, height=26, highlightthickness=0); legend.pack(fill="x")
        x = 4
        for color, text in (("#28aa3c", "easiest route"), ("#ff7f0e", "jump take-off"), ("#f1c232", "coin"),
                            ("#dc78aa", "enemy"), ("#be1e1e", "spike"), ("#5e3c99", "reachable (colour = jumps needed)")):
            legend.create_rectangle(x, 8, x + 12, 20, fill=color, outline="")
            legend.create_text(x + 16, 14, text=text, anchor="w")
            x += 30 + 7 * len(text)
        self.tux_text = tk.Text(tab, height=8, font=("Consolas", 9))
        self.tux_text.pack(fill="x")

    def _browse_exe(self):
        p = filedialog.askopenfilename(title="Find supertux2.exe")
        if p:
            self.exe.set(p)

    # ================================================================ evolution
    def start(self):
        names = [k for k, v in self.obj_vars.items() if v.get()]
        if len(names) < 2:
            messagebox.showwarning("Objectives", "Select at least two objectives."); return
        try:
            p = {k: v.get() for k, v in self.params.items()}
            cfg = Config(objectives=tuple(names), pop_size=int(p["pop_size"]), generations=int(p["generations"]),
                         crossover_rate=float(p["crossover_rate"]), gene_mutation_rate=float(p["gene_mutation_rate"]),
                         segment_mutation_rate=float(p["segment_mutation_rate"]), seed=int(p["seed"]),
                         biome=self.biome_labels[self.biome.get()])
        except ValueError as e:
            messagebox.showerror("Invalid parameter", str(e)); return
        self.cfg = cfg
        if self.ax_x.get() not in names:
            self.ax_x.set(names[0])
        if self.ax_y.get() not in names or self.ax_y.get() == self.ax_x.get():
            self.ax_y.set([n for n in names if n != self.ax_x.get()][0])
        self.stop.clear()
        self.selected = None
        self.b_run["state"] = "disabled"; self.b_stop["state"] = "normal"
        self.tabs.select(0)

        def cb(gen, pop, front, hist):
            self.q.put(("gen", gen, list(pop), list(front),
                        {"hypervolume": list(hist["hypervolume"]), "playable": list(hist["playable"]),
                         "best": {k: list(v) for k, v in hist["best"].items()}}, hist.get("example")))
            t_end = time.time() + self.slow_seconds          # slow motion, so you can watch
            while time.time() < t_end and not self.stop.is_set():
                time.sleep(0.05)

        def work():
            pop, front, hist = run(cfg, callback=cb, should_stop=self.stop.is_set)
            self.q.put(("done", pop, front))
        threading.Thread(target=work, daemon=True).start()
        self.status.set("Creating the random first generation...")

    def _poll(self):
        latest, done = None, None
        try:
            while True:
                m = self.q.get_nowait()
                if m[0] == "gen":
                    latest = m
                else:
                    done = m
        except queue.Empty:
            pass
        if latest:
            _, gen, self.pop, self.front, self.history, self.example = latest
            self.gen_label.set(f"Generation {gen + 1} / {self.cfg.generations}")
            self.status.set(f"{len(self.front)} levels on the Pareto front, "
                            f"{self.history['playable'][-1]:.0%} of the population playable.")
            if self.selected is None and self.front:
                self.select(self.front[0], redraw=False)
            self._draw_plots(); self._draw_gallery(); self._draw_example()
        if done:
            _, self.pop, self.front = done
            self.b_run["state"] = "normal"; self.b_stop["state"] = "disabled"
            for b in (self.b_play, self.b_save, self.b_export):
                b["state"] = "normal" if self.front else "disabled"
            self.status.set(f"Finished: {len(self.front)} Pareto-optimal levels. Click one, then open the "
                            "'Simulated Tux' tab or play it in SuperTux.")
            self._draw_plots(); self._draw_gallery()
        self.root.after(100, self._poll)

    # ================================================================ plots
    def _draw_plots(self):
        ax, axh, axo = self.ax_front, self.ax_hv, self.ax_obj
        for a in (ax, axh, axo):
            a.clear()
        xn, yn = self.ax_x.get(), self.ax_y.get()
        feas = [p for p in self.pop if p.violation == 0]
        if feas:
            F = objective_matrix(feas, [xn, yn])
            cols = ["#%02x%02x%02x" % BIOMES[p.biome]["ground"] for p in feas]
            ax.scatter(F[:, 0], F[:, 1], s=18, c=cols, edgecolors="#555", linewidths=0.3,
                       label="population (colour = biome)")
        if self.front:
            Ff = objective_matrix(self.front, [xn, yn]); o = np.argsort(Ff[:, 0])
            ax.plot(Ff[o, 0], Ff[o, 1], "-o", color="#1f77b4", ms=5, label="Pareto front")
        if self.selected is not None:
            ax.plot([self.selected.obj[xn]], [self.selected.obj[yn]], "*", color="#d62728", ms=16, label="selected")
        ax.set_xlabel(xn); ax.set_ylabel(yn); ax.set_title("Objective space (click a dot)", fontsize=10)
        ax.grid(alpha=0.3)
        if self.pop:
            ax.legend(fontsize=7, loc="lower left")
        if self.history:
            axh.plot(self.history["hypervolume"], color="#2ca02c", label="hypervolume")
            ax2 = axh.twinx() if not hasattr(self, "_twin") else self._twin
            self._twin = ax2
            ax2.clear()
            ax2.plot(np.array(self.history["playable"]) * 100, color="#9467bd", ls="--", label="% playable")
            ax2.set_ylim(0, 105); ax2.set_ylabel("% playable", color="#9467bd", fontsize=8)
            for k, v in self.history["best"].items():
                axo.plot(v, label=k)
            axo.legend(fontsize=7)
        axh.set_title("Hypervolume (green), % playable (dashed)", fontsize=10)
        axh.set_xlabel("generation"); axh.grid(alpha=0.3)
        axo.set_title("Best value of each objective", fontsize=10); axo.set_xlabel("generation"); axo.grid(alpha=0.3)
        self.fig.tight_layout()
        self.canvas_fig.draw_idle()

    def _on_click_plot(self, event):
        if event.inaxes is not self.ax_front or not self.pop:
            return
        xn, yn = self.ax_x.get(), self.ax_y.get()
        feas = [p for p in self.pop if p.violation == 0]
        if not feas:
            return
        F = objective_matrix(feas, [xn, yn])
        span = np.ptp(F, axis=0) + 1e-9
        d = (((F - [event.xdata, event.ydata]) / span) ** 2).sum(axis=1)
        self.select(feas[int(d.argmin())])

    # ================================================================ gallery
    def _draw_gallery(self):
        g = self.gallery
        g.delete("all")
        self._gallery_imgs = []
        w, h = 120 * THUMB, 20 * THUMB
        front_ids = {id(p) for p in self.front}
        order = sorted(self.pop, key=lambda p: (p.violation > 0, p.violation, id(p) not in front_ids,
                                                p.rank, -p.crowd))
        for k, ind in enumerate(order):
            r, c = divmod(k, GALLERY_COLS)
            x, y = 6 + c * (w + 10), 6 + r * (h + 22)
            img = ImageTk.PhotoImage(thumbnail(ind, THUMB))
            self._gallery_imgs.append(img)
            tag = f"ind{k}"
            g.create_image(x, y, image=img, anchor="nw", tags=(tag,))
            color = "#d4a017" if id(ind) in front_ids else ("#c62828" if ind.violation > 0 else "#999")
            width = 3 if id(ind) in front_ids or ind is self.selected else 1
            if ind is self.selected:
                color = "#d62728"
            g.create_rectangle(x - 2, y - 2, x + w + 1, y + h + 1, outline=color, width=width, tags=(tag,))
            biome = BIOMES[ind.biome]["label"]
            if ind.violation > 0:
                txt = f"{biome}: not playable (Tux reaches column {ind.info['max_col']})"
            else:
                txt = biome + ":  " + "  ".join(f"{n[:5]} {ind.obj[n]:.1f}" for n in self.cfg.objectives)
            g.create_text(x, y + h + 3, text=txt, anchor="nw", font=("", 7), tags=(tag,))
            g.tag_bind(tag, "<Button-1>", lambda e, i=ind: self.select(i))
            g.tag_bind(tag, "<Double-Button-1>", lambda e, i=ind: self._watch(i))
        rows = (len(order) + GALLERY_COLS - 1) // GALLERY_COLS
        g.configure(scrollregion=(0, 0, GALLERY_COLS * (w + 10), rows * (h + 22) + 10))

    def _draw_example(self):
        ex = self.example
        c = self.op_canvas
        c.delete("all")
        if not ex:
            return
        self._op_imgs = []
        px = 3
        rows = (("Parent A", ex["parent1"]), ("Parent B", ex["parent2"]), ("Child", ex["child"]))
        for k, (name, ind) in enumerate(rows):
            y = 14 + k * 72
            img = ImageTk.PhotoImage(thumbnail(ind, px, route=False))
            self._op_imgs.append(img)
            c.create_text(4, y - 12, text=name, anchor="nw", font=("", 8, "bold"))
            c.create_image(4, y, image=img, anchor="nw")
            if "cut" in ex:
                i, j = ex["cut"]
                if name == "Parent B" or name == "Child":
                    c.create_rectangle(4 + i * px, y, 4 + j * px, y + 20 * px, outline="#ff7f0e", width=2)
                if name == "Parent A":
                    c.create_rectangle(4, y, 4 + i * px, y + 20 * px, outline="#1f77b4", width=2)
                    c.create_rectangle(4 + j * px, y, 4 + 120 * px, y + 20 * px, outline="#1f77b4", width=2)
            if name == "Child":
                for col in ex.get("changed_cols", []):
                    c.create_line(4 + col * px + 1, y + 20 * px + 2, 4 + col * px + 1, y + 20 * px + 8,
                                  fill="#d62728", width=2)
        lines = []
        if "cut" in ex:
            i, j = ex["cut"]
            lines.append(f"Crossover: columns {i}-{j} come from parent B (orange), the rest from parent A (blue).")
        else:
            lines.append("No crossover this time: the child starts as a copy of parent A.")
        if "segment" in ex:
            op, i, j = ex["segment"]
            lines.append(f"Segment mutation: '{op}' on columns {i}-{min(j, 119)}.")
        lines.append(f"Point mutations in {len(ex.get('point_cols', []))} columns. Red ticks = changed columns.")
        if "migrant_from" in ex:
            lines.append(f"Migration! Parent B came from the {BIOMES[ex['migrant_from']]['label']} island; "
                         f"the child lives on the {BIOMES[ex['child'].biome]['label']} island.")
        else:
            lines.append(f"Island / biome: {BIOMES[ex['child'].biome]['label']}.")
        ch = ex["child"]
        if ch.violation > 0:
            lines.append(f"Result: NOT playable (Tux only reaches column {ch.info['max_col']}).")
        else:
            lines.append("Result: playable, " + ", ".join(f"{k} {v:.1f}" for k, v in ch.obj.items()
                                                       if k in self.cfg.objectives) + ".")
        lines.append("Survived selection into the next generation: " + ("YES" if ex.get("survived") else "no"))
        self.op_text.delete("1.0", "end"); self.op_text.insert("1.0", "\n".join(lines))

    def _watch(self, ind):
        self.select(ind)
        self.tabs.select(1)
        self.animate_tux()

    # ================================================================ selection
    def select(self, ind, redraw=True):
        self.selected = ind
        self._stop_anim()
        self._draw_big(ind)
        for b in (self.b_play, self.b_save):
            b["state"] = "normal"
        if redraw:
            self._draw_plots(); self._draw_gallery()

    def _draw_big(self, ind):
        c = self.big
        c.delete("all")
        if ind is None:
            return
        lv, a = ind.level, ind.analysis
        self._big_img = ImageTk.PhotoImage(level_picture(lv, BIG))
        c.create_image(0, 0, image=self._big_img, anchor="nw")
        c.configure(scrollregion=(0, 0, lv.width * BIG, lv.height * BIG))
        s = BIG / 32.0
        if self.show_arcs.get() and a.route:
            pts = route_trajectory(a)
            flat = [v for x, f in pts for v in (x * s, (f - 14) * s)]
            if len(flat) >= 4:
                c.create_line(*flat, fill="#28aa3c", width=2, dash=(4, 3), tags="arcs")
            for col, r in a.route_jumps:
                c.create_oval(col * BIG + 3, r * BIG + 3, (col + 1) * BIG - 3, (r + 1) * BIG - 3,
                              outline="#ff7f0e", width=2, tags="arcs")
        self.coin_items = {}
        for col, r in lv.coins:
            self.coin_items[(col, r)] = c.create_oval(col * BIG + 3, r * BIG + 3, (col + 1) * BIG - 3,
                                                     (r + 1) * BIG - 3, fill="#f1c232", outline="#b8860b",
                                                     tags="coin")
        for col, r in lv.enemies:
            x0, y0 = col * BIG, r * BIG
            c.create_oval(x0 + 1, y0 + 2, x0 + BIG - 1, y0 + BIG, fill="#dc78aa", outline="#8a3b62")
            c.create_oval(x0 + 4, y0 + 5, x0 + 7, y0 + 8, fill="white", outline="")
            c.create_oval(x0 + 9, y0 + 5, x0 + 12, y0 + 8, fill="white", outline="")
        sx, sy = lv.start
        self._draw_tux(sx * BIG + BIG / 2, (sy + 1) * BIG)
        # text
        lines = [f"Biome: {BIOMES[ind.biome]['label']}      Objectives: " +
                 "   ".join(f"{k} = {v:.2f}" for k, v in ind.obj.items())]
        lines += [f"  {k:<20} {v}" for k, v in ind.info.items()]
        self.tux_text.delete("1.0", "end"); self.tux_text.insert("1.0", "\n".join(lines))
        c.xview_moveto(0)

    def _draw_tux(self, x, feet):
        """A small penguin made of shapes, all tagged 'tux' so it can be moved."""
        c = self.big
        c.delete("tux")
        h, w = BIG * 1.0, BIG * 1.0
        c.create_oval(x - w / 2, feet - h, x + w / 2, feet, fill="#111", outline="", tags="tux")
        c.create_oval(x - w / 4, feet - h * 0.7, x + w / 3, feet - 1, fill="white", outline="", tags="tux")
        c.create_polygon(x + w / 3, feet - h * 0.75, x + w * 0.75, feet - h * 0.65, x + w / 3, feet - h * 0.55,
                         fill="#f5a623", outline="", tags="tux")
        c.create_oval(x + 1, feet - h * 0.85, x + 4, feet - h * 0.7, fill="white", outline="", tags="tux")
        self._tux_pos = (x, feet)

    # ================================================================ animations
    def _stop_anim(self):
        if self.anim_job:
            self.root.after_cancel(self.anim_job)
            self.anim_job = None

    def animate_flood(self):
        """Colour every reachable place in the order the 0-1 BFS finds it."""
        ind = self.selected
        if ind is None:
            return
        self._stop_anim()
        self._draw_big(ind)
        c = self.big
        c.delete("arcs")
        flood = ind.analysis.flood
        maxd = max([d for _, _, d in flood] + [1])
        cmap = colormaps["viridis_r"]
        state = {"k": 0}

        def step():
            n = max(1, int(3 * self.speed.get()))
            for _ in range(n):
                if state["k"] >= len(flood):
                    self.anim_job = None
                    c.tag_raise("coin"); c.tag_raise("tux")
                    return
                col, r, d = flood[state["k"]]
                rgba = cmap(d / maxd)
                color = "#%02x%02x%02x" % tuple(int(255 * v) for v in rgba[:3])
                c.create_rectangle(col * BIG + 2, r * BIG + 2, (col + 1) * BIG - 2, (r + 1) * BIG - 2,
                                   fill=color, outline="")
                c.create_text(col * BIG + BIG / 2, r * BIG + BIG / 2, text=str(d), fill="white", font=("", 8, "bold"))
                state["k"] += 1
            self._follow(flood[state["k"] - 1][0] * BIG)
            self.anim_job = self.root.after(30, step)
        self.status.set(f"Flood fill: Tux can stand on {len(flood)} places. The number is how many jumps "
                        f"are needed to get there (fewest-jumps search).")
        step()

    def animate_tux(self):
        """Move Tux frame by frame along the easiest route, using the real jump arcs."""
        ind = self.selected
        if ind is None or not ind.analysis.route:
            self.status.set("This level is not playable, there is no route to show."); return
        self._stop_anim()
        self._draw_big(ind)
        pts = route_trajectory(ind.analysis)
        s = BIG / 32.0
        c = self.big
        state = {"f": 0.0, "coins": 0, "last": None}
        jumps = len(ind.analysis.route_jumps)

        def step():
            f = int(state["f"])
            if f >= len(pts):
                self.anim_job = None
                self.status.set(f"Tux reached the goal: {jumps} jumps, {state['coins']} coins collected on the way.")
                return
            x, feet = pts[f]
            X, Y = x * s, feet * s
            px, py = self._tux_pos
            c.move("tux", X - px, Y - py)
            self._tux_pos = (X, Y)
            if state["last"] is None or abs(X - state["last"][0]) + abs(Y - state["last"][1]) > 5:
                c.create_oval(X - 1.5, Y - 9, X + 1.5, Y - 6, fill="#ff7f0e", outline="")
                state["last"] = (X, Y)
                c.tag_raise("tux")
            cell = (int(x // 32), int((feet - 16) // 32))
            if cell in self.coin_items:
                c.delete(self.coin_items.pop(cell)); state["coins"] += 1
            self._follow(X)
            state["f"] += 1.0 * self.speed.get()
            self.anim_job = self.root.after(15, step)
        self.status.set("Simulated Tux runs the route with the fewest jumps (SuperTux physics).")
        step()

    def _follow(self, X):
        total = self.selected.level.width * BIG
        view = self.big.winfo_width() or 1100
        self.big.xview_moveto(max(0.0, (X - view / 2) / total))

    # ================================================================ SuperTux
    def _name(self, ind):
        return f"Selected ({BIOMES[ind.biome]['label']}): " + ", ".join(f"{k[:5]} {v:.1f}" for k, v in ind.obj.items()
                                         if k in getattr(self, "cfg", Config()).objectives)

    def play(self):
        ind = self.selected
        if ind is None:
            return
        try:
            path = install_level(ind.level, self._name(ind))
        except OSError as e:
            messagebox.showerror("Could not write the level", str(e)); return
        exe = self.exe.get()
        where = ("Start Game  >  Contrib Levels  >  Evolved Levels (NSGA-II)  >  "
                 f"'{self._name(ind)}'")
        if not exe or not os.path.isfile(exe):
            messagebox.showinfo("Level installed", f"The level was put into SuperTux's level folder:\n{path}\n\n"
                                f"Start SuperTux yourself and choose:\n{where}\n\n"
                                "(Tip: set the path to supertux2.exe on the left to start it from here.)")
            return
        if os.name == "nt":
            # SuperTux 0.7 on Windows closes if it gets a level file path, so start it normally.
            subprocess.Popen([exe], cwd=os.path.dirname(exe))
            messagebox.showinfo("SuperTux is starting", f"In SuperTux choose:\n{where}")
        else:
            subprocess.Popen([exe, path])
        self.status.set(f"Level installed: {path}")

    def save(self):
        if self.selected is None:
            return
        p = filedialog.asksaveasfilename(defaultextension=".stl", filetypes=[("SuperTux level", "*.stl")])
        if p:
            save_stl(self.selected.level, p, name=self._name(self.selected))
            with open(os.path.splitext(p)[0] + "_genome.json", "w") as f:
                json.dump({"genome": self.selected.genome.tolist(), "objectives": self.selected.obj,
                           "info": self.selected.info}, f, indent=1)
            self.status.set(f"Saved {p}")

    def export(self):
        front = sorted(self.front, key=lambda p: p.obj[self.ax_x.get()])
        items = [(p.level, f"Evolved {i + 1:02d} ({BIOMES[p.biome]['label']}): " + ", ".join(f"{k[:5]} {v:.1f}" for k, v in p.obj.items()
                                                                if k in self.cfg.objectives), "")
                 for i, p in enumerate(front)]
        try:
            folder, paths = export_levelset(items)
        except OSError:
            folder, paths = export_levelset(items, base=OUT_DIR)
        messagebox.showinfo("Exported", f"{len(paths)} levels written to\n{folder}\n\nIn SuperTux: Start Game > "
                                        "Contrib Levels > Evolved Levels (NSGA-II)")


if __name__ == "__main__":
    root = tk.Tk()
    try:
        root.state("zoomed")          # maximise on Windows
    except tk.TclError:
        pass
    App(root)
    root.mainloop()
