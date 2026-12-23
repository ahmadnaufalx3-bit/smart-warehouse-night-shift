"""Charts and export for the actual Night Shift simulation state."""
from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
from io import BytesIO
import json
from pathlib import Path
import statistics

from matplotlib.figure import Figure
from matplotlib.colors import ListedColormap, BoundaryNorm
import numpy as np
import pygame

from genetic_algorithm import run_ga, run_brute_force
from pathfinding import astar, bfs

STYLE = {"bg":"#101613", "panel":"#1c2420", "text":"#eee6cf",
         "muted":"#a6ad9b", "grid":"#37443a", "gold":"#e0b36c",
         "green":"#8fb87b", "blue":"#81acc4", "red":"#ca6555"}
COLORS = [STYLE["gold"], STYLE["blue"], STYLE["green"]]


def axes(fig, *args):
    ax = fig.add_subplot(*args)
    ax.set_facecolor(STYLE["panel"])
    ax.tick_params(colors=STYLE["muted"], labelsize=9)
    for spine in ax.spines.values():
        spine.set_color(STYLE["grid"])
    ax.xaxis.label.set_color(STYLE["muted"])
    ax.yaxis.label.set_color(STYLE["muted"])
    ax.grid(axis="y", color=STYLE["grid"], alpha=.6)
    return ax


def figure(size=(12.4, 6.4)):
    return Figure(figsize=size, dpi=100, facecolor=STYLE["bg"], layout="constrained")


def title(ax, text):
    ax.set_title(text, color=STYLE["text"], loc="left", fontsize=13, pad=10)


def legend(ax):
    ax.legend(facecolor=STYLE["panel"], edgecolor=STYLE["grid"],
              labelcolor=STYLE["text"], fontsize=9, loc="best")


def route(ax, game, result, color):
    grid = np.asarray(game.env.grid)
    ax.imshow(grid, cmap=ListedColormap(["#29332d","#667164","#86765b","#56777d"]),
              norm=BoundaryNorm([-2,0,2,4,6],4))
    ax.set_xticks(range(0,game.env.cols,2))
    ax.set_yticks(range(0,game.env.rows,2))
    ax.grid(False)
    for i, w in enumerate(game.windows):
        ax.text(w.pos[1], w.pos[0], str(i+1), ha="center", va="center",
                color=STYLE["text"], fontsize=8,
                bbox={"facecolor":STYLE["bg"], "edgecolor":"none", "pad":1})
    if result.path:
        rows, cols = zip(*result.path)
        ax.plot(cols,rows,color=color,lw=2.6,marker=".",ms=3)
        ax.scatter([cols[0],cols[-1]],[rows[0],rows[-1]],c=[STYLE["green"],STYLE["red"]],s=50,zorder=4)
    title(ax, f"{result.algorithm} | {result.steps} langkah, biaya {result.cost}")
    ax.set_xlabel(f"{result.expanded} simpul diperiksa  /  {result.time_ms:.3f} ms")


def overview(game):
    fig=figure()
    route(axes(fig,2,2,1),game,game.a_result,STYLE["gold"])
    route(axes(fig,2,2,2),game,game.b_result,STYLE["blue"])
    priorities(axes(fig,2,2,3),game)
    convergence(axes(fig,2,2,4),game)
    return fig


def priorities(ax,game):
    score=game.scores
    bars=ax.bar([str(i+1) for i in range(8)],score,
                color=[STYLE["red"] if s>=65 else STYLE["gold"] if s>=38 else STYLE["green"] for s in score])
    ax.bar_label(bars,fmt="%.1f",color=STYLE["text"],fontsize=8,padding=3)
    ax.set_ylim(0,110)
    ax.set_xlabel("Jendela")
    ax.set_ylabel("Skor prioritas")
    title(ax,"Logika Fuzzy | prioritas per jendela")


def convergence(ax,game):
    history=game.ga.history_best
    ax.plot(range(1,len(history)+1),history,color=STYLE["gold"],lw=2.3)
    ax.set_xlabel("Generasi")
    ax.set_ylabel("Objektif (lebih kecil lebih baik)")
    title(ax,f"Genetic Algorithm | terbaik {game.ga.best_objective:.2f}")
    ax.text(.02,.06,"Urutan: "+" - ".join(str(i+1) for i in game.order),
            transform=ax.transAxes,color=STYLE["text"],fontsize=10)


def search_figure(game):
    fig=figure()
    route(axes(fig,2,2,1),game,game.a_result,STYLE["gold"])
    route(axes(fig,2,2,2),game,game.b_result,STYLE["blue"])
    for i,(field,label) in enumerate([("cost","Biaya total"),("expanded","Simpul diperiksa")]):
        ax=axes(fig,2,2,3+i)
        bars=ax.bar(["A*","BFS"], [getattr(game.a_result,field),getattr(game.b_result,field)],color=COLORS[:2],width=.45)
        ax.bar_label(bars,color=STYLE["text"],padding=4)
        ax.set_ylim(0,max(1,max(b.get_height() for b in bars)*1.25))
        title(ax,label)
    return fig


def fuzzy_figure(game):
    fig=figure()
    for i,(variable,label) in enumerate([(game.fuzzy.deadline,"Estimasi ketahanan (0–24)"),
                                         (game.fuzzy.sensitivitas,"Ancaman / kerusakan (0–10)"),
                                         (game.fuzzy.prioritas,"Keluaran prioritas (0–100)")]):
        ax=axes(fig,2,2,i+1)
        for (name,term),color in zip(variable.terms.items(),COLORS):
            ax.plot(variable.universe,term.mf,color=color,lw=2,label=name)
        ax.set_ylim(-.05,1.1)
        ax.set_ylabel("Derajat keanggotaan")
        title(ax,label)
        legend(ax)
    priorities(axes(fig,2,2,4),game)
    return fig


def ga_figure(game):
    fig=figure()
    convergence(axes(fig,2,1,1),game)
    ax=axes(fig,2,1,2)
    labels=[f"J{i+1}" for i in game.order]
    ax.bar(labels,[game.scores[i] for i in game.order],color=STYLE["green"])
    ax.set_ylabel("Prioritas")
    ax.set_xlabel("Urutan kunjungan hasil GA")
    title(ax,f"Biaya jalur {game.ga.path_cost}  |  penalti Fuzzy {game.ga.priority_penalty:.2f}")
    return fig


PAGES={"Ringkasan":overview,"A* / BFS":search_figure,"Fuzzy Logic":fuzzy_figure,"Genetic Algorithm":ga_figure}


def render(game,page):
    buf=BytesIO()
    PAGES[page](game).savefig(buf,format="png")
    buf.seek(0)
    return pygame.image.load(buf).convert()


def export(game):
    stamp=datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out=Path(__file__).parent/"outputs"/"night_shift"/stamp
    out.mkdir(parents=True)
    for name, function in zip(("ringkasan","astar_bfs","fuzzy_membership","ga_convergence"),PAGES.values()):
        function(game).savefig(out/f"{name}.png",dpi=160)
    data={
        "mode":game.mode,"wave":game.wave,"health":game.health,
        "algorithm":game.algorithm,"target":game.target+1,
        "search":[asdict(game.a_result),asdict(game.b_result)],
        "fuzzy":[{"window":i+1,"remaining":d,"threat":t,"priority":s}
                 for i,((d,t),s) in enumerate(zip(game.fuzzy_inputs,game.scores))],
        "ga":asdict(game.ga),"ga_window_order":[i+1 for i in game.order],
    }
    (out/"hasil.json").write_text(json.dumps(data,indent=2),encoding="utf-8")
    return out


def experiments(game):
    """Repeat the PDF's prescribed experiments using the survival map."""
    out=export(game)
    pairs=[(game.env.start, w.pos) for w in game.windows[:5]]
    # Include a weighted-cost disagreement if one is available.
    for a in game.windows:
        for b in game.windows:
            if a.pos!=b.pos and astar(game.env,a.pos,b.pos).cost < bfs(game.env,a.pos,b.pos).cost:
                pairs.append((a.pos,b.pos))
                break
        if len(pairs)>5:
            break
    search=[]
    for start,goal in pairs:
        for fn in (astar,bfs):
            runs=[fn(game.env,start,goal) for _ in range(10)]
            row=asdict(runs[-1])
            row["avg_time_ms"]=statistics.mean(r.time_ms for r in runs)
            search.append(row)
    fuzzy=[]
    for d,t in [(0,0),(0,10),(4,2),(12,5),(20,8),(24,0),(24,10)]:
        score,category=game.fuzzy.evaluate(d,t)
        fuzzy.append({"remaining":d,"threat":t,"score":score,"category":category})
    ga=[]
    for population,generations,mutation in [(24,30,.15),(36,45,.2),(48,60,.25),(64,80,.3)]:
        runs=[run_ga(game.matrix,game.scores,alpha=.6,population_size=population,
                     generations=generations,mutation_rate=mutation,seed=seed) for seed in range(5)]
        values=[r.best_objective for r in runs]
        ga.append({"population":population,"generations":generations,"mutation":mutation,
                   "seeds":list(range(5)),"best":min(values),"mean":statistics.mean(values),
                   "stdev":statistics.stdev(values),"runs":[asdict(r) for r in runs]})
    brute=run_brute_force(game.matrix,game.scores,alpha=.6)
    scenarios=[]
    for name, high in [("Ancaman J1/J7/J8", {0,6,7}), ("Ancaman J3/J4/J5", {2,3,4})]:
        inputs=[(0,10) if i in high else (24,0) for i in range(8)]
        scores=[game.fuzzy.evaluate(*pair)[0] for pair in inputs]
        result=run_ga(game.matrix,scores,alpha=.6,population_size=36,generations=45)
        scenarios.append({"name":name,"inputs":inputs,"scores":scores,
                          "order":[i+1 for i in result.best_order],"objective":result.best_objective})
    (out/"eksperimen.json").write_text(json.dumps({"search":search,"fuzzy":fuzzy,"ga":ga,
        "brute_force":asdict(brute),"fuzzy_scenarios":scenarios},indent=2),encoding="utf-8")
    fig=figure()
    for i,field in enumerate(["cost","expanded","steps","avg_time_ms"]):
        ax=axes(fig,2,2,i+1)
        x=np.arange(len(pairs))
        ax.bar(x-.18,[r[field] for r in search[::2]],.36,label="A*",color=COLORS[0])
        ax.bar(x+.18,[r[field] for r in search[1::2]],.36,label="BFS",color=COLORS[1])
        ax.set_xticks(x,[str(i+1) for i in range(len(pairs))])
        ax.set_xlabel("Pasangan titik")
        title(ax,{"cost":"Biaya","expanded":"Simpul diperiksa","steps":"Langkah","avg_time_ms":"Waktu rata-rata (ms)"}[field])
        legend(ax)
    fig.savefig(out/"eksperimen_pencarian.png",dpi=160)
    fig=figure()
    ax=axes(fig,2,1,1)
    for i,row in enumerate(ga):
        best=min(row["runs"],key=lambda r:r["best_objective"])
        ax.plot(range(1,len(best["history_best"])+1),best["history_best"],label=f"P={row['population']}, G={row['generations']}")
    ax.axhline(brute.best_objective,color=STYLE["red"],ls="--",label="Brute Force")
    title(ax,"Konvergensi terbaik per kombinasi parameter")
    ax.set_xlabel("Generasi")
    legend(ax)
    ax=axes(fig,2,1,2)
    ax.bar(range(4),[r["mean"] for r in ga],yerr=[r["stdev"] for r in ga],color=STYLE["green"],capsize=4)
    ax.set_xticks(range(4),[str(r["population"]) for r in ga])
    ax.set_xlabel("Ukuran populasi (5 seed per konfigurasi)")
    ax.set_ylabel("Objektif")
    title(ax,"Rata-rata dan simpangan baku")
    fig.savefig(out/"eksperimen_ga.png",dpi=160)
    fig=figure()
    ax=axes(fig,2,1,1)
    bars=ax.bar([f"({row['remaining']}, {row['threat']})" for row in fuzzy],
                [row["score"] for row in fuzzy],color=STYLE["green"])
    ax.bar_label(bars,fmt="%.1f",color=STYLE["text"],padding=3)
    ax.set_ylim(0,108)
    ax.set_xlabel("(Estimasi ketahanan, ancaman)")
    title(ax,"Uji tujuh kombinasi masukan Fuzzy")
    ax=axes(fig,2,1,2)
    positions=np.arange(8)
    for i,row in enumerate(scenarios):
        ax.bar(positions+(i-.5)*.36,row["scores"],.36,label=row["name"],color=COLORS[i])
    ax.set_xticks(positions,[f"J{i+1}" for i in range(8)])
    title(ax,"Perubahan prioritas dan urutan GA")
    ax.set_ylabel("Prioritas")
    legend(ax)
    ax.set_xlabel("  |  ".join(" - ".join(map(str,row["order"])) for row in scenarios))
    fig.savefig(out/"eksperimen_fuzzy.png",dpi=160)
    return out
