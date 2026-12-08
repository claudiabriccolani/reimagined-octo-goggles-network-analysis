"""
Step 2 - Node centrality in the Florentine marriage and business networks.

Reads the files written by load_data.py (data/), computes normalised degree,
betweenness, closeness and eigenvector centrality for all 16 families,
writes one table per network to results/, prints the Medici's rank on every
measure, Freeman centralisation for the marriage network, and draws the
marriage network with node size ~ betweenness and colour ~ wealth.

Handling of disconnected graphs (marriage: 15 + 1 isolate;
business: 11 + 5 isolates)
----------------------------------------------------------------------------
* Degree, betweenness: defined on any graph. Isolates get 0. Both are
  normalised by the full n = 16, so scores are comparable across networks.
* Closeness: classic closeness (n-1)/sum(d) is undefined when some nodes
  are unreachable (d = infinity). We use the Wasserman & Faust (1994)
  correction, the networkx default: closeness is computed within the node's
  own component and multiplied by (r-1)/(n-1), where r is the component
  size. A family in a small component cannot score high just because its
  few neighbours are close; isolates get 0.
  Robustness check: harmonic centrality, sum(1/d) / (n-1) with 1/inf = 0,
  is computed as well. It is defined on disconnected graphs without any
  correction (Marchiori & Latora 2000).
* Eigenvector: the leading eigenvector of a disconnected graph sits on one
  component only, and it is not unique when components have the same
  leading eigenvalue. Every node outside the largest component in these
  data is an isolate (checked below), whose eigenvector centrality is 0 by
  definition (it has no neighbours to inherit status from). We therefore
  compute eigenvector centrality on the largest component, give isolates
  0, and rescale so the top family scores 1.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

MEASURES = ["degree", "betweenness", "closeness", "eigenvector"]
FOCAL = "Medici"


# --------------------------------------------------------------------------
# 1. Load data
# --------------------------------------------------------------------------
def load_graph(relation, attrs):
    """Undirected graph on all 16 families (isolates included)."""
    G = nx.Graph(name=relation)
    for row in attrs.itertuples(index=False):
        G.add_node(row.family, wealth=row.wealth, priorates=row.priorates)
    edges = pd.read_csv(DATA_DIR / f"{relation}_edges.csv")
    G.add_edges_from(edges[["source", "target"]].itertuples(index=False, name=None))
    return G


# --------------------------------------------------------------------------
# 2. Centrality measures
# --------------------------------------------------------------------------
def eigenvector_largest_component(G):
    """Eigenvector centrality on the largest component, 0 for isolates,
    rescaled so that max = 1."""
    components = sorted(nx.connected_components(G), key=len, reverse=True)
    giant, others = components[0], components[1:]
    non_isolates = [c for c in others if len(c) > 1]
    if non_isolates:
        # Not the case in Padgett's data; refuse to guess rather than
        # silently assign 0 to nodes that do have neighbours.
        raise ValueError(f"Non-trivial secondary components: {non_isolates}")

    ev = nx.eigenvector_centrality_numpy(G.subgraph(giant))
    top = max(ev.values())
    return {v: ev.get(v, 0.0) / top for v in G}


def centrality_table(G):
    """One row per family: four normalised centralities + robustness
    column + attributes."""
    scores = {
        "degree": nx.degree_centrality(G),                      # d / (n-1)
        "betweenness": nx.betweenness_centrality(G, normalized=True),
        "closeness": nx.closeness_centrality(G, wf_improved=True),
        "eigenvector": eigenvector_largest_component(G),
        "harmonic": {v: h / (len(G) - 1)
                     for v, h in nx.harmonic_centrality(G).items()},
    }
    df = pd.DataFrame(scores).rename_axis("family").reset_index()
    df["wealth"] = df["family"].map(nx.get_node_attributes(G, "wealth"))
    # TODO(priorates): 0 is treated as a real value ("no seats held").
    # In the distributed data (ergm / Wasserman & Faust) a 0 may also stand
    # for a missing value for some families (Barbadori, Ginori, Lamberteschi,
    # Pazzi, Pucci, Tornabuoni). Check against Padgett & Ansell (1993) and
    # Wasserman & Faust (1994, App. B) before using priorates in any
    # inferential step; if missing, recode to NaN here.
    df["priorates"] = df["family"].map(nx.get_node_attributes(G, "priorates"))
    df["degree_raw"] = df["family"].map(dict(G.degree()))
    return (df.sort_values(["betweenness", "degree"], ascending=False)
              .reset_index(drop=True))


def ranks(df, measures):
    """Rank 1 = most central. Ties share the best rank ('min' method)."""
    return df.set_index("family")[measures].rank(ascending=False, method="min").astype(int)


# --------------------------------------------------------------------------
# 3. Freeman centralisation
# --------------------------------------------------------------------------
def freeman_centralization(scores, max_sum):
    """Sum of (max score - score_i) divided by the largest value that sum
    can take in a graph of the same size (always reached by a star)."""
    c = list(scores.values())
    return sum(max(c) - x for x in c) / max_sum


def freeman_marriage(G):
    n = len(G)
    # Star on n nodes, normalised scores:
    #  degree:      centre 1, leaves 1/(n-1)  -> max sum = (n-1)(1 - 1/(n-1)) = n-2
    #  betweenness: centre 1, leaves 0        -> max sum = n-1
    return {
        "degree": freeman_centralization(nx.degree_centrality(G), n - 2),
        "betweenness": freeman_centralization(
            nx.betweenness_centrality(G, normalized=True), n - 1),
    }


# --------------------------------------------------------------------------
# 4. Figure
# --------------------------------------------------------------------------
# Single-hue sequential ramp (light -> dark blue) for wealth
WEALTH_CMAP = LinearSegmentedColormap.from_list(
    "wealth_blue", ["#9dc8f7", "#519ced", "#2370cd", "#1757ac", "#0e3d7e"])
SIZE_MIN, SIZE_SCALE = 90, 2600          # marker area (pt^2) = min + scale * b


def layout(G):
    """Deterministic layout: Kamada-Kawai on the largest component,
    isolates placed in a column on the right."""
    comps = sorted(nx.connected_components(G), key=len, reverse=True)
    pos = nx.kamada_kawai_layout(G.subgraph(comps[0]))
    isolates = sorted(v for c in comps[1:] for v in c)
    xmax = max(x for x, _ in pos.values())
    for i, v in enumerate(isolates):
        pos[v] = (xmax + 0.45, -0.8 + 0.35 * i)
    return pos


def plot_marriage(G, df, path):
    b = df.set_index("family")["betweenness"]
    wealth = nx.get_node_attributes(G, "wealth")
    nodes = list(G)
    pos = layout(G)

    fig, ax = plt.subplots(figsize=(9, 7), dpi=200)
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color="#b5b5b5", width=1.2)
    sc = nx.draw_networkx_nodes(
        G, pos, nodelist=nodes, ax=ax,
        node_size=[SIZE_MIN + SIZE_SCALE * b[v] for v in nodes],
        node_color=[wealth[v] for v in nodes], cmap=WEALTH_CMAP,
        vmin=0, vmax=max(wealth.values()),
        edgecolors="#ffffff", linewidths=1.5)   # white ring separates overlaps

    for v, (x, y) in pos.items():
        r = (SIZE_MIN + SIZE_SCALE * b[v]) ** 0.5 / 2          # radius in pt
        ax.annotate(v, (x, y), xytext=(0, r + 4), textcoords="offset points",
                    ha="center", va="bottom", fontsize=9, color="#222222",
                    fontweight="bold" if v == FOCAL else "normal",
                    path_effects=[pe.withStroke(linewidth=3, foreground="white")])

    cbar = fig.colorbar(sc, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("Wealth, 1427 (thousand lira)", fontsize=9, color="#444444")
    cbar.ax.tick_params(labelsize=8, colors="#444444")
    cbar.outline.set_visible(False)

    handles = [Line2D([], [], marker="o", linestyle="", color="#9a9a9a",
                      markeredgecolor="white",
                      markersize=(SIZE_MIN + SIZE_SCALE * s) ** 0.5,
                      label=f"{s:.2f}") for s in (0, 0.25, 0.5)]
    ax.legend(handles=handles, title="Betweenness (normalised)",
              loc="lower left", frameon=False, fontsize=8, title_fontsize=8,
              labelspacing=3.2, borderpad=1.2, handletextpad=2.0)

    ax.set_title("Florentine marriage network: node size = betweenness, "
                 "colour = wealth", fontsize=11, loc="left", color="#222222")
    ax.text(0, -0.02, "Data: Padgett & Ansell (1993), 16 families. "
            "Pucci (right) has no marriage ties.",
            transform=ax.transAxes, fontsize=7.5, color="#666666", va="top")
    ax.margins(0.12)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------
# 5. Main
# --------------------------------------------------------------------------
def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    attrs = pd.read_csv(DATA_DIR / "attributes.csv")
    graphs = {rel: load_graph(rel, attrs) for rel in ("marriage", "business")}

    pd.set_option("display.width", 140)
    for rel, G in graphs.items():
        df = centrality_table(G)
        df.round(4).to_csv(RESULTS_DIR / f"centrality_{rel}.csv", index=False)

        print(f"\n=== {rel.upper()} network (n = {len(G)}) ===")
        print(df.round(3).to_string(index=False))

        r = ranks(df, MEASURES + ["harmonic"])
        print(f"\n{FOCAL} rank (1 = most central, of {len(G)}; ties share rank):")
        for m in MEASURES + ["harmonic"]:
            tied = (r[m] == r.loc[FOCAL, m]).sum() - 1
            note = f"  (tied with {tied} other)" if tied else ""
            label = m if m != "harmonic" else "harmonic (robustness check)"
            print(f"  {label:<28} {r.loc[FOCAL, m]:>2}{note}")

        bt = df.set_index("family")["betweenness"]
        rival = bt.drop(FOCAL).idxmax()
        print(f"\nBetweenness: {FOCAL} {bt[FOCAL]:.3f} vs. best other family "
              f"({rival}) {bt[rival]:.3f}: difference {bt[FOCAL] - bt[rival]:+.3f}, "
              f"ratio {bt[FOCAL] / bt[rival]:.2f}x")

    fc = freeman_marriage(graphs["marriage"])
    print("\nFreeman centralisation, marriage network (0 = all equal, 1 = star):")
    for m, v in fc.items():
        print(f"  {m:<12} {v:.3f}")
    pd.DataFrame([fc]).round(4).to_csv(
        RESULTS_DIR / "freeman_centralization_marriage.csv", index=False)

    marriage_df = centrality_table(graphs["marriage"])
    plot_marriage(graphs["marriage"], marriage_df,
                  RESULTS_DIR / "marriage_betweenness.png")
    print(f"\nFiles written to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
