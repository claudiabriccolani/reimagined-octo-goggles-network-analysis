"""
Step 4 - Is the Medici's brokerage more than their number of marriages
implies? A degree-preserving null model.

Reads data/ (attributes, marriage edge list) and compares the observed
marriage network with 10,000 random networks that have exactly the same
degree sequence (every family keeps its number of marriage ties; Pucci
stays an isolate). For each random network we record:

  * betweenness of the Medici node (the node that keeps the Medici's 6 ties)
  * the maximum betweenness of any family
  * Freeman betweenness centralisation

Null model
----------
Random graphs are drawn with the double-edge swap Markov chain (Milo et al.
2002; Viger & Latapy 2005): pick two edges a-b and c-d and rewire them to
a-d and c-b, rejecting the swap if it would create a self-loop or a
duplicate edge. Every swap keeps all degrees unchanged, and the graph stays
simple. This is preferred to networkx.configuration_model, which produces
multigraphs whose self-loops and multi-edges would have to be deleted,
altering the very degrees we want to hold fixed.

Sampling: one chain started from the observed graph, BURN_IN = 100*m swaps
discarded, then one sample every THIN = 10*m swaps (m = 20 edges). The
lag-1 autocorrelation of the sampled Medici betweenness is printed as a
check that consecutive samples are close to independent.

Random graphs may be disconnected. The main test uses all of them (the
plain degree-preserving null). As a robustness check the same tests are
repeated on the subset in which the 15 non-isolated families still form a
single component, like the observed network. Fragmented graphs have fewer
paths to broker, so this subset is the stricter comparison.

p-values are one-sided (upper tail), (k + 1) / (N + 1), where k counts null
values >= observed. The hypothesis is directional: the Medici broker MORE
than chance. Two-sided tests are ill-defined here because these null
distributions are bounded at 0 and skewed.
"""

import random
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

N_SAMPLES = 10_000
SEED = 20261215
FOCAL = "Medici"


def load_marriage():
    attrs = pd.read_csv(DATA_DIR / "attributes.csv")
    G = nx.Graph()
    G.add_nodes_from(attrs["family"])                # keep Pucci
    edges = pd.read_csv(DATA_DIR / "marriage_edges.csv")
    G.add_edges_from(edges[["source", "target"]].itertuples(index=False, name=None))
    return G


def freeman_betweenness(bt, n):
    """Freeman centralisation of normalised betweenness; star = 1."""
    c = np.fromiter(bt.values(), float)
    return (c.max() - c).sum() / (n - 1)


def statistics(G):
    bt = nx.betweenness_centrality(G, normalized=True)
    non_isolated = [v for v in G if G.degree(v) > 0]
    return {
        "medici_betweenness": bt[FOCAL],
        "max_betweenness": max(bt.values()),
        "freeman_betweenness": freeman_betweenness(bt, len(G)),
        "connected": nx.is_connected(G.subgraph(non_isolated)),
    }


def degree_preserving_samples(G, seed=SEED, n_samples=N_SAMPLES):
    """Yield n_samples degree-preserving random graphs from a double-edge-swap
    chain. Also used by clustering_test.py, so that both tests are computed on the
    very same random networks.

    The same graph object is mutated and re-yielded: compute what you need
    from it before asking for the next sample.
    """
    rng = random.Random(seed)
    m = G.number_of_edges()
    burn_in, thin = 100 * m, 10 * m
    H = G.copy()
    nx.double_edge_swap(H, nswap=burn_in, max_tries=burn_in * 100, seed=rng)
    degrees = dict(G.degree())
    for _ in range(n_samples):
        nx.double_edge_swap(H, nswap=thin, max_tries=thin * 100, seed=rng)
        assert dict(H.degree()) == degrees, "degree sequence changed"
        yield H


def sample_null(G):
    return pd.DataFrame(statistics(H) for H in degree_preserving_samples(G))


def summarise(observed, null, subset):
    rows = []
    for stat in ("medici_betweenness", "max_betweenness", "freeman_betweenness"):
        x, obs = null[stat].to_numpy(), observed[stat]
        k = int(np.sum(x >= obs - 1e-12))
        rows.append({
            "statistic": stat, "subset": subset, "n_samples": len(x),
            "observed": obs, "null_mean": x.mean(),
            "null_p95": np.percentile(x, 95),
            "share_null_ge_observed": k / len(x),
            "p_one_sided": (k + 1) / (len(x) + 1),
        })
    return rows


# --------------------------------------------------------------------------
# Figure
# --------------------------------------------------------------------------
PANELS = [
    ("medici_betweenness", "Betweenness of the Medici node"),
    ("max_betweenness", "Highest betweenness of any family"),
    ("freeman_betweenness", "Freeman betweenness centralisation"),
]


def plot(observed, null, summary, path):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), dpi=200, sharey=True)
    main = summary.set_index("statistic")
    top = 0
    for ax, (stat, title) in zip(axes, PANELS):
        x, obs = null[stat], observed[stat]
        hi = max(x.max(), obs) * 1.08
        counts, _, _ = ax.hist(x, bins=np.linspace(0, hi, 41), color="#84b9f3",
                               edgecolor="white", linewidth=0.6)
        top = max(top, counts.max())
        p95 = main.loc[stat, "null_p95"]
        ax.axvline(p95, color="#555555", linewidth=1, linestyle=(0, (3, 3)))
        ax.axvline(obs, color="#0e3d7e", linewidth=2)
        ax.text(0.02, 0.96,
                f"observed: {obs:.3f}\n"
                f"null mean {main.loc[stat, 'null_mean']:.3f}, "
                f"95th pct {p95:.3f}\n"
                f"one-sided p = {main.loc[stat, 'p_one_sided']:.4f}",
                transform=ax.transAxes, ha="left", va="top", fontsize=8,
                color="#222222", zorder=5,
                bbox=dict(facecolor="white", edgecolor="none", pad=2))
        ax.set_title(title, fontsize=10, loc="left", color="#222222")
        ax.set_xlim(0, hi)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#999999")
        ax.tick_params(labelsize=8, colors="#444444")
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
        ax.set_axisbelow(True)
    axes[0].set_ylim(0, top * 1.3)                     # shared y; label headroom
    axes[0].set_ylabel(f"Random networks (of {len(null):,})", fontsize=9,
                       color="#444444")
    fig.suptitle("Marriage network vs 10,000 random networks with the same "
                 "degree sequence", fontsize=11, x=0.01, ha="left",
                 color="#222222")
    fig.text(0.01, -0.03,
             "Solid line: observed value. Dashed line: 95th percentile of the "
             "null distribution. Betweenness normalised over 16 families.",
             fontsize=7.5, color="#666666")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    G = load_marriage()
    observed = statistics(G)
    null = sample_null(G)

    rows = summarise(observed, null, "all degree-preserving graphs")
    connected = null[null["connected"]]
    rows += summarise(observed, connected, "connected graphs only")
    summary = pd.DataFrame(rows)
    summary.round(4).to_csv(RESULTS_DIR / "medici_null.csv", index=False)
    plot(observed, null, summary[summary["subset"].str.startswith("all")],
         RESULTS_DIR / "medici_null.png")

    pd.set_option("display.width", 160)
    print(summary.round(4).to_string(index=False))
    lag1 = np.corrcoef(null["medici_betweenness"][:-1],
                       null["medici_betweenness"][1:])[0, 1]
    print(f"\n{len(null):,} samples, seed {SEED}; "
          f"{len(connected):,} ({len(connected) / len(null):.0%}) connected.")
    print(f"Lag-1 autocorrelation of Medici betweenness: {lag1:.3f} "
          f"(near 0 = consecutive samples close to independent)")
    share_top = (null["medici_betweenness"] >= null["max_betweenness"] - 1e-12).mean()
    print(f"Share of random networks in which the Medici node is the top broker: "
          f"{share_top:.1%}")
    print(f"Files written to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
