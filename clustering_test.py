"""
Step 5 - Structural holes via the local clustering coefficient in the
marriage network, and a degree-preserving null test for the Medici.

Measure
-------
Local clustering coefficient of family i (nx.clustering):
    C_i = t_i / (k_i (k_i - 1) / 2)
the share of pairs of i's contacts that are themselves tied (t_i = ties
among i's k_i contacts). Low C_i = i's contacts are not tied to each other
= i sits on structural holes (a bridge between them).

C_i is undefined for k_i < 2: there is no pair of contacts. networkx
returns 0 for these families, which would make families with a single
marriage (and the isolate Pucci) look like perfect bridges. We report NaN
for them instead (column `clustering`) and keep networkx's raw value in
`clustering_nx` for transparency. The Medici have k = 6 in every random
network, so the null test is unaffected.

Null test
---------
The Medici's clustering is compared with the SAME 10,000 degree-preserving
random networks as in step 4: generator and seed imported from
medici_test.py. The script checks that it reproduces step 4's null mean of
the Medici's betweenness. One-sided test, lower tail:
    p = share of random networks with Medici clustering <= observed.
Results are also given for the subset of random networks in which the 15
non-isolated families form a single component.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from medici_test import (FOCAL, N_SAMPLES, SEED, degree_preserving_samples,
                         load_marriage)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"


# --------------------------------------------------------------------------
# Observed clustering for all families
# --------------------------------------------------------------------------
def clustering_table(G):
    attrs = pd.read_csv(DATA_DIR / "attributes.csv").set_index("family")
    df = pd.DataFrame({
        "degree": dict(G.degree()),
        "ties_among_contacts": nx.triangles(G),
        "clustering_nx": nx.clustering(G),
    }).rename_axis("family")
    df["clustering"] = df["clustering_nx"].where(df["degree"] >= 2)  # NaN if k < 2
    df = df[["degree", "ties_among_contacts", "clustering", "clustering_nx"]]
    df = df.join(attrs)
    return df.sort_values(["clustering", "degree"], ascending=[True, False],
                          na_position="last").reset_index()


# --------------------------------------------------------------------------
# Null distribution for the Medici node
# --------------------------------------------------------------------------
def medici_stats(G):
    non_isolated = [v for v in G if G.degree(v) > 0]
    return {
        "clustering": nx.clustering(G, FOCAL),
        "betweenness": nx.betweenness_centrality(G, normalized=True)[FOCAL],
        "connected": nx.is_connected(G.subgraph(non_isolated)),
    }


def check_same_networks(null):
    """The random networks must be those of step 4: compare the null mean of
    the Medici's betweenness with the value saved by medici_test.py."""
    step4 = pd.read_csv(RESULTS_DIR / "medici_null.csv")
    ref = step4.query("statistic == 'medici_betweenness' and "
                      "subset == 'all degree-preserving graphs'")["null_mean"].item()
    got = round(null["betweenness"].mean(), 4)
    assert got == ref, f"random networks differ from step 4 ({got} vs {ref})"


def summarise(observed, null, subset):
    x, obs = null["clustering"].to_numpy(), observed["clustering"]
    return {
        "statistic": "medici_clustering", "subset": subset,
        "n_samples": len(x), "tail": "lower", "observed": obs,
        "null_mean": x.mean(), "null_p5": np.percentile(x, 5),
        "p_one_sided": np.mean(x <= obs + 1e-12),  # share <= observed
    }


# --------------------------------------------------------------------------
# Figure (same style as results/medici_null.png)
# --------------------------------------------------------------------------
def plot(observed, null, summary, path):
    x, obs = null["clustering"].to_numpy(), observed["clustering"]
    s = summary.iloc[0]
    fig, ax = plt.subplots(figsize=(6.5, 3.8), dpi=200)
    # With k = 6, C = t / 15 takes only the values 0, 1/15, 2/15, ...
    values, counts = np.unique(np.round(x, 6), return_counts=True)
    ax.bar(values, counts, width=(1 / 15) * 0.8, color="#84b9f3")
    ax.axvline(s["null_p5"], color="#555555", linewidth=1, linestyle=(0, (3, 3)))
    ax.axvline(obs, color="#0e3d7e", linewidth=2)
    ax.text(0.98, 0.96,
            f"observed: {obs:.3f}\n"
            f"null mean {s['null_mean']:.3f}, 5th pct {s['null_p5']:.3f}\n"
            f"one-sided p = {s['p_one_sided']:.4f}\n"
            f"(lower = more of a bridge)",
            transform=ax.transAxes, ha="right", va="top", fontsize=8,
            color="#222222", zorder=5,
            bbox=dict(facecolor="white", edgecolor="none", pad=2))
    ax.set_xlim(-0.04, max(x.max(), obs) + 0.06)
    ax.set_ylim(0, counts.max() * 1.45)
    ax.set_title("Local clustering of the Medici node", fontsize=10, loc="left",
                 color="#222222")
    ax.set_xlabel("Clustering coefficient (share of partner pairs that are "
                  "themselves tied)", fontsize=9, color="#444444")
    ax.set_ylabel(f"Random networks (of {len(null):,})", fontsize=9,
                  color="#444444")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#999999")
    ax.tick_params(labelsize=8, colors="#444444")
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    fig.suptitle("Medici vs 10,000 random networks with the same degree "
                 "sequence", fontsize=11, x=0.01, ha="left", color="#222222")
    fig.text(0.01, -0.04,
             "Solid line: observed value. Dashed line: 5th percentile of the "
             "null.\nSame random networks as results/medici_null.png.",
             fontsize=7.5, color="#666666")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    G = load_marriage()

    table = clustering_table(G)
    table.round(4).to_csv(RESULTS_DIR / "clustering_marriage.csv", index=False)

    observed = medici_stats(G)
    null = pd.DataFrame(medici_stats(H) for H in degree_preserving_samples(G))
    check_same_networks(null)

    connected = null[null["connected"]]
    summary = pd.DataFrame([
        summarise(observed, null, "all degree-preserving graphs"),
        summarise(observed, connected, "connected graphs only"),
    ])
    summary.round(4).to_csv(RESULTS_DIR / "medici_clustering.csv", index=False)
    plot(observed, null, summary.iloc[[0]], RESULTS_DIR / "medici_clustering.png")

    pd.set_option("display.width", 160)
    print("=== Local clustering, marriage network (NaN = degree < 2) ===")
    print(table.round(3).to_string(index=False))
    defined = table["clustering"].notna()
    rank = table.loc[defined, "clustering"].rank(method="min")[
        table["family"] == FOCAL].item()
    print(f"\n{FOCAL}: rank {int(rank)} of {defined.sum()} families with "
          f"degree >= 2 (1 = lowest clustering; ties share rank)")
    print(f"\n=== {FOCAL} vs degree-preserving null ===")
    print(summary.round(4).to_string(index=False))
    print(f"\n{N_SAMPLES:,} samples, seed {SEED} (same networks as step 4); "
          f"{len(connected):,} connected.")
    print(f"Files written to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
