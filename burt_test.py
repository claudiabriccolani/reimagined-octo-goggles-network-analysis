"""
Step 5 - Burt's structural holes: constraint and effective size in the
marriage network, and a degree-preserving null test for the Medici.

Measures (Burt 1992; unweighted, undirected graph)
--------------------------------------------------
* Constraint of family i:
      c_i = sum_j ( p_ij + sum_{q != i,j} p_iq * p_qj )^2
  where p_ij = 1 / degree(i) is the share of i's ties invested in j.
  A tie to j constrains i more when i's other contacts are also tied to j
  (indirect investment). Low constraint = contacts not tied to each other =
  i spans structural holes (a bridge). Minimum for degree k with no ties
  among contacts: 1/k.
* Effective size: number of contacts minus their redundancy,
      ES_i = k - 2t / k
  (Borgatti 1997), t = number of ties among i's contacts. With no ties among
  contacts ES = k; every tie among them lowers it.
* Efficiency: ES / k, the share of contacts that are non-redundant;
  this removes the mechanical dependence of ES on degree.
Both are undefined for isolates (Pucci): reported as NaN.

Null test
---------
The Medici's constraint and effective size are compared with the SAME
10,000 degree-preserving random networks as in step 4 (generator and seed
imported from medici_test.py; the script checks that it reproduces step 4's
null mean of the Medici's betweenness). One-sided p-values, (k + 1) / (N + 1):
  constraint      lower tail (low constraint = bridge)
  effective size  upper tail (high effective size = bridge)
As in step 4, results are also given for the subset of random networks in
which the 15 non-isolated families form a single component.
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

# stat -> (label, tail that indicates brokerage)
STATS = {
    "constraint": ("Constraint of the Medici node", "lower"),
    "effective_size": ("Effective size of the Medici node", "upper"),
}


# --------------------------------------------------------------------------
# Observed measures for all families
# --------------------------------------------------------------------------
def burt_table(G):
    attrs = pd.read_csv(DATA_DIR / "attributes.csv").set_index("family")
    constraint = nx.constraint(G)                   # NaN for isolates
    eff = nx.effective_size(G)                      # NaN for isolates
    df = pd.DataFrame({
        "degree": dict(G.degree()),
        "constraint": constraint,
        "effective_size": eff,
    }).rename_axis("family")
    df["efficiency"] = df["effective_size"] / df["degree"].replace(0, np.nan)
    df["ties_among_contacts"] = {v: nx.triangles(G, v) for v in G}
    df = df.join(attrs)
    return df.sort_values(["constraint", "degree"], ascending=[True, False],
                          na_position="last").reset_index()


# --------------------------------------------------------------------------
# Null distribution for the Medici node
# --------------------------------------------------------------------------
def medici_stats(G):
    non_isolated = [v for v in G if G.degree(v) > 0]
    return {
        "constraint": nx.constraint(G, nodes=[FOCAL])[FOCAL],
        "effective_size": nx.effective_size(G, nodes=[FOCAL])[FOCAL],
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
    rows = []
    for stat, (_, tail) in STATS.items():
        x, obs = null[stat].to_numpy(), observed[stat]
        if tail == "lower":
            k = int(np.sum(x <= obs + 1e-12))
        else:
            k = int(np.sum(x >= obs - 1e-12))
        rows.append({
            "statistic": stat, "subset": subset, "n_samples": len(x),
            "tail": tail, "observed": obs, "null_mean": x.mean(),
            "null_p5": np.percentile(x, 5), "null_p95": np.percentile(x, 95),
            "p_one_sided": (k + 1) / (len(x) + 1),
        })
    return rows


# --------------------------------------------------------------------------
# Figure (same layout as results/medici_null.png)
# --------------------------------------------------------------------------
def plot(observed, null, summary, path):
    fig, axes = plt.subplots(1, len(STATS), figsize=(9, 3.8), dpi=200)
    main = summary.set_index("statistic")
    for ax, (stat, (title, tail)) in zip(axes, STATS.items()):
        x, obs = null[stat].to_numpy(), observed[stat]
        values, counts = np.unique(np.round(x, 6), return_counts=True)
        if len(values) <= 40:                       # discrete: one bar per value
            step = np.min(np.diff(values)) if len(values) > 1 else 0.1
            ax.bar(values, counts, width=step * 0.8, color="#84b9f3")
        else:
            counts, _, _ = ax.hist(x, bins=40, color="#84b9f3",
                                   edgecolor="white", linewidth=0.6)
        pct_col, pct_lab = (("null_p5", "5th pct") if tail == "lower"
                            else ("null_p95", "95th pct"))
        pct = main.loc[stat, pct_col]
        ax.axvline(pct, color="#555555", linewidth=1, linestyle=(0, (3, 3)))
        ax.axvline(obs, color="#0e3d7e", linewidth=2)
        direction = "lower" if tail == "lower" else "higher"
        # Label on the side away from the observed value
        x_txt, ha = ((0.98, "right") if obs < np.median(x) else (0.02, "left"))
        ax.text(x_txt, 0.96,
                f"observed: {obs:.3f}\n"
                f"null mean {main.loc[stat, 'null_mean']:.3f}, "
                f"{pct_lab} {pct:.3f}\n"
                f"one-sided p = {main.loc[stat, 'p_one_sided']:.4f}\n"
                f"({direction} = more of a bridge)",
                transform=ax.transAxes, ha=ha, va="top", fontsize=8,
                color="#222222", zorder=5,
                bbox=dict(facecolor="white", edgecolor="none", pad=2))
        ax.set_title(title, fontsize=10, loc="left", color="#222222")
        ax.set_ylim(0, counts.max() * 1.45)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#999999")
        ax.tick_params(labelsize=8, colors="#444444")
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
        ax.set_axisbelow(True)
    axes[0].set_ylabel(f"Random networks (of {len(null):,})", fontsize=9,
                       color="#444444")
    fig.suptitle("Medici structural holes vs 10,000 random networks with the "
                 "same degree sequence", fontsize=11, x=0.01, ha="left",
                 color="#222222")
    fig.text(0.01, -0.03,
             "Solid line: observed value. Dashed line: null percentile on the "
             "'bridge' side. Same random networks as results/medici_null.png.",
             fontsize=7.5, color="#666666")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    G = load_marriage()

    table = burt_table(G)
    table.round(4).to_csv(RESULTS_DIR / "burt_marriage.csv", index=False)

    observed = medici_stats(G)
    null = pd.DataFrame(medici_stats(H) for H in degree_preserving_samples(G))
    check_same_networks(null)

    rows = summarise(observed, null, "all degree-preserving graphs")
    connected = null[null["connected"]]
    rows += summarise(observed, connected, "connected graphs only")
    summary = pd.DataFrame(rows)
    summary.round(4).to_csv(RESULTS_DIR / "medici_burt.csv", index=False)
    plot(observed, null, summary[summary["subset"].str.startswith("all")],
         RESULTS_DIR / "medici_burt.png")

    pd.set_option("display.width", 160)
    print("=== Burt measures, marriage network (sorted by constraint) ===")
    print(table.round(3).to_string(index=False))
    rank = table["constraint"].rank(method="min")[table["family"] == FOCAL].item()
    print(f"\n{FOCAL}: rank {int(rank)} of {table['constraint'].notna().sum()} "
          f"on constraint (1 = least constrained; Pucci undefined)")
    print(f"\n=== {FOCAL} vs degree-preserving null ===")
    print(summary.round(4).to_string(index=False))
    print(f"\n{N_SAMPLES:,} samples, seed {SEED} (same networks as step 4); "
          f"{len(connected):,} connected.")
    print(f"Files written to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
