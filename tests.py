"""
Step 3 - Permutation tests.

Reads data/ (attributes, edge lists) and results/centrality_marriage.csv
(written by centrality.py) and runs:

1. Node-level permutation tests of the Pearson correlation between
   marriage-network centrality (degree, betweenness, eigenvector) and
   (a) wealth, (b) priorates.
2. QAP test of the correlation between the marriage and the business
   adjacency matrices.

Results go to results/tests.csv; the null distribution for
betweenness vs wealth is plotted in results/perm_wealth.png.

Why permutation tests
---------------------
Classical tests (the t-test behind scipy's Pearson p-value on nodes,
Pearson on dyads) assume independent observations. Network data violate
this: a family's betweenness depends on everyone else's ties, and the dyads
sharing a family are not independent. Permutation tests make no such
assumption. They build the null distribution by shuffling the
labels while keeping the network structure (and hence all its
dependencies) intact. The classical p-values are kept in the output
(column p_classical_naive) for comparison only.

p-values are two-sided and computed as (k + 1) / (N + 1), where k is the
number of permuted statistics at least as extreme as the observed one in
absolute value and N the number of permutations (Phipson & Smyth 2010).
This counts the observed labelling as one possible permutation, so p is
never exactly 0; the smallest attainable value is 1 / 10001.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

N_PERM = 10_000
SEED = 20261209
MEASURES = ["degree", "betweenness", "eigenvector"]
FOCAL = "Medici"

# TODO(priorates): whether a 0 in `priorates` is a true zero or a missing
# value could NOT be verified from the sources available online: every
# distributed copy (ergm, networkdata, UCINET PADGW) codes these six
# families as 0 and none flags NA. Check the attribute table in Wasserman &
# Faust (1994, Appendix B) / Padgett & Ansell (1993). Until then the
# priorates tests are run under both codings:
#   "zero_as_real"    -> all 16 families, 0 = no seats held
#   "zero_as_missing" -> the six zeros set to NaN and dropped (n = 10)
# Once verified, report the matching coding as the main result.
PRIORATES_CODINGS = ("zero_as_real", "zero_as_missing")


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def load():
    attrs = pd.read_csv(DATA_DIR / "attributes.csv")
    cent = pd.read_csv(RESULTS_DIR / "centrality_marriage.csv")
    df = cent[["family"] + MEASURES].merge(attrs, on="family", validate="1:1")
    return df.sort_values("family").reset_index(drop=True)


def adjacency(relation, families):
    G = nx.Graph()
    G.add_nodes_from(families)                      # keep isolates
    edges = pd.read_csv(DATA_DIR / f"{relation}_edges.csv")
    G.add_edges_from(edges[["source", "target"]].itertuples(index=False, name=None))
    return nx.to_numpy_array(G, nodelist=families)


def priorates(df, coding):
    p = df["priorates"].astype(float)
    if coding == "zero_as_missing":
        p = p.replace(0, np.nan)
    return p


# --------------------------------------------------------------------------
# Tests
# --------------------------------------------------------------------------
def p_two_sided(null, observed):
    k = np.sum(np.abs(null) >= np.abs(observed) - 1e-12)
    return (k + 1) / (len(null) + 1)


def pearson_permutation(x, y):
    """Pearson's r with a node-level permutation test.

    Under H0 (the attribute is unrelated to network position) the
    attribute values are exchangeable across families, so the null is
    built by shuffling y across nodes while x, the centralities, which
    carry the network's dependence structure, stay fixed.
    Pearson uses the raw values, so a single extreme family (the Medici's
    betweenness, the Strozzi's wealth) can weigh heavily on r; the
    "excluding Medici" row shows how much.
    """
    mask = ~(np.isnan(x) | np.isnan(y))
    x, y = x[mask], y[mask]
    xc, yc = x - x.mean(), y - y.mean()             # mean is permutation-invariant
    denom = np.linalg.norm(xc) * np.linalg.norm(yc)

    observed = xc @ yc / denom
    rng = np.random.default_rng(SEED)               # same draws for each test
    perms = rng.permuted(np.tile(np.arange(len(y)), (N_PERM, 1)), axis=1)
    null = yc[perms] @ xc / denom
    return {
        "n": int(mask.sum()),
        "observed": observed,
        "p_perm": p_two_sided(null, observed),
        "p_classical_naive": stats.pearsonr(x, y).pvalue,
        "null": null,
    }


def qap(A, B):
    """QAP correlation between two adjacency matrices.

    The statistic is the Pearson correlation over the n(n-1)/2 dyads
    (for 0/1 ties this is the phi coefficient). The null is built by
    relabelling the nodes of B: rows and columns are permuted together,
    so B keeps exactly its structure (degrees, isolates, clustering) and
    only its alignment with A is randomised.
    """
    n = len(A)
    iu = np.triu_indices(n, k=1)
    observed = np.corrcoef(A[iu], B[iu])[0, 1]

    rng = np.random.default_rng(SEED)
    perms = rng.permuted(np.tile(np.arange(n), (N_PERM, 1)), axis=1)
    Bp = B[perms[:, :, None], perms[:, None, :]]    # (N_PERM, n, n)
    a = A[iu] - A[iu].mean()
    b = Bp[:, iu[0], iu[1]]
    b = b - b.mean(axis=1, keepdims=True)
    null = (b @ a) / (np.linalg.norm(a) * np.linalg.norm(b, axis=1))
    return {
        "n": len(a),
        "observed": observed,
        "p_perm": p_two_sided(null, observed),
        "p_classical_naive": stats.pearsonr(A[iu], B[iu]).pvalue,
        "null": null,
    }


# --------------------------------------------------------------------------
# Figure
# --------------------------------------------------------------------------
def plot_null(panels, path):
    """Histogram of the permutation null for rho(betweenness, wealth),
    with and without the Medici. Bars at least as extreme as the observed
    value (the ones counted in the p-value) are drawn darker."""
    fig, axes = plt.subplots(1, len(panels), figsize=(10, 4), dpi=200,
                             sharey=True)
    bins = np.linspace(-1, 1, 81)
    for ax, (title, res) in zip(axes, panels):
        obs, null = res["observed"], res["null"]
        is_extreme = np.abs(null) >= abs(obs) - 1e-12
        # Stack the two parts so a bin straddling |obs| is split exactly
        c_mid, edges = np.histogram(null[~is_extreme], bins=bins)
        c_ext, _ = np.histogram(null[is_extreme], bins=bins)
        centres, width = (edges[:-1] + edges[1:]) / 2, np.diff(edges) * 0.8
        ax.bar(centres, c_mid, width=width, color="#b6d5f8")
        ax.bar(centres, c_ext, width=width, bottom=c_mid, color="#1757ac")
        ax.axvline(obs, color="#222222", linewidth=1.5)
        ax.axvline(-obs, color="#222222", linewidth=1, linestyle=(0, (3, 3)))
        ax.text(0.02, 0.96,
                f"observed r = {obs:.2f} (solid line)\n"
                f"two-sided p = {res['p_perm']:.3f}",
                transform=ax.transAxes, ha="left", va="top", zorder=5,
                fontsize=8.5, color="#222222",
                bbox=dict(facecolor="white", edgecolor="none", pad=2))
        ax.set_title(f"{title} (n = {res['n']})", fontsize=10, loc="left",
                     color="#222222")
        ax.set_xlabel("Pearson r under random relabelling", fontsize=9,
                      color="#444444")
        ax.set_xlim(-1, 1)
        ax.set_ylim(0, (c_mid + c_ext).max() * 1.3)     # headroom for the label
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.spines["left"].set_color("#999999")
        ax.spines["bottom"].set_color("#999999")
        ax.tick_params(labelsize=8, colors="#444444")
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
        ax.set_axisbelow(True)
    axes[0].set_ylabel(f"Permutations (of {N_PERM:,})", fontsize=9,
                       color="#444444")
    fig.suptitle("Marriage betweenness vs wealth: permutation null distribution",
                 fontsize=11, x=0.01, ha="left", color="#222222")
    fig.text(0.01, -0.02,
             "Dark bars: permutations at least as extreme as observed "
             "(two-sided), i.e. what the p-value counts. Dashed line: −observed.",
             fontsize=7.5, color="#666666")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def row(test, x, y, subset, res, stat):
    return {"test": test, "x": x, "y": y, "subset": subset, "n": res["n"],
            "statistic": stat, "observed": res["observed"],
            "p_perm_two_sided": res["p_perm"],
            "p_classical_naive": res["p_classical_naive"],
            "n_perm": N_PERM, "seed": SEED}


def main():
    df = load()
    rows, figure_panels = [], []

    # 1-2. Pearson permutation tests, marriage centralities vs attributes
    targets = [("wealth", "all 16 families", df["wealth"].astype(float))]
    targets += [("priorates", f"priorates {c}", priorates(df, c))
                for c in PRIORATES_CODINGS]
    for attr, subset, y in targets:
        for m in MEASURES:
            res = pearson_permutation(df[m].to_numpy(float), y.to_numpy())
            rows.append(row("pearson_permutation", f"marriage {m}", attr,
                            subset, res, "pearson_r"))
            if m == "betweenness" and attr == "wealth":
                figure_panels.append(("All families", res))

    # Robustness: is the betweenness-wealth association driven by the Medici?
    no_medici = df[df["family"] != FOCAL]
    res = pearson_permutation(no_medici["betweenness"].to_numpy(float),
                               no_medici["wealth"].to_numpy(float))
    rows.append(row("pearson_permutation", "marriage betweenness", "wealth",
                    f"excluding {FOCAL}", res, "pearson_r"))
    figure_panels.append((f"Excluding {FOCAL}", res))

    # 3. QAP: marriage vs business adjacency
    families = sorted(df["family"])
    res = qap(adjacency("marriage", families), adjacency("business", families))
    rows.append(row("QAP", "marriage adjacency", "business adjacency",
                    "all 16 families", res, "pearson_r (phi)"))

    out = pd.DataFrame(rows)
    out.round(4).to_csv(RESULTS_DIR / "tests.csv", index=False)
    plot_null(figure_panels, RESULTS_DIR / "perm_wealth.png")

    pd.set_option("display.width", 160)
    print(out.drop(columns=["n_perm", "seed"]).round(4).to_string(index=False))
    print(f"\n{N_PERM:,} permutations, seed {SEED}. "
          f"Files written to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
