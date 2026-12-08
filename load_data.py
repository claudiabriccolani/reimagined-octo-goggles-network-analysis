"""
Load Padgett's Florentine families data (marriage and business networks),
attach node attributes (wealth, priorates), export to data/ and print a
descriptive summary of both networks.

Source
------
Padgett, J. F. & Ansell, C. K. (1993). Robust action and the rise of the
Medici, 1400-1434. American Journal of Sociology, 98(6), 1259-1319.
Data as distributed in Wasserman & Faust (1994) and in the R package `ergm`
(objects `flomarriage` and `flobusiness`), against which the values below were
checked.

Attributes
----------
wealth    : net wealth in 1427, in thousands of lira (Catasto tax survey).
priorates : number of seats on the Signoria (city council), 1282-1344.
"""

from pathlib import Path

import networkx as nx
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data"

# --------------------------------------------------------------------------
# 1. Raw data
# --------------------------------------------------------------------------
# Node attributes: family -> (wealth, priorates)
ATTRIBUTES = {
    "Acciaiuoli":   (10, 53),
    "Albizzi":      (36, 65),
    "Barbadori":    (55, 0),
    "Bischeri":     (44, 12),
    "Castellani":   (20, 22),
    "Ginori":       (32, 0),
    "Guadagni":     (8, 21),
    "Lamberteschi": (42, 0),
    "Medici":       (103, 53),
    "Pazzi":        (48, 0),
    "Peruzzi":      (49, 42),
    "Pucci":        (3, 0),
    "Ridolfi":      (27, 38),
    "Salviati":     (10, 35),
    "Strozzi":      (146, 74),
    "Tornabuoni":   (48, 0),
}

# Undirected marriage ties (20)
MARRIAGE_EDGES = [
    ("Acciaiuoli", "Medici"), ("Albizzi", "Ginori"), ("Albizzi", "Guadagni"),
    ("Albizzi", "Medici"), ("Barbadori", "Castellani"), ("Barbadori", "Medici"),
    ("Bischeri", "Guadagni"), ("Bischeri", "Peruzzi"), ("Bischeri", "Strozzi"),
    ("Castellani", "Peruzzi"), ("Castellani", "Strozzi"),
    ("Guadagni", "Lamberteschi"), ("Guadagni", "Tornabuoni"),
    ("Medici", "Ridolfi"), ("Medici", "Salviati"), ("Medici", "Tornabuoni"),
    ("Pazzi", "Salviati"), ("Peruzzi", "Strozzi"), ("Ridolfi", "Strozzi"),
    ("Ridolfi", "Tornabuoni"),
]

# Undirected business ties: loans, credits, joint partnerships (15)
BUSINESS_EDGES = [
    ("Barbadori", "Castellani"), ("Barbadori", "Ginori"),
    ("Barbadori", "Medici"), ("Barbadori", "Peruzzi"),
    ("Bischeri", "Guadagni"), ("Bischeri", "Lamberteschi"),
    ("Bischeri", "Peruzzi"), ("Castellani", "Lamberteschi"),
    ("Castellani", "Peruzzi"), ("Ginori", "Medici"),
    ("Guadagni", "Lamberteschi"), ("Lamberteschi", "Peruzzi"),
    ("Medici", "Pazzi"), ("Medici", "Salviati"), ("Medici", "Tornabuoni"),
]


# --------------------------------------------------------------------------
# 2. Build graphs
# --------------------------------------------------------------------------
def build_graph(edges, name):
    """Undirected simple graph on ALL 16 families, with attributes.

    Nodes are added from the attribute table *before* the edges, so that
    families with no tie in this relation (isolates) are kept. Building the
    graph from the edge list alone would silently drop them and change
    n, density and every normalised centrality score.
    """
    G = nx.Graph(name=name)
    for family, (wealth, priorates) in ATTRIBUTES.items():
        G.add_node(family, wealth=wealth, priorates=priorates)
    G.add_edges_from(edges)
    return G


def check_against_networkx(G_marriage):
    """Cross-check the marriage ties with the copy shipped in networkx.

    networkx's version omits Pucci (the only isolate), so only the edge sets
    are compared.
    """
    ref = nx.florentine_families_graph()
    ours = {frozenset(e) for e in G_marriage.edges()}
    theirs = {frozenset(e) for e in ref.edges()}
    assert ours == theirs, f"Marriage edges differ from networkx: {ours ^ theirs}"


# --------------------------------------------------------------------------
# 3. Export
# --------------------------------------------------------------------------
def export(graphs):
    DATA_DIR.mkdir(exist_ok=True)

    # Node attributes: one table shared by both relations
    attrs = (
        pd.DataFrame.from_dict(ATTRIBUTES, orient="index",
                               columns=["wealth", "priorates"])
        .rename_axis("family").reset_index()
    )
    attrs.to_csv(DATA_DIR / "attributes.csv", index=False)

    for key, G in graphs.items():
        # Edge list (one row per undirected tie, endpoints sorted)
        edges = pd.DataFrame(sorted(tuple(sorted(e)) for e in G.edges()),
                             columns=["source", "target"])
        edges.to_csv(DATA_DIR / f"{key}_edges.csv", index=False)

        # GEXF keeps nodes, isolates and attributes in one file for Gephi
        nx.write_gexf(G, DATA_DIR / f"{key}.gexf")

    # Multiplex graph for Gephi: both relations, edge attribute "relation"
    M = nx.MultiGraph(name="Florentine families (marriage + business)")
    M.add_nodes_from(graphs["marriage"].nodes(data=True))
    for key, G in graphs.items():
        M.add_edges_from(G.edges(), relation=key)
    nx.write_gexf(M, DATA_DIR / "multiplex.gexf")


# --------------------------------------------------------------------------
# 4. Summary
# --------------------------------------------------------------------------
def summarise(G):
    n, m = G.number_of_nodes(), G.number_of_edges()
    components = sorted(nx.connected_components(G), key=len, reverse=True)
    isolates = sorted(nx.isolates(G))
    giant = G.subgraph(components[0])

    print(f"\n=== {G.graph['name']} ===")
    print(f"Nodes:                {n}")
    print(f"Edges:                {m}")
    print(f"Density:              {nx.density(G):.3f}   (= {m} / {n * (n - 1) // 2} possible ties)")
    print(f"Connected components: {len(components)}   sizes = {[len(c) for c in components]}")
    print(f"Isolates:             {len(isolates)}   {isolates}")
    print(f"Largest component:    {giant.number_of_nodes()} nodes, "
          f"{giant.number_of_edges()} edges, density {nx.density(giant):.3f}")
    print(f"Mean degree:          {2 * m / n:.2f}")

    return {
        "network": G.graph["name"], "nodes": n, "edges": m,
        "density": round(nx.density(G), 4),
        "components": len(components), "isolates": len(isolates),
        "largest_component_nodes": giant.number_of_nodes(),
        "largest_component_density": round(nx.density(giant), 4),
        "mean_degree": round(2 * m / n, 3),
    }


def main():
    graphs = {
        "marriage": build_graph(MARRIAGE_EDGES, "Marriage network"),
        "business": build_graph(BUSINESS_EDGES, "Business network"),
    }
    check_against_networkx(graphs["marriage"])
    export(graphs)

    rows = [summarise(G) for G in graphs.values()]

    # Overlap between the two relations (multiplexity)
    mar = {frozenset(e) for e in graphs["marriage"].edges()}
    bus = {frozenset(e) for e in graphs["business"].edges()}
    both = sorted(tuple(sorted(e)) for e in mar & bus)
    print(f"\nTies present in both networks: {len(both)}   {both}")

    pd.DataFrame(rows).to_csv(DATA_DIR / "summary.csv", index=False)
    print(f"\nFiles written to {DATA_DIR}")


if __name__ == "__main__":
    main()
