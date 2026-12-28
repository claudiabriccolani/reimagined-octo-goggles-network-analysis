# The Medici as brokers in Florentine marriage networks

Individual Network Analysis project (University of Bologna).

**Research question:** can the rise of the Medici be explained by their
position as a *bridge* in the network of marriages among Florentine elite
families?

The data are Padgett's marriage and business networks among 16 Florentine
families (c. 1430), with family wealth (1427) and number of priorates
(1282–1344) (Padgett & Ansell 1993, *American Journal of Sociology* 98(6);
Breiger & Pattison subset). The project:

- compares the centrality of the Medici with that of the other families;
- tests whether centrality is associated with wealth and priorates
  (node-level permutation tests);
- tests whether marriage and business ties overlap (QAP);
- tests whether the Medici's betweenness and local clustering differ from
  10,000 random networks with the same degree sequence.

## Setup

Requires Python 3 (developed with 3.14) on Windows:

```
py -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

## Running the analysis

Run the scripts in this order. Each one reads the outputs of the previous
ones.

| # | Script | What it does | Writes to |
|---|---|---|---|
| 1 | `load_data.py` | Builds both networks (16 families, isolates included) and exports them | `data/` |
| 2 | `centrality.py` | Degree, betweenness, closeness and eigenvector centrality; Freeman centralisation | `results/` |
| 3 | `tests.py` | Pearson permutation tests (centrality vs wealth and priorates); QAP marriage vs business | `results/` |
| 4 | `medici_test.py` | Medici betweenness vs degree-preserving random networks | `results/` |
| 5 | `clustering_test.py` | Medici local clustering vs the same random networks | `results/` |

Example: `.venv\Scripts\python load_data.py`

Every random step uses a fixed seed, so all results are exactly
reproducible. Steps 4 and 5 take about 20 seconds each.

## Tables and figures in the report

| Report | File | Produced by |
|---|---|---|
| Figure 1 | `results/marriage_betweeness_gephi.png` | Gephi, from `data/marriage.gexf` (node size = betweenness) |
| Table 1 | `data/summary.csv` | `load_data.py` |
| Table 2 | `results/centrality_marriage.csv` | `centrality.py` |
| Table 3 | `results/tests.csv` | `tests.py` |
| Table 4 | `results/medici_null.csv` | `medici_test.py` |
| Table 5 | `results/medici_clustering.csv` | `clustering_test.py` |
| Figure 2 | `results/perm_wealth.png` | `tests.py` |
| Figure 3 | `results/medici_null.png` | `medici_test.py` |

## Additional outputs

Files produced by the scripts but not used in the report:

| File | Produced by | Content |
|---|---|---|
| `results/marriage_betweenness.png` | `centrality.py` | Marriage network drawn in Python, node size = betweenness, colour = wealth |
| `results/medici_clustering.png` | `clustering_test.py` | Null distribution of the Medici's local clustering, with the observed value |
| `results/centrality_business.csv` | `centrality.py` | Centrality scores of all families in the business network |
| `results/freeman_centralization_marriage.csv` | `centrality.py` | Freeman degree and betweenness centralisation of the marriage network |

## Note on the priorates data

In every available copy of the data, six families have 0 priorates. We
could not verify whether these are true zeros or missing values, so the
priorates tests are run both ways: `zero_as_real` with all 16 families, and
`zero_as_missing` with the zeros excluded (n = 10).
