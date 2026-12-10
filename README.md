# StellarGraph

A Python and Streamlit application for **stellar classification using graph theory**, built as a
Discrete Mathematics project. Stars become the vertices of a weighted, undirected similarity graph, and
a star's type is predicted by a weighted vote of its graph neighbours.

## Quick start (Windows PowerShell)

```powershell
cd C:\Users\shali\StellarGraph
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m streamlit run app.py
```

Streamlit prints a local URL (normally http://localhost:8501). Open it in a browser.

Run the tests:

```powershell
.venv\Scripts\python -m pytest -q
```

Tested with Python 3.13, pandas 3.1, NumPy 2.5, Streamlit 1.68, Plotly 7.2 and NetworkX 3.7.

## Dataset

The app uses the Kaggle **Star Type Classification** CSV, stored as `Stars.csv` in the project root.
The loader looks for, in order:

1. the path in the `STELLARGRAPH_DATA` environment variable, if set;
2. `Stars.csv` in the project root;
3. `data/stars.csv`.

If none exists, the app shows an error and stops. It never generates substitute data.

The columns below were read from the file itself (240 rows, no missing values, no duplicate rows):

| Column | Type | Meaning (from the dataset description) | Range in this file |
|---|---|---|---|
| `Temperature` | int | Surface temperature, K | 1,939 to 40,000 |
| `L` | float | Luminosity, L/L☉ | 0.00008 to 849,420 |
| `R` | float | Radius, R/R☉ | 0.0084 to 1,948.5 |
| `A_M` | float | Absolute magnitude | −11.92 to 20.06 |
| `Color` | text | Colour label | 17 raw spellings |
| `Spectral_Class` | text | O, B, A, F, G, K, M | M 111, B 46, O 40, A 19, F 17, K 6, G 1 |
| `Type` | int | Reference star type | 0 to 5, 40 stars each |

Type codes: 0 Brown Dwarf, 1 Red Dwarf, 2 White Dwarf, 3 Main Sequence, 4 Supergiant, 5 Hypergiant.

**Assumptions**

- The file has **no star names or catalogue identifiers**. Each record gets a stable ID, `STAR-000` to
  `STAR-239`, from its row position (STAR-000 is the first data row). The app does not invent real names.
- `Color` has inconsistent spelling (for example `Blue-white`, `Blue White`, `Blue white`). Raw values
  are kept. A separate `Color_Normalized` column merges case, hyphen and spacing variants for filtering.
- Rows with missing or non-positive Temperature, L or R would be dropped on load. There are none in the
  current file.

## Features

| Page | What it does |
|---|---|
| **Overview** | Validation results, column table, numeric ranges, type and spectral-class distributions, colour labels, data preview |
| **H–R Diagram** | Interactive Plotly Hertzsprung–Russell diagram: reversed temperature axis, log luminosity (chosen automatically because L spans ~10 orders of magnitude), colour by type or spectral class, hover details, filters, marker size by radius. Click a star to select it; its graph neighbours are ringed |
| **Relationship Network** | The similarity graph drawn with a force-directed or H–R layout, with vertex and edge counts, density, components, isolated vertices, mean degree, the selected star's degree, weighted degree and neighbours, a degree histogram (with a handshake-lemma check), a component breakdown and the weighted adjacency matrix |
| **Star Explorer** | Search by ID (`STAR-042` or `42`), filter by type, spectral class and colour, a property panel, the H–R diagram with the star highlighted, and the star's graph neighbours |
| **Classifier** | Weighted-neighbour prediction for the selected star with class scores and contributing neighbours, plus stratified hold-out evaluation (accuracy, macro-F1, coverage, majority baseline, confusion matrix, per-class precision, recall and F1, and spread over repeated splits) and a leave-one-out check |
| **Graph Theory** | The DMS concepts below, filled in with live numbers from the current graph |

The sidebar controls graph construction for every page: the similarity features, the edge rule
(k nearest neighbours or a similarity threshold τ), k and τ. The selected star is shared across pages.

## How the graph is built

1. **Features.** By default: Temperature, L and R. Absolute magnitude is optional and off by default,
   because it is a rescaled log-luminosity and would count luminosity twice. `Type`, `Spectral_Class` and
   `Color` are rejected as features in code, so labels cannot leak into similarity.
2. **Scaling.** log₁₀ of Temperature, L and R (they span many orders of magnitude), then z-scores.
3. **Distance.** Euclidean distance *d(u, v)* between standardised feature vectors.
4. **Weight.** *w(u, v) = exp(−d² / 2σ²)*, which lies in (0, 1]. σ is the median distance from a star to
   its 5th nearest star, a local scale that spreads weights across the range.
5. **Edges.** *Threshold:* all pairs with *w ≥ τ*. *kNN:* each star links to its k most similar stars,
   and the union is taken so the graph stays undirected. There are no self-loops.

## Classification and leakage prevention

score(c) = Σ w(t, u) over neighbours u of target t with type(u) = c, and the prediction is the class with
the highest score.

- The target's own label is never read.
- **Ties** are broken by the strongest single edge among the tied classes, then by the smallest class code.
  Ties are always reported.
- A star with **no neighbours** is reported as *Unclassified*, not guessed.
- **Hold-out evaluation:** a stratified split. The scaler and σ are fitted on training stars only, and test
  stars may connect only to training stars. Tests check that scrambling the test labels changes no
  prediction and that shuffling labels changes no edge.

Results on this dataset with the defaults (kNN, k = 5, features T, L and R, 25% test split): accuracy
96.3% ± 1.6% over 10 stratified splits (seeds 42 to 51), against a 16.7% majority baseline. Leave-one-out
accuracy on the full graph is 96.2%.

## Graph-theory concepts

- **Vertices (V):** the 240 stars.
- **Edges (E):** unordered pairs {u, v} of physically similar stars. The graph is simple and undirected.
- **Weighted graph:** each edge carries a similarity *w(u, v) ∈ (0, 1]*; higher means more alike.
- **Neighbourhood:** N(v) = { u : {u, v} ∈ E }, the stars directly linked to v.
- **Degree:** deg(v) = |N(v)|. **Weighted degree** (strength) s(v) = Σ w(v, u) over u ∈ N(v).
  Handshake lemma: Σ deg(v) = 2|E|.
- **Adjacency matrix:** the |V|×|V| matrix A with A[i][j] = w(i, j) if {i, j} ∈ E, else 0. It is symmetric
  because the graph is undirected, has a zero diagonal because there are no self-loops, and row i sums to s(i).
- **Connected components:** maximal sets of vertices joined by paths. An **isolated vertex** has degree 0.
- **Graph density:** D = 2|E| / (|V|(|V|−1)), the fraction of possible edges that are present.
- **Weighted-neighbour classification:** predict argmax₍c₎ Σ w(t, u) over u ∈ N(t) with label c.

## Project layout

```
app.py                 Streamlit application (all pages)
stellar/data.py        dataset location, loading, validation, summaries
stellar/hr.py          H–R diagram and filters
stellar/graph.py       feature scaling, similarity weights, graph construction, graph statistics
stellar/classify.py    weighted-neighbour voting, stratified split, hold-out evaluation, metrics
stellar/network_plot.py network drawing and adjacency heatmap
stellar/theme.py       colours and Plotly dark styling
.streamlit/config.toml dark theme
tests/                 pytest suite (80 tests)
Stars.csv              dataset (unchanged)
```

Tests run against the real `Stars.csv`. A six-row hand-written table in `tests/conftest.py` is used only
to test validation and graph edge cases; the app never uses it.

## Limitations

- 240 stars is a small sample. Accuracy moves by a few points between splits.
- The dataset's types are largely defined by the same temperature, luminosity and radius ranges used as
  features, so this task is easier than classifying real survey data. Most errors are between brown and
  red dwarfs, which overlap.
- With the threshold rule, some stars have no neighbours and stay unclassified, which lowers coverage.
- The leave-one-out figure fits the scaler and σ on all stars' features (no labels), so it is slightly
  optimistic; the hold-out figure is the stricter estimate.
- Unit meanings come from the Kaggle dataset description and were not independently verified.
- This is a teaching tool for graph theory, not a validated astrophysical classifier.
- Click-to-select on charts was checked by hand in a browser. Automated UI tests cover page rendering,
  search and the isolated-star state, but not chart clicks.
