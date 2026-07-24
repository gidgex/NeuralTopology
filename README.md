# Neural Connectome Topology Analyzer

Computational tools for extracting topological biomarkers from neural connectome data using algebraic topology and causal inference.

## Overview

This project provides a pipeline for analyzing the topology of neural circuits at multiple scales.  Given a neural connectivity graph (from structural imaging or functional spike-timing data), the tools construct simplicial complexes, compute Betti numbers across weight-threshold filtrations, identify causal motifs with non-trivial homology, and detect topological state transitions in temporal neural recordings.

The associated paper develops the theoretical framework and demonstrates the approach on synthetic data, with discussion of clinical applications (Alzheimer's biomarkers, epilepsy prediction).

## Project Structure

```
NeuralTopology/
├── README.md
├── code/
│   ├── connectome_analyzer.py    # Core connectome topology analysis
│   └── spike_train_topology.py   # Spike train temporal topology
└── paper/
    └── neural_topology_paper.tex # Research paper (LaTeX)
```

## Code

### connectome_analyzer.py

Full-featured connectome analysis toolkit providing:

- **Data I/O**: Load adjacency matrices from CSV or NPZ files with optional metadata (region assignments, spatial coordinates, node labels).
- **Causal DAG construction**: Build directed acyclic graphs from spike timing data using time-delayed co-occurrence counts.
- **Order complex computation**: Enumerate cliques and construct the simplicial complex of a directed graph.
- **Betti number computation**: Compute beta_0 (components), beta_1 (cycles), beta_2 (cavities) over Z/2Z via boundary matrix rank.
- **Betti profile filtration**: Sweep a weight threshold and record Betti numbers at each level, producing a topological fingerprint for each brain region.
- **Neural motif identification**: Scan ego-graph neighborhoods to find subgraphs with non-trivial topology (cycle motifs, cavity motifs, complex motifs).
- **Compression spectrum**: Compute the multiscale effective-rank compression curve, characterizing hierarchical organization.
- **Region classification**: Rank brain regions by topological complexity using integrated Betti profile scores.
- **Visualization**: Betti profile heatmaps, compression spectra, and motif distribution plots.
- **Synthetic data generation**: Modular connectomes and Poisson spike trains for testing.

### spike_train_topology.py

Temporal topology analysis of spike train recordings:

- **Spike data loading**: Read spike times from CSV files.
- **Sliding-window causal graphs**: Construct causal directed graphs within each time window.
- **Time-varying Betti numbers**: Track beta_0, beta_1, beta_2 over time as the causal graph evolves.
- **Transition detection**: Identify moments of sudden topological change (z-score based) that may correspond to neural state switches (sleep/wake, task transitions, seizure onset).
- **Synthetic state-switching data**: Generate spike trains with alternating firing rate and correlation regimes.
- **Visualization**: Multi-panel time series plots with transition markers.

## Dependencies

- Python 3.9+
- NumPy
- SciPy
- NetworkX
- Matplotlib

Install with:

```bash
pip install numpy scipy networkx matplotlib
```

## Quick Start

### Connectome Analysis

```python
from connectome_analyzer import (
    generate_synthetic_connectome,
    classify_regions,
    compute_compression_spectrum,
    identify_neural_motifs,
    construct_causal_dag,
    generate_synthetic_spike_times,
    plot_betti_profile_heatmap,
)

# Generate and analyze a synthetic connectome
connectome = generate_synthetic_connectome(n_neurons=80, n_regions=4)
profiles = classify_regions(connectome, n_thresholds=15)
spectrum = compute_compression_spectrum(connectome.adjacency)

# Identify motifs from spike-derived causal graph
spikes = generate_synthetic_spike_times(n_neurons=50)
dag = construct_causal_dag(spikes, delta_t=0.005)
motifs = identify_neural_motifs(dag)

# Visualize
fig = plot_betti_profile_heatmap(profiles, betti_dim=1)
fig.savefig("betti_heatmap.png")
```

### Spike Train Topology

```python
from spike_train_topology import (
    generate_state_switching_spikes,
    compute_time_varying_betti,
    plot_topological_time_series,
)

# Generate synthetic data with state transitions
spike_data = generate_state_switching_spikes(n_neurons=30, duration=2.0)

# Compute time-varying topology
tts = compute_time_varying_betti(spike_data, window_size=0.1, step_size=0.05)

# Report transitions
for tr in tts.transitions:
    print(f"t={tr['time']:.3f}s: beta_{tr['betti_dim']} {tr['direction']}")

# Visualize
fig = plot_topological_time_series(tts, save_path="topology_timeseries.png")
```

### Run Demonstrations

```bash
cd code
python connectome_analyzer.py
python spike_train_topology.py
```

## Paper

The LaTeX paper in `paper/neural_topology_paper.tex` presents:

1. Mathematical framework (order complexes, Betti numbers, filtrations, compression spectra)
2. Computational methods (causal DAG construction, motif identification, time-varying topology)
3. Synthetic validation experiments
4. Clinical application hypotheses (Alzheimer's topological degradation index, epilepsy prediction via pre-ictal topological signatures, BCI feature extraction)

Compile with:

```bash
cd paper
pdflatex neural_topology_paper.tex
bibtex neural_topology_paper
pdflatex neural_topology_paper.tex
pdflatex neural_topology_paper.tex
```

## Key Concepts

- **Order complex**: The simplicial complex of totally-ordered cliques in a DAG; captures higher-order connectivity beyond pairwise edges.
- **Betti profile**: The vector of Betti numbers computed across a weight-threshold filtration; a topological fingerprint for a brain region.
- **Causal motif**: A local subgraph neighborhood with non-trivial homology (cycles or cavities), indicating structured recurrent connectivity.
- **Compression spectrum**: The effective-rank curve across coarse-graining scales; reveals hierarchical modular organization.
- **Topological transition**: A sudden change in Betti numbers of the time-varying causal graph, hypothesized to correspond to neural state changes.

## License

Research code provided for academic use.

## Citation

If you use this code, please cite:

```bibtex
@article{greer2026causal,
  title={Causal Motifs in Neural Circuits: Topological Biomarkers
         from Connectome Homology},
  author={Greer, Daniel R.},
  year={2026}
}
```
