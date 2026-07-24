#!/usr/bin/env python3
"""
connectome_analyzer.py
======================

A comprehensive tool for analyzing the topology of neural connectomes using
persistent homology, order complexes, and compression-based complexity measures.

This module provides functionality to:
  - Load connectome data from adjacency matrices (CSV or NPZ format)
  - Construct causal directed acyclic graphs (DAGs) from spike timing data
  - Compute the order complex and Betti numbers for local neighborhoods
  - Identify neural motifs with non-trivial topological signatures
  - Compute multiscale compression spectra of connectome subgraphs
  - Classify brain regions by topological complexity using Betti profiles
  - Generate publication-quality visualizations

Dependencies:
    numpy, scipy, networkx, matplotlib

Author: Daniel R. Greer
Date: March 2026
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import networkx as nx
from scipy import sparse
from scipy.spatial.distance import pdist, squareform
from scipy.linalg import svdvals


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class BettiProfile:
    """Container for Betti number profiles across filtration thresholds."""

    thresholds: np.ndarray
    betti_0: np.ndarray
    betti_1: np.ndarray
    betti_2: np.ndarray
    region_label: str = ""

    @property
    def complexity_score(self) -> float:
        """Scalar complexity = integral of beta_1 + 2*beta_2 over thresholds."""
        dt = np.diff(self.thresholds, prepend=self.thresholds[0])
        return float(np.sum((self.betti_1 + 2.0 * self.betti_2) * dt))


@dataclass
class NeuralMotif:
    """A subgraph identified as having non-trivial topological structure."""

    nodes: List[int]
    edges: List[Tuple[int, int]]
    betti_1: int
    betti_2: int
    motif_type: str  # e.g., "cycle", "cavity", "complex"
    region: str = ""


@dataclass
class CompressionSpectrum:
    """Multiscale compression ratios for a connectome or subgraph."""

    scales: np.ndarray
    compression_ratios: np.ndarray
    singular_values: np.ndarray
    effective_rank: float = 0.0


@dataclass
class ConnectomeData:
    """Full connectome dataset with optional metadata."""

    adjacency: np.ndarray  # (N, N) weighted adjacency matrix
    node_labels: List[str] = field(default_factory=list)
    region_assignments: Optional[np.ndarray] = None  # (N,) int region IDs
    region_names: Optional[List[str]] = None
    coordinates: Optional[np.ndarray] = None  # (N, 3) spatial positions


# ---------------------------------------------------------------------------
# I/O functions
# ---------------------------------------------------------------------------

def load_connectome(filepath: Union[str, Path]) -> ConnectomeData:
    """
    Load a connectome adjacency matrix from a CSV or NPZ file.

    Parameters
    ----------
    filepath : str or Path
        Path to the data file.  Supported formats:
        - CSV: plain adjacency matrix (N x N), comma-separated.
        - NPZ: must contain key ``adjacency``; may optionally contain
          ``node_labels``, ``region_assignments``, ``region_names``,
          and ``coordinates``.

    Returns
    -------
    ConnectomeData
        Loaded connectome with adjacency matrix and available metadata.

    Raises
    ------
    ValueError
        If the file format is unsupported or the adjacency matrix is not square.
    """
    filepath = Path(filepath)
    if filepath.suffix == ".csv":
        adj = np.loadtxt(filepath, delimiter=",")
        if adj.ndim != 2 or adj.shape[0] != adj.shape[1]:
            raise ValueError(f"Adjacency matrix must be square, got shape {adj.shape}")
        return ConnectomeData(adjacency=adj)

    elif filepath.suffix == ".npz":
        data = np.load(filepath, allow_pickle=True)
        adj = data["adjacency"]
        labels = list(data["node_labels"]) if "node_labels" in data else []
        regions = data.get("region_assignments", None)
        rnames = list(data["region_names"]) if "region_names" in data else None
        coords = data.get("coordinates", None)
        return ConnectomeData(
            adjacency=adj,
            node_labels=labels,
            region_assignments=regions,
            region_names=rnames,
            coordinates=coords,
        )
    else:
        raise ValueError(f"Unsupported file format: {filepath.suffix}")


# ---------------------------------------------------------------------------
# Causal DAG construction from spike timing
# ---------------------------------------------------------------------------

def construct_causal_dag(
    spike_times: Dict[int, np.ndarray],
    delta_t: float = 0.005,
    weight_decay: float = 1.0,
) -> nx.DiGraph:
    """
    Build a causal directed acyclic graph from neural spike timing data.

    An edge (i -> j) is created when neuron i fires within a window [0, delta_t]
    before neuron j fires.  Edge weight decays exponentially with time difference.

    Parameters
    ----------
    spike_times : dict[int, ndarray]
        Mapping from neuron ID to sorted array of spike times (seconds).
    delta_t : float
        Maximum causal time window in seconds (default 5 ms).
    weight_decay : float
        Exponential decay constant for edge weights.  weight = exp(-decay * dt).

    Returns
    -------
    nx.DiGraph
        Causal DAG with edge attribute ``weight``.
    """
    G = nx.DiGraph()
    neuron_ids = sorted(spike_times.keys())
    G.add_nodes_from(neuron_ids)

    # Build flat event list sorted by time
    events: List[Tuple[float, int]] = []
    for nid, times in spike_times.items():
        for t in times:
            events.append((t, nid))
    events.sort(key=lambda x: x[0])

    n_events = len(events)
    edge_weights: Dict[Tuple[int, int], float] = {}

    for i in range(n_events):
        t_i, n_i = events[i]
        # Look forward for causal targets
        for j in range(i + 1, n_events):
            t_j, n_j = events[j]
            dt = t_j - t_i
            if dt > delta_t:
                break
            if n_i == n_j:
                continue
            w = np.exp(-weight_decay * dt)
            key = (n_i, n_j)
            edge_weights[key] = edge_weights.get(key, 0.0) + w

    for (u, v), w in edge_weights.items():
        G.add_edge(u, v, weight=w)

    # Remove cycles to enforce DAG structure (break weakest back-edges)
    while not nx.is_directed_acyclic_graph(G):
        try:
            cycle = nx.find_cycle(G)
            # Remove the weakest edge in the cycle
            min_edge = min(cycle, key=lambda e: G[e[0]][e[1]].get("weight", 1.0))
            G.remove_edge(min_edge[0], min_edge[1])
        except nx.NetworkXNoCycle:
            break

    return G


# ---------------------------------------------------------------------------
# Simplicial complex and Betti number computation
# ---------------------------------------------------------------------------

def _boundary_matrix(simplices_k: List[Tuple[int, ...]], simplices_km1: List[Tuple[int, ...]]) -> np.ndarray:
    """
    Compute the k-th boundary matrix over Z/2Z.

    Parameters
    ----------
    simplices_k : list of tuples
        List of k-simplices (each a sorted tuple of vertex indices).
    simplices_km1 : list of tuples
        List of (k-1)-simplices.

    Returns
    -------
    ndarray
        Binary boundary matrix of shape (len(simplices_km1), len(simplices_k)).
    """
    idx_map = {s: i for i, s in enumerate(simplices_km1)}
    B = np.zeros((len(simplices_km1), len(simplices_k)), dtype=np.int32)
    for j, sigma in enumerate(simplices_k):
        for face_idx in range(len(sigma)):
            face = sigma[:face_idx] + sigma[face_idx + 1:]
            if face in idx_map:
                B[idx_map[face], j] = 1
    return B % 2  # Z/2Z coefficients


def _rank_mod2(matrix: np.ndarray) -> int:
    """Compute the rank of a binary matrix over GF(2) via Gaussian elimination."""
    M = matrix.copy() % 2
    rows, cols = M.shape
    rank = 0
    for c in range(cols):
        # Find pivot
        pivot = None
        for r in range(rank, rows):
            if M[r, c] == 1:
                pivot = r
                break
        if pivot is None:
            continue
        # Swap rows
        M[[rank, pivot]] = M[[pivot, rank]]
        # Eliminate
        for r in range(rows):
            if r != rank and M[r, c] == 1:
                M[r] = (M[r] + M[rank]) % 2
        rank += 1
    return rank


def compute_order_complex(G: nx.DiGraph, max_dim: int = 3) -> Dict[int, List[Tuple[int, ...]]]:
    """
    Compute the order complex (flag / clique complex) of a directed graph.

    The order complex consists of all totally ordered cliques in the DAG:
    chains v_0 -> v_1 -> ... -> v_k form a k-simplex.

    Parameters
    ----------
    G : nx.DiGraph
        Directed acyclic graph.
    max_dim : int
        Maximum simplex dimension to compute (default 3).

    Returns
    -------
    dict[int, list[tuple]]
        Mapping from dimension k to list of k-simplices (as sorted tuples).
    """
    simplices: Dict[int, List[Tuple[int, ...]]] = {}

    # 0-simplices (vertices)
    simplices[0] = [(v,) for v in sorted(G.nodes())]

    # 1-simplices (directed edges)
    simplices[1] = [tuple(sorted(e)) for e in G.edges()]
    # Remove duplicate undirected edges
    simplices[1] = sorted(set(simplices[1]))

    # Higher simplices by clique enumeration on the underlying undirected graph
    G_und = G.to_undirected()
    for dim in range(2, max_dim + 1):
        higher = []
        for clique in nx.enumerate_all_cliques(G_und):
            if len(clique) == dim + 1:
                higher.append(tuple(sorted(clique)))
            elif len(clique) > dim + 1:
                break
        simplices[dim] = sorted(set(higher))
        if not simplices[dim]:
            break

    return simplices


def compute_betti_numbers(
    simplices: Dict[int, List[Tuple[int, ...]]],
    max_dim: int = 2,
) -> Dict[int, int]:
    """
    Compute Betti numbers beta_0, beta_1, ..., beta_{max_dim} from a
    simplicial complex using the rank-nullity theorem over Z/2Z.

    Parameters
    ----------
    simplices : dict[int, list[tuple]]
        Simplicial complex as returned by ``compute_order_complex``.
    max_dim : int
        Maximum Betti number dimension to compute.

    Returns
    -------
    dict[int, int]
        Mapping from dimension k to Betti number beta_k.
    """
    betti: Dict[int, int] = {}
    boundaries: Dict[int, np.ndarray] = {}

    for k in range(1, max_dim + 2):
        if k in simplices and (k - 1) in simplices and simplices[k]:
            boundaries[k] = _boundary_matrix(simplices[k], simplices[k - 1])
        else:
            if k in simplices and simplices[k]:
                boundaries[k] = np.zeros((0, len(simplices[k])), dtype=np.int32)
            else:
                boundaries[k] = np.zeros((0, 0), dtype=np.int32)

    for k in range(0, max_dim + 1):
        n_k = len(simplices.get(k, []))
        if n_k == 0:
            betti[k] = 0
            continue

        # rank of boundary_k (maps k-simplices to (k-1)-simplices)
        if k in boundaries and boundaries[k].size > 0:
            rank_bk = _rank_mod2(boundaries[k])
        else:
            rank_bk = 0

        # rank of boundary_{k+1}
        if (k + 1) in boundaries and boundaries[k + 1].size > 0:
            rank_bk1 = _rank_mod2(boundaries[k + 1])
        else:
            rank_bk1 = 0

        # beta_k = dim(ker(d_k)) - dim(im(d_{k+1})) = (n_k - rank_bk) - rank_bk1
        betti[k] = max(0, n_k - rank_bk - rank_bk1)

    return betti


# ---------------------------------------------------------------------------
# Filtration and persistent Betti profiles
# ---------------------------------------------------------------------------

def compute_betti_profile(
    adjacency: np.ndarray,
    thresholds: Optional[np.ndarray] = None,
    n_thresholds: int = 20,
    max_dim: int = 2,
    region_label: str = "",
) -> BettiProfile:
    """
    Compute Betti numbers across a weight-threshold filtration of a connectome.

    At each threshold t, edges with weight >= t are included, and Betti numbers
    of the resulting clique complex are computed.

    Parameters
    ----------
    adjacency : ndarray
        Weighted adjacency matrix (N x N).
    thresholds : ndarray, optional
        Explicit threshold values.  If None, ``n_thresholds`` values are
        linearly spaced from 0 to max(adjacency).
    n_thresholds : int
        Number of threshold steps if ``thresholds`` is not provided.
    max_dim : int
        Maximum Betti number dimension.
    region_label : str
        Optional label for this region.

    Returns
    -------
    BettiProfile
        Betti numbers at each threshold.
    """
    if thresholds is None:
        w_max = np.max(np.abs(adjacency))
        if w_max == 0:
            w_max = 1.0
        thresholds = np.linspace(0, w_max, n_thresholds)

    b0 = np.zeros(len(thresholds), dtype=int)
    b1 = np.zeros(len(thresholds), dtype=int)
    b2 = np.zeros(len(thresholds), dtype=int)

    n = adjacency.shape[0]

    for ti, thresh in enumerate(thresholds):
        # Build thresholded graph
        mask = np.abs(adjacency) >= thresh
        np.fill_diagonal(mask, False)
        G = nx.DiGraph()
        G.add_nodes_from(range(n))
        rows, cols = np.where(mask)
        for r, c in zip(rows, cols):
            G.add_edge(int(r), int(c), weight=float(adjacency[r, c]))

        # Compute simplicial complex and Betti numbers
        simplices = compute_order_complex(G, max_dim=max_dim)
        betti = compute_betti_numbers(simplices, max_dim=max_dim)

        b0[ti] = betti.get(0, 0)
        b1[ti] = betti.get(1, 0)
        b2[ti] = betti.get(2, 0)

    return BettiProfile(
        thresholds=thresholds,
        betti_0=b0,
        betti_1=b1,
        betti_2=b2,
        region_label=region_label,
    )


# ---------------------------------------------------------------------------
# Neural motif identification
# ---------------------------------------------------------------------------

def identify_neural_motifs(
    G: nx.DiGraph,
    min_betti_1: int = 1,
    neighborhood_radius: int = 2,
) -> List[NeuralMotif]:
    """
    Identify subgraphs (local neighborhoods) with non-trivial topology.

    For each node, extract the ego-graph of the given radius, compute
    Betti numbers, and report neighborhoods where beta_1 or beta_2
    are non-zero.

    Parameters
    ----------
    G : nx.DiGraph
        The connectome graph.
    min_betti_1 : int
        Minimum beta_1 to qualify as a motif.
    neighborhood_radius : int
        Radius for ego-graph extraction.

    Returns
    -------
    list[NeuralMotif]
        List of identified neural motifs.
    """
    motifs: List[NeuralMotif] = []
    visited_sets: List[frozenset] = []

    for node in G.nodes():
        # Extract undirected ego graph then restrict to directed subgraph
        ego_nodes = set(nx.ego_graph(G.to_undirected(), node, radius=neighborhood_radius).nodes())
        ego_frozen = frozenset(ego_nodes)

        # Skip if we already analyzed a very similar neighborhood
        skip = False
        for vs in visited_sets:
            overlap = len(ego_frozen & vs) / max(len(ego_frozen | vs), 1)
            if overlap > 0.8:
                skip = True
                break
        if skip:
            continue
        visited_sets.append(ego_frozen)

        subG = G.subgraph(ego_nodes).copy()
        if subG.number_of_edges() < 3:
            continue

        simplices = compute_order_complex(subG, max_dim=3)
        betti = compute_betti_numbers(simplices, max_dim=2)

        b1 = betti.get(1, 0)
        b2 = betti.get(2, 0)

        if b1 >= min_betti_1 or b2 > 0:
            if b2 > 0:
                mtype = "cavity"
            elif b1 > 1:
                mtype = "complex"
            else:
                mtype = "cycle"

            motifs.append(NeuralMotif(
                nodes=sorted(ego_nodes),
                edges=list(subG.edges()),
                betti_1=b1,
                betti_2=b2,
                motif_type=mtype,
            ))

    return motifs


# ---------------------------------------------------------------------------
# Multiscale compression spectrum
# ---------------------------------------------------------------------------

def compute_compression_spectrum(
    adjacency: np.ndarray,
    scales: Optional[np.ndarray] = None,
    n_scales: int = 15,
) -> CompressionSpectrum:
    """
    Compute the multiscale compression spectrum of a connectome.

    At each scale (coarse-graining level), the adjacency matrix is downsampled
    by partitioning nodes into groups of increasing size.  The compression
    ratio is defined as the ratio of the effective rank of the coarsened
    matrix to its full dimension.

    Parameters
    ----------
    adjacency : ndarray
        Weighted adjacency matrix (N x N).
    scales : ndarray, optional
        Explicit partition sizes.  If None, logarithmically spaced from 1 to N.
    n_scales : int
        Number of scales if not explicitly provided.

    Returns
    -------
    CompressionSpectrum
        Compression ratios and singular value data at each scale.
    """
    n = adjacency.shape[0]
    if scales is None:
        scales = np.unique(np.logspace(0, np.log10(max(n, 2)), n_scales).astype(int))
        scales = scales[scales <= n]

    compression_ratios = np.zeros(len(scales))
    all_svs = []

    for si, block_size in enumerate(scales):
        if block_size >= n:
            # Maximally coarsened: single block
            compression_ratios[si] = 1.0 / n
            all_svs.append(np.array([np.sum(np.abs(adjacency))]))
            continue

        n_blocks = int(np.ceil(n / block_size))
        coarse = np.zeros((n_blocks, n_blocks))
        for i in range(n_blocks):
            ri = slice(i * block_size, min((i + 1) * block_size, n))
            for j in range(n_blocks):
                rj = slice(j * block_size, min((j + 1) * block_size, n))
                coarse[i, j] = np.mean(adjacency[ri, rj])

        svs = svdvals(coarse)
        all_svs.append(svs)

        # Effective rank (Shannon entropy of normalized singular values)
        svs_pos = svs[svs > 1e-12]
        if len(svs_pos) == 0:
            compression_ratios[si] = 0.0
            continue
        p = svs_pos / np.sum(svs_pos)
        entropy = -np.sum(p * np.log(p + 1e-30))
        eff_rank = np.exp(entropy)
        compression_ratios[si] = eff_rank / n_blocks

    # Overall effective rank from full matrix
    full_svs = svdvals(adjacency.astype(float))
    svs_pos = full_svs[full_svs > 1e-12]
    if len(svs_pos) > 0:
        p = svs_pos / np.sum(svs_pos)
        eff_rank = float(np.exp(-np.sum(p * np.log(p + 1e-30))))
    else:
        eff_rank = 0.0

    return CompressionSpectrum(
        scales=scales,
        compression_ratios=compression_ratios,
        singular_values=full_svs,
        effective_rank=eff_rank,
    )


# ---------------------------------------------------------------------------
# Region classification by topological complexity
# ---------------------------------------------------------------------------

def classify_regions(
    connectome: ConnectomeData,
    n_thresholds: int = 15,
    max_dim: int = 2,
) -> Dict[str, BettiProfile]:
    """
    Classify brain regions by their topological complexity using Betti profiles.

    Each region's sub-adjacency matrix is extracted and a filtration-based
    Betti profile is computed.  Regions are ranked by their complexity score
    (integral of beta_1 + 2*beta_2).

    Parameters
    ----------
    connectome : ConnectomeData
        Full connectome with region assignments.
    n_thresholds : int
        Number of filtration thresholds.
    max_dim : int
        Maximum Betti number dimension.

    Returns
    -------
    dict[str, BettiProfile]
        Mapping from region name to its Betti profile, sorted by complexity.
    """
    if connectome.region_assignments is None:
        raise ValueError("ConnectomeData must have region_assignments for classification.")

    regions = np.unique(connectome.region_assignments)
    profiles: Dict[str, BettiProfile] = {}

    for reg_id in regions:
        mask = connectome.region_assignments == reg_id
        sub_adj = connectome.adjacency[np.ix_(mask, mask)]

        if sub_adj.shape[0] < 3:
            continue

        label = ""
        if connectome.region_names is not None and int(reg_id) < len(connectome.region_names):
            label = connectome.region_names[int(reg_id)]
        else:
            label = f"Region_{reg_id}"

        profile = compute_betti_profile(
            sub_adj,
            n_thresholds=n_thresholds,
            max_dim=max_dim,
            region_label=label,
        )
        profiles[label] = profile

    # Sort by complexity score descending
    profiles = dict(sorted(profiles.items(), key=lambda x: x[1].complexity_score, reverse=True))
    return profiles


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def plot_betti_profile_heatmap(
    profiles: Dict[str, BettiProfile],
    betti_dim: int = 1,
    title: Optional[str] = None,
    ax: Optional[plt.Axes] = None,
    cmap: str = "viridis",
) -> plt.Figure:
    """
    Plot a heatmap of Betti numbers across regions and filtration thresholds.

    Parameters
    ----------
    profiles : dict[str, BettiProfile]
        Betti profiles keyed by region name.
    betti_dim : int
        Which Betti number to plot (0, 1, or 2).
    title : str, optional
        Figure title.
    ax : matplotlib Axes, optional
        Axes to plot on.  If None, a new figure is created.
    cmap : str
        Matplotlib colormap name.

    Returns
    -------
    matplotlib.figure.Figure
    """
    region_names = list(profiles.keys())
    n_regions = len(region_names)
    if n_regions == 0:
        raise ValueError("No profiles to plot.")

    # Collect data
    n_thresh = len(next(iter(profiles.values())).thresholds)
    data = np.zeros((n_regions, n_thresh))
    for i, name in enumerate(region_names):
        p = profiles[name]
        if betti_dim == 0:
            data[i] = p.betti_0
        elif betti_dim == 1:
            data[i] = p.betti_1
        else:
            data[i] = p.betti_2

    if ax is None:
        fig, ax = plt.subplots(figsize=(12, max(4, n_regions * 0.4)))
    else:
        fig = ax.figure

    thresholds = next(iter(profiles.values())).thresholds
    im = ax.imshow(data, aspect="auto", cmap=cmap, interpolation="nearest",
                   extent=[thresholds[0], thresholds[-1], n_regions - 0.5, -0.5])
    ax.set_yticks(range(n_regions))
    ax.set_yticklabels(region_names, fontsize=8)
    ax.set_xlabel("Filtration threshold")
    ax.set_ylabel("Brain region")
    if title is None:
        title = f"Betti-{betti_dim} profile heatmap"
    ax.set_title(title)
    plt.colorbar(im, ax=ax, label=f"$\\beta_{betti_dim}$")

    fig.tight_layout()
    return fig


def plot_compression_spectrum(
    spectrum: CompressionSpectrum,
    title: str = "Multiscale Compression Spectrum",
    ax: Optional[plt.Axes] = None,
) -> plt.Figure:
    """
    Plot the compression ratio as a function of coarse-graining scale.

    Parameters
    ----------
    spectrum : CompressionSpectrum
        Compression data from ``compute_compression_spectrum``.
    title : str
        Plot title.
    ax : matplotlib Axes, optional

    Returns
    -------
    matplotlib.figure.Figure
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 5))
    else:
        fig = ax.figure

    ax.plot(spectrum.scales, spectrum.compression_ratios, "o-", color="steelblue", linewidth=2)
    ax.set_xlabel("Coarse-graining block size")
    ax.set_ylabel("Compression ratio (eff. rank / dim)")
    ax.set_title(title)
    ax.set_xscale("log")
    ax.grid(True, alpha=0.3)
    ax.annotate(f"Effective rank: {spectrum.effective_rank:.1f}",
                xy=(0.95, 0.95), xycoords="axes fraction",
                ha="right", va="top", fontsize=10,
                bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))
    fig.tight_layout()
    return fig


def plot_motif_distribution(
    motifs: List[NeuralMotif],
    title: str = "Neural Motif Distribution",
    ax: Optional[plt.Axes] = None,
) -> plt.Figure:
    """
    Plot a bar chart of motif types and their Betti numbers.

    Parameters
    ----------
    motifs : list[NeuralMotif]
        Identified motifs.
    title : str
        Plot title.
    ax : matplotlib Axes, optional

    Returns
    -------
    matplotlib.figure.Figure
    """
    if ax is None:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    else:
        fig = ax.figure
        axes = [ax, ax.twinx()]

    # Type distribution
    type_counts: Dict[str, int] = {}
    for m in motifs:
        type_counts[m.motif_type] = type_counts.get(m.motif_type, 0) + 1

    colors = {"cycle": "steelblue", "cavity": "coral", "complex": "seagreen"}
    types = list(type_counts.keys())
    counts = [type_counts[t] for t in types]
    bar_colors = [colors.get(t, "gray") for t in types]

    axes[0].bar(types, counts, color=bar_colors, edgecolor="black")
    axes[0].set_xlabel("Motif type")
    axes[0].set_ylabel("Count")
    axes[0].set_title("Motif type distribution")

    # Betti number scatter
    b1_vals = [m.betti_1 for m in motifs]
    b2_vals = [m.betti_2 for m in motifs]
    sizes = [len(m.nodes) * 20 for m in motifs]
    scatter_colors = [colors.get(m.motif_type, "gray") for m in motifs]

    axes[1].scatter(b1_vals, b2_vals, s=sizes, c=scatter_colors, alpha=0.6,
                    edgecolors="black", linewidth=0.5)
    axes[1].set_xlabel("$\\beta_1$ (cycles)")
    axes[1].set_ylabel("$\\beta_2$ (cavities)")
    axes[1].set_title("Motif topology")
    axes[1].grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=14, fontweight="bold")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Synthetic data generation for examples
# ---------------------------------------------------------------------------

def generate_synthetic_connectome(
    n_neurons: int = 100,
    n_regions: int = 5,
    intra_density: float = 0.3,
    inter_density: float = 0.05,
    weight_scale: float = 1.0,
    seed: int = 42,
) -> ConnectomeData:
    """
    Generate a synthetic connectome with modular community structure.

    Parameters
    ----------
    n_neurons : int
        Total number of neurons.
    n_regions : int
        Number of brain regions (modules).
    intra_density : float
        Edge probability within a region.
    inter_density : float
        Edge probability between regions.
    weight_scale : float
        Scale for random edge weights (uniform [0, weight_scale]).
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    ConnectomeData
        Synthetic connectome with region assignments and labels.
    """
    rng = np.random.default_rng(seed)
    region_assignments = np.array([i % n_regions for i in range(n_neurons)])

    adj = np.zeros((n_neurons, n_neurons))
    for i in range(n_neurons):
        for j in range(n_neurons):
            if i == j:
                continue
            if region_assignments[i] == region_assignments[j]:
                if rng.random() < intra_density:
                    adj[i, j] = rng.uniform(0.1, weight_scale)
            else:
                if rng.random() < inter_density:
                    adj[i, j] = rng.uniform(0.01, weight_scale * 0.3)

    region_names = [f"Region_{k}" for k in range(n_regions)]
    node_labels = [f"N{i:03d}" for i in range(n_neurons)]

    # Random 3D coordinates
    coords = rng.standard_normal((n_neurons, 3)) * 10

    return ConnectomeData(
        adjacency=adj,
        node_labels=node_labels,
        region_assignments=region_assignments,
        region_names=region_names,
        coordinates=coords,
    )


def generate_synthetic_spike_times(
    n_neurons: int = 50,
    duration: float = 1.0,
    mean_rate: float = 20.0,
    seed: int = 42,
) -> Dict[int, np.ndarray]:
    """
    Generate synthetic Poisson spike trains for testing.

    Parameters
    ----------
    n_neurons : int
        Number of neurons.
    duration : float
        Recording duration in seconds.
    mean_rate : float
        Mean firing rate in Hz.
    seed : int
        Random seed.

    Returns
    -------
    dict[int, ndarray]
        Mapping from neuron ID to sorted spike times.
    """
    rng = np.random.default_rng(seed)
    spike_times: Dict[int, np.ndarray] = {}

    for nid in range(n_neurons):
        rate = mean_rate * rng.uniform(0.5, 2.0)
        n_spikes = rng.poisson(rate * duration)
        times = np.sort(rng.uniform(0, duration, size=n_spikes))
        spike_times[nid] = times

    return spike_times


# ---------------------------------------------------------------------------
# Main demonstration
# ---------------------------------------------------------------------------

def main() -> None:
    """Run a complete demonstration with synthetic data."""
    print("=" * 70)
    print("Neural Connectome Topology Analyzer -- Demonstration")
    print("=" * 70)

    # 1. Generate synthetic connectome
    print("\n[1] Generating synthetic connectome (80 neurons, 4 regions)...")
    connectome = generate_synthetic_connectome(
        n_neurons=80, n_regions=4, intra_density=0.25, inter_density=0.04, seed=123
    )
    print(f"    Adjacency shape: {connectome.adjacency.shape}")
    print(f"    Non-zero edges: {np.count_nonzero(connectome.adjacency)}")
    print(f"    Regions: {connectome.region_names}")

    # 2. Classify regions by topological complexity
    print("\n[2] Computing Betti profiles for each region...")
    profiles = classify_regions(connectome, n_thresholds=10, max_dim=2)
    for name, prof in profiles.items():
        print(f"    {name}: complexity = {prof.complexity_score:.2f}, "
              f"max(b1) = {np.max(prof.betti_1)}, max(b2) = {np.max(prof.betti_2)}")

    # 3. Compute compression spectrum
    print("\n[3] Computing multiscale compression spectrum...")
    spectrum = compute_compression_spectrum(connectome.adjacency, n_scales=10)
    print(f"    Effective rank: {spectrum.effective_rank:.2f}")
    print(f"    Compression ratios: {spectrum.compression_ratios}")

    # 4. Build causal DAG from synthetic spike data
    print("\n[4] Generating synthetic spike trains and constructing causal DAG...")
    spikes = generate_synthetic_spike_times(n_neurons=30, duration=0.5, seed=456)
    dag = construct_causal_dag(spikes, delta_t=0.005)
    print(f"    DAG nodes: {dag.number_of_nodes()}, edges: {dag.number_of_edges()}")
    print(f"    Is DAG: {nx.is_directed_acyclic_graph(dag)}")

    # 5. Find neural motifs
    print("\n[5] Identifying neural motifs in causal DAG...")
    motifs = identify_neural_motifs(dag, min_betti_1=1, neighborhood_radius=2)
    print(f"    Found {len(motifs)} motifs")
    for i, m in enumerate(motifs[:5]):
        print(f"    Motif {i}: type={m.motif_type}, nodes={len(m.nodes)}, "
              f"b1={m.betti_1}, b2={m.betti_2}")

    # 6. Generate visualizations
    print("\n[6] Generating visualizations...")
    try:
        fig1 = plot_betti_profile_heatmap(profiles, betti_dim=1,
                                          title="Beta-1 Across Brain Regions")
        fig1.savefig("betti_heatmap.png", dpi=150)
        print("    Saved: betti_heatmap.png")

        fig2 = plot_compression_spectrum(spectrum)
        fig2.savefig("compression_spectrum.png", dpi=150)
        print("    Saved: compression_spectrum.png")

        if motifs:
            fig3 = plot_motif_distribution(motifs)
            fig3.savefig("motif_distribution.png", dpi=150)
            print("    Saved: motif_distribution.png")

        plt.close("all")
    except Exception as e:
        print(f"    Visualization error (non-fatal): {e}")

    print("\n" + "=" * 70)
    print("Demonstration complete.")
    print("=" * 70)


if __name__ == "__main__":
    main()
