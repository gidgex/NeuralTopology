#!/usr/bin/env python3
"""
spike_train_topology.py
=======================

Tool for analyzing the topology of spike train recordings through
time-delayed causal graphs and time-varying Betti numbers.

This module constructs causal graphs from neural spike timing data, computes
time-varying topological invariants (Betti numbers), and detects topological
transitions that may correspond to neural state changes (e.g., sleep/wake
transitions, task switching, seizure onset).

The key hypothesis is that sudden changes in the Betti numbers beta_1 (cycles)
or beta_2 (cavities) of the causal graph correspond to qualitative shifts in
the functional organization of neural circuits.

Dependencies:
    numpy, scipy, networkx, matplotlib

Author: Daniel R. Greer
Date: March 2026
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import networkx as nx


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class SpikeData:
    """Container for spike train recordings."""

    neuron_ids: np.ndarray          # (M,) unique neuron identifiers
    spike_times: Dict[int, np.ndarray]  # neuron_id -> sorted spike times (s)
    duration: float                 # total recording duration (s)
    sampling_rate: Optional[float] = None  # original sampling rate if known
    metadata: Dict = field(default_factory=dict)


@dataclass
class TopologicalTimeSeries:
    """Time-varying Betti numbers and detected transitions."""

    time_centers: np.ndarray     # (T,) center times for each window
    betti_0: np.ndarray          # (T,) connected components
    betti_1: np.ndarray          # (T,) independent cycles
    betti_2: np.ndarray          # (T,) enclosed cavities
    n_edges: np.ndarray          # (T,) edge counts
    n_nodes: np.ndarray          # (T,) active node counts
    transitions: List[Dict]      # detected transition events


# ---------------------------------------------------------------------------
# I/O functions
# ---------------------------------------------------------------------------

def load_spike_times(filepath: Union[str, Path], format: str = "csv") -> SpikeData:
    """
    Load spike times from a CSV file.

    Expected CSV format:
        neuron_id, spike_time
        0, 0.0123
        0, 0.0456
        1, 0.0234
        ...

    Parameters
    ----------
    filepath : str or Path
        Path to the CSV file.
    format : str
        File format, currently only ``"csv"`` is supported.

    Returns
    -------
    SpikeData
        Loaded spike data.
    """
    filepath = Path(filepath)
    if format != "csv":
        raise ValueError(f"Unsupported format: {format}")

    data = np.loadtxt(filepath, delimiter=",", skiprows=1)
    if data.ndim == 1:
        data = data.reshape(1, -1)

    neuron_col = data[:, 0].astype(int)
    time_col = data[:, 1]

    unique_ids = np.unique(neuron_col)
    spike_dict: Dict[int, np.ndarray] = {}
    for nid in unique_ids:
        mask = neuron_col == nid
        spike_dict[int(nid)] = np.sort(time_col[mask])

    duration = float(np.max(time_col)) if len(time_col) > 0 else 0.0

    return SpikeData(
        neuron_ids=unique_ids,
        spike_times=spike_dict,
        duration=duration,
    )


# ---------------------------------------------------------------------------
# Causal graph construction
# ---------------------------------------------------------------------------

def build_causal_graph(
    spike_data: SpikeData,
    t_start: float,
    t_end: float,
    delta_t: float = 0.005,
    min_co_occurrences: int = 1,
) -> nx.DiGraph:
    """
    Construct a time-delayed causal graph from spikes in a time window.

    An edge i -> j is created if neuron i fires within [0, delta_t] before
    neuron j fires, at least ``min_co_occurrences`` times in the window.

    Parameters
    ----------
    spike_data : SpikeData
        Full spike recording.
    t_start : float
        Window start time (seconds).
    t_end : float
        Window end time (seconds).
    delta_t : float
        Maximum causal delay (seconds).
    min_co_occurrences : int
        Minimum number of causal co-occurrences to create an edge.

    Returns
    -------
    nx.DiGraph
        Causal graph for the time window.
    """
    # Collect events in window
    events: List[Tuple[float, int]] = []
    active_neurons = set()
    for nid, times in spike_data.spike_times.items():
        mask = (times >= t_start) & (times < t_end)
        window_times = times[mask]
        if len(window_times) > 0:
            active_neurons.add(nid)
            for t in window_times:
                events.append((t, nid))

    events.sort(key=lambda x: x[0])
    n_events = len(events)

    # Count causal co-occurrences
    edge_counts: Dict[Tuple[int, int], int] = {}
    for i in range(n_events):
        t_i, n_i = events[i]
        for j in range(i + 1, n_events):
            t_j, n_j = events[j]
            dt = t_j - t_i
            if dt > delta_t:
                break
            if n_i == n_j:
                continue
            key = (n_i, n_j)
            edge_counts[key] = edge_counts.get(key, 0) + 1

    # Build graph
    G = nx.DiGraph()
    G.add_nodes_from(sorted(active_neurons))
    for (u, v), count in edge_counts.items():
        if count >= min_co_occurrences:
            G.add_edge(u, v, weight=count)

    return G


# ---------------------------------------------------------------------------
# Betti number computation (simplified for directed graphs)
# ---------------------------------------------------------------------------

def _compute_betti_from_graph(G: nx.DiGraph, max_dim: int = 2) -> Dict[int, int]:
    """
    Compute Betti numbers of the clique complex of the underlying
    undirected graph using the rank-nullity method over Z/2Z.

    Parameters
    ----------
    G : nx.DiGraph
        Directed graph (undirected skeleton used).
    max_dim : int
        Maximum Betti dimension.

    Returns
    -------
    dict[int, int]
        Betti numbers.
    """
    G_und = G.to_undirected()

    # Enumerate simplices via cliques
    simplices: Dict[int, List[Tuple[int, ...]]] = {0: [(v,) for v in sorted(G_und.nodes())]}

    for clique in nx.enumerate_all_cliques(G_und):
        dim = len(clique) - 1
        if dim < 1:
            continue
        if dim > max_dim + 1:
            break
        if dim not in simplices:
            simplices[dim] = []
        simplices[dim].append(tuple(sorted(clique)))

    # Compute boundary matrices and ranks
    def boundary_matrix(k_simplices, km1_simplices):
        idx_map = {s: i for i, s in enumerate(km1_simplices)}
        B = np.zeros((len(km1_simplices), len(k_simplices)), dtype=np.int32)
        for j, sigma in enumerate(k_simplices):
            for fi in range(len(sigma)):
                face = sigma[:fi] + sigma[fi + 1:]
                if face in idx_map:
                    B[idx_map[face], j] = 1
        return B % 2

    def rank_mod2(M):
        M = M.copy() % 2
        rows, cols = M.shape
        rank = 0
        for c in range(cols):
            pivot = None
            for r in range(rank, rows):
                if M[r, c] == 1:
                    pivot = r
                    break
            if pivot is None:
                continue
            M[[rank, pivot]] = M[[pivot, rank]]
            for r in range(rows):
                if r != rank and M[r, c] == 1:
                    M[r] = (M[r] + M[rank]) % 2
            rank += 1
        return rank

    betti = {}
    for k in range(0, max_dim + 1):
        n_k = len(simplices.get(k, []))
        if n_k == 0:
            betti[k] = 0
            continue

        # rank of d_k
        if k >= 1 and k in simplices and (k - 1) in simplices:
            Bk = boundary_matrix(simplices[k], simplices[k - 1])
            rank_dk = rank_mod2(Bk) if Bk.size > 0 else 0
        else:
            rank_dk = 0

        # rank of d_{k+1}
        if (k + 1) in simplices and k in simplices and simplices[k + 1]:
            Bk1 = boundary_matrix(simplices[k + 1], simplices[k])
            rank_dk1 = rank_mod2(Bk1) if Bk1.size > 0 else 0
        else:
            rank_dk1 = 0

        betti[k] = max(0, n_k - rank_dk - rank_dk1)

    return betti


# ---------------------------------------------------------------------------
# Time-varying topology computation
# ---------------------------------------------------------------------------

def compute_time_varying_betti(
    spike_data: SpikeData,
    window_size: float = 0.050,
    step_size: float = 0.025,
    delta_t: float = 0.005,
    min_co_occurrences: int = 2,
    max_dim: int = 2,
    verbose: bool = False,
) -> TopologicalTimeSeries:
    """
    Compute time-varying Betti numbers of the causal graph in sliding windows.

    Parameters
    ----------
    spike_data : SpikeData
        Full spike recording.
    window_size : float
        Width of each analysis window (seconds).
    step_size : float
        Step between consecutive windows (seconds).
    delta_t : float
        Causal delay window for graph construction.
    min_co_occurrences : int
        Minimum causal co-occurrences per edge.
    max_dim : int
        Maximum Betti number dimension.
    verbose : bool
        Print progress messages.

    Returns
    -------
    TopologicalTimeSeries
        Time-varying Betti numbers and detected transitions.
    """
    t_start = 0.0
    t_end_global = spike_data.duration
    if t_end_global <= window_size:
        t_end_global = window_size + step_size

    n_windows = int(np.ceil((t_end_global - window_size) / step_size)) + 1
    time_centers = np.zeros(n_windows)
    b0 = np.zeros(n_windows, dtype=int)
    b1 = np.zeros(n_windows, dtype=int)
    b2 = np.zeros(n_windows, dtype=int)
    n_edges = np.zeros(n_windows, dtype=int)
    n_nodes = np.zeros(n_windows, dtype=int)

    for wi in range(n_windows):
        ws = t_start + wi * step_size
        we = ws + window_size
        time_centers[wi] = (ws + we) / 2.0

        if verbose and wi % 10 == 0:
            print(f"  Window {wi}/{n_windows}: [{ws:.3f}, {we:.3f}]")

        G = build_causal_graph(spike_data, ws, we, delta_t, min_co_occurrences)
        n_edges[wi] = G.number_of_edges()
        n_nodes[wi] = G.number_of_nodes()

        if G.number_of_edges() < 2:
            b0[wi] = G.number_of_nodes()
            continue

        betti = _compute_betti_from_graph(G, max_dim=max_dim)
        b0[wi] = betti.get(0, 0)
        b1[wi] = betti.get(1, 0)
        b2[wi] = betti.get(2, 0)

    # Detect transitions
    transitions = detect_topological_transitions(
        time_centers, b0, b1, b2, threshold_sigma=2.0
    )

    return TopologicalTimeSeries(
        time_centers=time_centers,
        betti_0=b0,
        betti_1=b1,
        betti_2=b2,
        n_edges=n_edges,
        n_nodes=n_nodes,
        transitions=transitions,
    )


# ---------------------------------------------------------------------------
# Transition detection
# ---------------------------------------------------------------------------

def detect_topological_transitions(
    times: np.ndarray,
    b0: np.ndarray,
    b1: np.ndarray,
    b2: np.ndarray,
    threshold_sigma: float = 2.0,
    smooth_window: int = 3,
) -> List[Dict]:
    """
    Detect moments of sudden topological change in the Betti time series.

    A transition is flagged when the absolute change in any Betti number
    between consecutive time steps exceeds ``threshold_sigma`` standard
    deviations of the derivative series.

    Parameters
    ----------
    times : ndarray
        Time points.
    b0, b1, b2 : ndarray
        Betti number time series.
    threshold_sigma : float
        Number of standard deviations for the transition threshold.
    smooth_window : int
        Moving average window for smoothing before differentiation.

    Returns
    -------
    list[dict]
        Detected transitions with keys: ``time``, ``betti_dim``,
        ``delta``, ``direction`` ("increase" or "decrease").
    """
    transitions: List[Dict] = []

    def _smooth(x, w):
        if w <= 1 or len(x) <= w:
            return x.astype(float)
        kernel = np.ones(w) / w
        return np.convolve(x, kernel, mode="same")

    for dim, series in enumerate([b0, b1, b2]):
        smoothed = _smooth(series, smooth_window)
        deriv = np.diff(smoothed)

        if len(deriv) == 0:
            continue

        mu = np.mean(deriv)
        sigma = np.std(deriv)
        if sigma < 1e-10:
            continue

        threshold = threshold_sigma * sigma

        for i, d in enumerate(deriv):
            if abs(d - mu) > threshold:
                transitions.append({
                    "time": float(times[i + 1]),
                    "betti_dim": dim,
                    "delta": float(d),
                    "direction": "increase" if d > 0 else "decrease",
                    "magnitude": float(abs(d - mu) / sigma),
                })

    # Sort by time
    transitions.sort(key=lambda x: x["time"])
    return transitions


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def plot_topological_time_series(
    tts: TopologicalTimeSeries,
    title: str = "Time-Varying Topology of Causal Graph",
    figsize: Tuple[float, float] = (14, 10),
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot the time-varying Betti numbers with transition markers.

    Produces a multi-panel figure showing beta_0, beta_1, beta_2, and
    graph statistics (edge/node counts) over time, with vertical lines
    at detected transitions.

    Parameters
    ----------
    tts : TopologicalTimeSeries
        Computed topological time series.
    title : str
        Figure title.
    figsize : tuple
        Figure dimensions.
    save_path : str, optional
        If provided, save figure to this path.

    Returns
    -------
    matplotlib.figure.Figure
    """
    fig = plt.figure(figsize=figsize)
    gs = gridspec.GridSpec(4, 1, height_ratios=[1, 1.2, 1.2, 0.8], hspace=0.3)
    t = tts.time_centers

    # Panel 1: beta_0
    ax0 = fig.add_subplot(gs[0])
    ax0.plot(t, tts.betti_0, color="gray", linewidth=1.5, label="$\\beta_0$")
    ax0.set_ylabel("$\\beta_0$\n(components)")
    ax0.legend(loc="upper right")
    ax0.grid(True, alpha=0.3)

    # Panel 2: beta_1
    ax1 = fig.add_subplot(gs[1], sharex=ax0)
    ax1.plot(t, tts.betti_1, color="steelblue", linewidth=1.5, label="$\\beta_1$")
    ax1.fill_between(t, 0, tts.betti_1, alpha=0.2, color="steelblue")
    ax1.set_ylabel("$\\beta_1$\n(cycles)")
    ax1.legend(loc="upper right")
    ax1.grid(True, alpha=0.3)

    # Panel 3: beta_2
    ax2 = fig.add_subplot(gs[2], sharex=ax0)
    ax2.plot(t, tts.betti_2, color="coral", linewidth=1.5, label="$\\beta_2$")
    ax2.fill_between(t, 0, tts.betti_2, alpha=0.2, color="coral")
    ax2.set_ylabel("$\\beta_2$\n(cavities)")
    ax2.legend(loc="upper right")
    ax2.grid(True, alpha=0.3)

    # Panel 4: graph statistics
    ax3 = fig.add_subplot(gs[3], sharex=ax0)
    ax3.plot(t, tts.n_edges, color="green", linewidth=1, alpha=0.7, label="edges")
    ax3_twin = ax3.twinx()
    ax3_twin.plot(t, tts.n_nodes, color="orange", linewidth=1, alpha=0.7, label="nodes")
    ax3.set_ylabel("Edge count")
    ax3_twin.set_ylabel("Node count")
    ax3.set_xlabel("Time (s)")
    ax3.legend(loc="upper left")
    ax3_twin.legend(loc="upper right")
    ax3.grid(True, alpha=0.3)

    # Mark transitions on all panels
    transition_colors = {0: "gray", 1: "steelblue", 2: "coral"}
    for tr in tts.transitions:
        for ax in [ax0, ax1, ax2]:
            ax.axvline(tr["time"], color=transition_colors.get(tr["betti_dim"], "red"),
                       linestyle="--", alpha=0.5, linewidth=0.8)

    fig.suptitle(title, fontsize=14, fontweight="bold")

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


# ---------------------------------------------------------------------------
# Synthetic data for demonstrations
# ---------------------------------------------------------------------------

def generate_state_switching_spikes(
    n_neurons: int = 40,
    duration: float = 2.0,
    switch_times: Optional[List[float]] = None,
    rates: Optional[List[float]] = None,
    correlation_strengths: Optional[List[float]] = None,
    seed: int = 42,
) -> SpikeData:
    """
    Generate synthetic spike trains with state-dependent statistics.

    The simulation alternates between states with different firing rates
    and inter-neuron correlation levels, simulating state transitions
    (e.g., resting vs. active, sleep vs. wake).

    Parameters
    ----------
    n_neurons : int
        Number of neurons.
    duration : float
        Total recording duration (seconds).
    switch_times : list[float], optional
        Times at which state transitions occur.
        Default: [0.5, 1.0, 1.5].
    rates : list[float], optional
        Firing rates (Hz) for each state segment.
        Default: [10, 40, 10, 50].
    correlation_strengths : list[float], optional
        Pairwise correlation strength for each segment.
        Default: [0.1, 0.5, 0.1, 0.7].
    seed : int
        Random seed.

    Returns
    -------
    SpikeData
        Synthetic spike data with state transitions.
    """
    rng = np.random.default_rng(seed)

    if switch_times is None:
        switch_times = [0.5, 1.0, 1.5]
    if rates is None:
        rates = [10.0, 40.0, 10.0, 50.0]
    if correlation_strengths is None:
        correlation_strengths = [0.1, 0.5, 0.1, 0.7]

    boundaries = [0.0] + switch_times + [duration]
    spike_times: Dict[int, List[float]] = {i: [] for i in range(n_neurons)}

    for seg_idx in range(len(boundaries) - 1):
        t_start = boundaries[seg_idx]
        t_end = boundaries[seg_idx + 1]
        seg_duration = t_end - t_start
        rate = rates[min(seg_idx, len(rates) - 1)]
        corr = correlation_strengths[min(seg_idx, len(correlation_strengths) - 1)]

        for nid in range(n_neurons):
            # Base Poisson spikes
            n_spikes = rng.poisson(rate * seg_duration)
            times = rng.uniform(t_start, t_end, size=n_spikes)

            # Add correlated spikes (shared events across neurons)
            n_shared = int(corr * n_spikes)
            shared_base = rng.uniform(t_start, t_end, size=n_shared)
            jittered = shared_base + rng.normal(0, 0.001, size=n_shared)
            jittered = jittered[(jittered >= t_start) & (jittered < t_end)]

            all_times = np.concatenate([times, jittered])
            spike_times[nid].extend(all_times.tolist())

    # Convert to sorted arrays
    spike_dict: Dict[int, np.ndarray] = {}
    for nid, times in spike_times.items():
        spike_dict[nid] = np.sort(np.array(times))

    return SpikeData(
        neuron_ids=np.arange(n_neurons),
        spike_times=spike_dict,
        duration=duration,
        metadata={
            "switch_times": switch_times,
            "rates": rates,
            "correlation_strengths": correlation_strengths,
        },
    )


# ---------------------------------------------------------------------------
# Main demonstration
# ---------------------------------------------------------------------------

def main() -> None:
    """Run a demonstration of spike train topology analysis."""
    print("=" * 70)
    print("Spike Train Topology Analyzer -- Demonstration")
    print("=" * 70)

    # Generate synthetic data with state switches
    print("\n[1] Generating synthetic spike data with state transitions...")
    spike_data = generate_state_switching_spikes(
        n_neurons=30,
        duration=2.0,
        switch_times=[0.5, 1.0, 1.5],
        rates=[10, 40, 15, 50],
        correlation_strengths=[0.1, 0.5, 0.1, 0.7],
        seed=42,
    )
    total_spikes = sum(len(v) for v in spike_data.spike_times.values())
    print(f"    Neurons: {len(spike_data.neuron_ids)}")
    print(f"    Duration: {spike_data.duration:.2f} s")
    print(f"    Total spikes: {total_spikes}")
    print(f"    True switch times: {spike_data.metadata['switch_times']}")

    # Compute time-varying topology
    print("\n[2] Computing time-varying Betti numbers...")
    tts = compute_time_varying_betti(
        spike_data,
        window_size=0.100,
        step_size=0.050,
        delta_t=0.005,
        min_co_occurrences=2,
        max_dim=2,
        verbose=True,
    )
    print(f"    Windows analyzed: {len(tts.time_centers)}")
    print(f"    max(beta_0) = {np.max(tts.betti_0)}")
    print(f"    max(beta_1) = {np.max(tts.betti_1)}")
    print(f"    max(beta_2) = {np.max(tts.betti_2)}")

    # Report transitions
    print(f"\n[3] Detected {len(tts.transitions)} topological transitions:")
    for tr in tts.transitions:
        print(f"    t = {tr['time']:.3f} s | beta_{tr['betti_dim']} "
              f"{tr['direction']} (delta = {tr['delta']:.1f}, "
              f"z = {tr['magnitude']:.1f} sigma)")

    # Visualize
    print("\n[4] Generating visualization...")
    try:
        fig = plot_topological_time_series(
            tts,
            title="Topological Transitions in Synthetic Neural Data",
            save_path="spike_topology.png",
        )
        print("    Saved: spike_topology.png")
        plt.close("all")
    except Exception as e:
        print(f"    Visualization error (non-fatal): {e}")

    print("\n" + "=" * 70)
    print("Demonstration complete.")
    print("=" * 70)


if __name__ == "__main__":
    main()
