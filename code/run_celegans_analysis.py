#!/usr/bin/env python3
"""
run_celegans_analysis.py
========================

Loads the C. elegans connectome CSV, runs topological analyses using the
connectome_analyzer module, and saves results.

Workflow:
  1. Ensure the connectome CSV exists (generate if missing)
  2. Load the edge list and neuron labels into a ConnectomeData structure
  3. Compute Betti profiles for each neuron class (sensory/inter/motor)
  4. Compute the multiscale compression spectrum
  5. Build a causal DAG from the directed synapses
  6. Identify neural motifs with non-trivial topology
  7. Save results to JSON and generate plots

Dependencies:
    numpy, networkx, matplotlib, connectome_analyzer (local)

Author: Daniel R. Greer
Date: March 2026
"""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import networkx as nx

# Ensure local imports work
CODE_DIR = Path(__file__).resolve().parent
DATA_DIR = CODE_DIR.parent / "data"
sys.path.insert(0, str(CODE_DIR))

from connectome_analyzer import (
    ConnectomeData,
    BettiProfile,
    NeuralMotif,
    CompressionSpectrum,
    compute_betti_profile,
    compute_compression_spectrum,
    compute_order_complex,
    compute_betti_numbers,
    identify_neural_motifs,
    classify_regions,
    plot_betti_profile_heatmap,
    plot_compression_spectrum,
    plot_motif_distribution,
)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def ensure_data_exists() -> None:
    """Generate the connectome CSV if it does not exist."""
    connectome_csv = DATA_DIR / "celegans_connectome.csv"
    if not connectome_csv.exists() or connectome_csv.stat().st_size < 100:
        print("Connectome CSV not found or empty. Generating...")
        gen_script = DATA_DIR / "generate_celegans.py"
        if gen_script.exists():
            import importlib.util
            spec = importlib.util.spec_from_file_location("gen", str(gen_script))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            mod.main()
        else:
            raise FileNotFoundError(
                f"Neither connectome CSV nor generator script found in {DATA_DIR}"
            )


def load_edge_list(path: Path) -> List[Tuple[str, str, str, int]]:
    """Load edges from the connectome CSV.

    Returns list of (source, target, type, weight) tuples.
    """
    edges = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            edges.append((
                row["source"],
                row["target"],
                row["type"],
                int(row["weight"]),
            ))
    return edges


def load_neuron_labels(path: Path) -> Dict[str, Dict]:
    """Load neuron labels from CSV. Returns {name: {type, index}}."""
    labels = {}
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            labels[row["neuron"]] = {
                "type": row["type"],
                "index": int(row["index"]),
            }
    return labels


def build_connectome_data(
    edges: List[Tuple[str, str, str, int]],
    labels: Dict[str, Dict],
) -> ConnectomeData:
    """Build a ConnectomeData object from edges and neuron labels.

    Constructs a 302x302 weighted adjacency matrix and assigns region
    IDs based on neuron type (sensory=0, inter=1, motor=2).
    """
    # Build name-to-index mapping
    all_names = sorted(labels.keys(), key=lambda n: labels[n]["index"])
    name_to_idx = {name: labels[name]["index"] for name in all_names}
    N = len(all_names)

    adjacency = np.zeros((N, N), dtype=float)
    for src, tgt, etype, w in edges:
        i = name_to_idx.get(src)
        j = name_to_idx.get(tgt)
        if i is not None and j is not None:
            adjacency[i, j] += w

    # Region assignments: sensory=0, inter=1, motor=2
    type_to_region = {"sensory": 0, "inter": 1, "motor": 2}
    region_assignments = np.zeros(N, dtype=int)
    for name in all_names:
        idx = name_to_idx[name]
        region_assignments[idx] = type_to_region.get(labels[name]["type"], 1)

    return ConnectomeData(
        adjacency=adjacency,
        node_labels=all_names,
        region_assignments=region_assignments,
        region_names=["sensory", "interneuron", "motor"],
    )


# ---------------------------------------------------------------------------
# Analysis functions
# ---------------------------------------------------------------------------

def analyze_graph_properties(G: nx.DiGraph) -> Dict:
    """Compute basic graph-theoretic properties."""
    G_und = G.to_undirected()

    in_degrees = [d for _, d in G.in_degree()]
    out_degrees = [d for _, d in G.out_degree()]

    props = {
        "n_nodes": G.number_of_nodes(),
        "n_edges": G.number_of_edges(),
        "density": nx.density(G),
        "avg_in_degree": float(np.mean(in_degrees)),
        "avg_out_degree": float(np.mean(out_degrees)),
        "max_in_degree": int(np.max(in_degrees)),
        "max_out_degree": int(np.max(out_degrees)),
    }

    # Connected components on undirected version
    components = list(nx.connected_components(G_und))
    props["n_connected_components"] = len(components)
    props["largest_component_size"] = max(len(c) for c in components)

    # Clustering coefficient (undirected)
    props["avg_clustering"] = float(nx.average_clustering(G_und))

    # Check if DAG (should be approximately DAG for chemical synapses)
    props["is_dag"] = nx.is_directed_acyclic_graph(G)

    return props


def build_directed_graph(
    edges: List[Tuple[str, str, str, int]],
    edge_type: str = "chemical",
) -> nx.DiGraph:
    """Build a NetworkX DiGraph from edges of the given type."""
    G = nx.DiGraph()
    for src, tgt, etype, w in edges:
        if etype == edge_type:
            if G.has_edge(src, tgt):
                G[src][tgt]["weight"] += w
            else:
                G.add_edge(src, tgt, weight=w)
    return G


# ---------------------------------------------------------------------------
# Main analysis pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 70)
    print("C. elegans Connectome Topological Analysis")
    print("=" * 70)

    # --- Step 0: Ensure data exists ---
    ensure_data_exists()

    connectome_csv = DATA_DIR / "celegans_connectome.csv"
    labels_csv = DATA_DIR / "celegans_neuron_labels.csv"

    if not connectome_csv.exists():
        print(f"ERROR: {connectome_csv} not found.")
        sys.exit(1)
    if not labels_csv.exists():
        print(f"ERROR: {labels_csv} not found.")
        sys.exit(1)

    # --- Step 1: Load data ---
    print("\n[1] Loading connectome data...")
    edges = load_edge_list(connectome_csv)
    labels = load_neuron_labels(labels_csv)
    print(f"    Loaded {len(edges)} edges, {len(labels)} neurons")

    chem_edges = [e for e in edges if e[2] == "chemical"]
    gap_edges = [e for e in edges if e[2] == "gap_junction"]
    print(f"    Chemical synapses: {len(chem_edges)}")
    print(f"    Gap junction rows: {len(gap_edges)} ({len(gap_edges) // 2} undirected)")

    # --- Step 2: Build ConnectomeData ---
    print("\n[2] Building adjacency matrix...")
    connectome = build_connectome_data(edges, labels)
    print(f"    Adjacency shape: {connectome.adjacency.shape}")
    print(f"    Non-zero entries: {np.count_nonzero(connectome.adjacency)}")
    n_sensory = np.sum(connectome.region_assignments == 0)
    n_inter = np.sum(connectome.region_assignments == 1)
    n_motor = np.sum(connectome.region_assignments == 2)
    print(f"    Neuron types: sensory={n_sensory}, inter={n_inter}, motor={n_motor}")

    # --- Step 3: Graph properties ---
    print("\n[3] Computing graph properties (chemical synapse network)...")
    G_chem = build_directed_graph(edges, "chemical")
    props = analyze_graph_properties(G_chem)
    for key, val in props.items():
        print(f"    {key}: {val}")

    # --- Step 4: Classify regions by topological complexity ---
    # Use a small subset for speed (full connectome is too large for
    # exhaustive Betti computation)
    print("\n[4] Computing Betti profiles by neuron class...")
    print("    (Using subsampled adjacency for tractability)")

    # Subsample: take 15 neurons from each type
    subsample_size = 15
    profiles_by_class = {}
    for region_id, region_name in enumerate(["sensory", "interneuron", "motor"]):
        mask = connectome.region_assignments == region_id
        indices = np.where(mask)[0]
        if len(indices) > subsample_size:
            indices = indices[:subsample_size]
        sub_adj = connectome.adjacency[np.ix_(indices, indices)]

        profile = compute_betti_profile(
            sub_adj,
            n_thresholds=8,
            max_dim=2,
            region_label=region_name,
        )
        profiles_by_class[region_name] = profile
        print(f"    {region_name}: complexity={profile.complexity_score:.2f}, "
              f"max(b0)={np.max(profile.betti_0)}, "
              f"max(b1)={np.max(profile.betti_1)}, "
              f"max(b2)={np.max(profile.betti_2)}")

    # --- Step 5: Compression spectrum ---
    print("\n[5] Computing multiscale compression spectrum...")
    # Use a moderate-sized subgraph for tractability
    sub_size = 80
    sub_adj = connectome.adjacency[:sub_size, :sub_size]
    spectrum = compute_compression_spectrum(sub_adj, n_scales=10)
    print(f"    Effective rank: {spectrum.effective_rank:.2f}")
    print(f"    Compression ratios (first 5): "
          f"{spectrum.compression_ratios[:5]}")

    # --- Step 6: Neural motif identification ---
    print("\n[6] Identifying neural motifs in chemical synapse subgraph...")
    # Use a smaller subgraph for motif detection
    nodes_for_motif = list(G_chem.nodes())[:60]
    G_sub = G_chem.subgraph(nodes_for_motif).copy()
    # Convert to integer-labeled for the analyzer
    G_int = nx.convert_node_labels_to_integers(G_sub)
    motifs = identify_neural_motifs(G_int, min_betti_1=1, neighborhood_radius=2)
    print(f"    Found {len(motifs)} motifs in subgraph of {G_sub.number_of_nodes()} nodes")
    for i, m in enumerate(motifs[:10]):
        print(f"    Motif {i}: type={m.motif_type}, nodes={len(m.nodes)}, "
              f"b1={m.betti_1}, b2={m.betti_2}")

    # --- Step 7: Save results ---
    print("\n[7] Saving results...")
    output_dir = CODE_DIR.parent / "results"
    output_dir.mkdir(parents=True, exist_ok=True)

    results = {
        "dataset": "C. elegans synthetic connectome (302 neurons)",
        "graph_properties": props,
        "betti_profiles": {
            name: {
                "complexity_score": float(p.complexity_score),
                "max_betti_0": int(np.max(p.betti_0)),
                "max_betti_1": int(np.max(p.betti_1)),
                "max_betti_2": int(np.max(p.betti_2)),
                "thresholds": p.thresholds.tolist(),
                "betti_0": p.betti_0.tolist(),
                "betti_1": p.betti_1.tolist(),
                "betti_2": p.betti_2.tolist(),
            }
            for name, p in profiles_by_class.items()
        },
        "compression_spectrum": {
            "effective_rank": float(spectrum.effective_rank),
            "scales": spectrum.scales.tolist(),
            "compression_ratios": spectrum.compression_ratios.tolist(),
        },
        "motifs": {
            "count": len(motifs),
            "types": {},
        },
    }

    # Count motif types
    for m in motifs:
        results["motifs"]["types"][m.motif_type] = (
            results["motifs"]["types"].get(m.motif_type, 0) + 1
        )

    results_path = output_dir / "celegans_analysis_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"    Results saved to {results_path}")

    # --- Step 8: Generate plots ---
    print("\n[8] Generating plots...")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        # Betti profile heatmap
        if profiles_by_class:
            fig1 = plot_betti_profile_heatmap(
                profiles_by_class, betti_dim=1,
                title="C. elegans: Beta-1 by Neuron Class",
            )
            fig1_path = output_dir / "celegans_betti_heatmap.png"
            fig1.savefig(str(fig1_path), dpi=150)
            print(f"    Saved: {fig1_path}")
            plt.close(fig1)

        # Compression spectrum
        fig2 = plot_compression_spectrum(
            spectrum, title="C. elegans: Compression Spectrum"
        )
        fig2_path = output_dir / "celegans_compression_spectrum.png"
        fig2.savefig(str(fig2_path), dpi=150)
        print(f"    Saved: {fig2_path}")
        plt.close(fig2)

        # Motif distribution
        if motifs:
            fig3 = plot_motif_distribution(
                motifs, title="C. elegans: Neural Motif Distribution"
            )
            fig3_path = output_dir / "celegans_motif_distribution.png"
            fig3.savefig(str(fig3_path), dpi=150)
            print(f"    Saved: {fig3_path}")
            plt.close(fig3)

        # Degree distribution plot
        fig4, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        in_deg = [d for _, d in G_chem.in_degree()]
        out_deg = [d for _, d in G_chem.out_degree()]
        ax1.hist(in_deg, bins=30, color="steelblue", alpha=0.7, label="In-degree")
        ax1.hist(out_deg, bins=30, color="coral", alpha=0.7, label="Out-degree")
        ax1.set_xlabel("Degree")
        ax1.set_ylabel("Count")
        ax1.set_title("C. elegans Degree Distribution")
        ax1.legend()

        # Log-log degree distribution
        deg_vals = sorted(set(in_deg + out_deg))
        in_counts = [in_deg.count(d) for d in deg_vals]
        out_counts = [out_deg.count(d) for d in deg_vals]
        ax2.loglog(deg_vals, in_counts, "o-", color="steelblue",
                   markersize=4, label="In-degree")
        ax2.loglog(deg_vals, out_counts, "s-", color="coral",
                   markersize=4, label="Out-degree")
        ax2.set_xlabel("Degree (log)")
        ax2.set_ylabel("Count (log)")
        ax2.set_title("Log-Log Degree Distribution")
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        fig4.tight_layout()
        fig4_path = output_dir / "celegans_degree_distribution.png"
        fig4.savefig(str(fig4_path), dpi=150)
        print(f"    Saved: {fig4_path}")
        plt.close(fig4)

    except Exception as e:
        print(f"    Plot generation error (non-fatal): {e}")

    print("\n" + "=" * 70)
    print("Analysis complete.")
    print(f"Results directory: {output_dir}")
    print("=" * 70)


if __name__ == "__main__":
    main()
