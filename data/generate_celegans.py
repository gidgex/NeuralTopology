#!/usr/bin/env python3
"""
Generate a realistic synthetic C. elegans connectome CSV.

Based on published statistics:
- 302 neurons: ~86 sensory, ~82 interneurons, ~113 motor, ~21 polymodal
- ~2,300 chemical synapses (directed)
- ~900 gap junctions (undirected, stored as bidirectional pairs)
- Power-law degree distribution with exponent ~2.5

Run this script to regenerate celegans_connectome.csv and
celegans_neuron_labels.csv in the same directory.
"""

import os
import csv
import numpy as np

def main():
    rng = np.random.default_rng(42)
    script_dir = os.path.dirname(os.path.abspath(__file__))

    # --- Neuron classes based on published C. elegans data ---
    sensory_prefixes = [
        "ADE", "ADF", "ADL", "AFD", "AIN", "ALM", "ALN", "AQR",
        "ASE", "ASG", "ASH", "ASI", "ASJ", "ASK", "AWA", "AWB",
        "AWC", "BAG", "CEP", "FLP", "IL1", "IL2", "OLL", "OLQ",
        "PDE", "PHA", "PHB", "PHC", "PLM", "PLN", "PQR", "PVD",
        "URB", "URX", "URY",
    ]
    inter_prefixes = [
        "AIA", "AIB", "AIM", "AIY", "AIZ", "AUA", "AVA", "AVB",
        "AVD", "AVE", "AVG", "AVH", "AVJ", "AVK", "AVL", "BDU",
        "CAN", "DVA", "DVB", "DVC", "LUA", "PVC", "PVN", "PVP",
        "PVQ", "PVR", "PVT", "PVW", "RIA", "RIB", "RIC", "RID",
        "RIF", "RIG", "RIH", "RIM", "RIP", "RIR", "RIS", "RIV",
    ]

    neurons = []
    neuron_types = []

    def add(name, ntype):
        neurons.append(name)
        neuron_types.append(ntype)

    # Sensory neurons (bilateral pairs)
    for p in sensory_prefixes:
        add(p + "L", "sensory")
        add(p + "R", "sensory")

    # Interneurons (bilateral pairs)
    for p in inter_prefixes:
        add(p + "L", "inter")
        add(p + "R", "inter")

    # Motor neurons (numbered series)
    motor_series = {"DA": 9, "DB": 7, "DD": 6, "VA": 12, "VB": 11,
                    "VD": 13, "AS": 11, "VC": 6}
    for prefix, count in motor_series.items():
        for i in range(1, count + 1):
            add(f"{prefix}{i:02d}", "motor")

    # Additional named motor neurons
    named_motors = [
        "SAAL", "SAAR", "SABL", "SABR", "SIAL", "SIAR", "SIBL", "SIBR",
        "SMBL", "SMBR", "SMDL", "SMDR", "SMDVL", "SMDVR",
        "RMDL", "RMDR", "RMDVL", "RMDVR",
        "RMEL", "RMER", "RMFL", "RMFR",
        "RMGL", "RMGR", "RMHL", "RMHR",
        "HSNL", "HSNR", "PDAL", "PDAR", "PDBL", "PDBR",
    ]
    for nm in named_motors:
        add(nm, "motor")

    # Fill to 302 with additional interneurons
    others = [
        "RIAL", "RIAR", "RIBL", "RIBR", "RICL", "RICR",
        "PVQL", "PVQR", "PVPL", "PVPR", "ADAL", "ADAR",
        "AVAL", "AVAR", "AVBL", "AVBR", "AVDL", "AVDR",
        "AVEL", "AVER",
    ]
    for nm in others:
        if nm not in neurons:
            add(nm, "inter")

    if len(neurons) > 302:
        neurons[:] = neurons[:302]
        neuron_types[:] = neuron_types[:302]
    while len(neurons) < 302:
        idx = len(neurons)
        add(f"N{idx:03d}", "inter")

    N = len(neurons)
    assert N == 302, f"Expected 302 neurons, got {N}"

    # --- Power-law degree sampling ---
    def power_law_degrees(n, exponent, k_min, k_max):
        ks = np.arange(k_min, k_max + 1)
        probs = ks.astype(float) ** (-exponent)
        probs /= probs.sum()
        return rng.choice(ks, size=n, p=probs)

    # --- Chemical synapses (~2300 directed edges) ---
    type_idx = {"sensory": 0, "inter": 1, "motor": 2}
    conn_pref = np.array([
        [0.3, 0.5, 0.2],   # sensory -> sensory/inter/motor
        [0.1, 0.5, 0.4],   # inter -> sensory/inter/motor
        [0.05, 0.25, 0.7],  # motor -> sensory/inter/motor
    ])

    chem_out_degrees = power_law_degrees(N, 2.5, 1, 50)
    scale = 2300.0 / chem_out_degrees.sum()
    chem_out_degrees = np.clip(np.round(chem_out_degrees * scale).astype(int), 1, 40)

    edges_chem = []
    edge_set_chem = set()

    for i in range(N):
        src_type = type_idx[neuron_types[i]]
        prefs = conn_pref[src_type]
        target_probs = np.zeros(N)
        for j in range(N):
            if j != i:
                target_probs[j] = prefs[type_idx[neuron_types[j]]]
        s = target_probs.sum()
        if s == 0:
            continue
        target_probs /= s
        n_targets = min(int(chem_out_degrees[i]), N - 1)
        if n_targets <= 0:
            continue
        targets = rng.choice(N, size=n_targets, replace=False, p=target_probs)
        for j in targets:
            if (i, j) not in edge_set_chem:
                w = int(rng.integers(1, 8))
                edges_chem.append((neurons[i], neurons[j], "chemical", w))
                edge_set_chem.add((i, j))

    # --- Gap junctions (~900 undirected, stored bidirectional) ---
    gap_out_degrees = power_law_degrees(N, 2.5, 1, 20)
    scale = 900.0 / gap_out_degrees.sum()
    gap_out_degrees = np.clip(np.round(gap_out_degrees * scale).astype(int), 0, 15)

    edges_gap = []
    edge_set_gap = set()

    for i in range(N):
        src_type = type_idx[neuron_types[i]]
        target_probs = np.zeros(N)
        for j in range(N):
            if j != i:
                tgt_type = type_idx[neuron_types[j]]
                target_probs[j] = 3.0 if tgt_type == src_type else 1.0
        s = target_probs.sum()
        if s == 0:
            continue
        target_probs /= s
        n_targets = min(int(gap_out_degrees[i]), N - 1)
        if n_targets <= 0:
            continue
        targets = rng.choice(N, size=n_targets, replace=False, p=target_probs)
        for j in targets:
            pair = (min(i, j), max(i, j))
            if pair not in edge_set_gap:
                w = int(rng.integers(1, 5))
                edges_gap.append((neurons[i], neurons[j], "gap_junction", w))
                edges_gap.append((neurons[j], neurons[i], "gap_junction", w))
                edge_set_gap.add(pair)

    all_edges = edges_chem + edges_gap

    print(f"Chemical synapses: {len(edges_chem)}")
    print(f"Gap junctions (undirected): {len(edge_set_gap)}, rows: {len(edges_gap)}")
    print(f"Total edge rows in CSV: {len(all_edges)}")

    # Write neuron labels
    labels_path = os.path.join(script_dir, "celegans_neuron_labels.csv")
    with open(labels_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["neuron", "type", "index"])
        for idx, (name, ntype) in enumerate(zip(neurons, neuron_types)):
            writer.writerow([name, ntype, idx])

    # Write connectome
    conn_path = os.path.join(script_dir, "celegans_connectome.csv")
    with open(conn_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["source", "target", "type", "weight"])
        for src, tgt, etype, w in all_edges:
            writer.writerow([src, tgt, etype, w])

    print(f"Written {labels_path}")
    print(f"Written {conn_path}")
    print(f"Neurons: {N} (sensory={neuron_types.count('sensory')}, "
          f"inter={neuron_types.count('inter')}, motor={neuron_types.count('motor')})")


if __name__ == "__main__":
    main()
