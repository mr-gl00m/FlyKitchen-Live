"""
build_connectome.py  --  one-time cache builder
================================================

Bakes the FlyWire v783 connectome (Completeness_783.csv + Connectivity_783.parquet,
~100 MB, 15 M synapses) into a compact cache the live stepper can load in a second:

    cache/W_783.npz        signed connectivity, scipy.sparse CSC  (post x pre)
    cache/neurons_783.npy  flywire IDs in matrix-index order      (N,)
    cache/meta_783.json    named neuron sets: sugar GRNs, MN9, SEZ groups

Run once:  uv run build_connectome.py
Idempotent: skips if the cache already exists (pass --force to rebuild).

The matrix stores the raw signed synapse count ("Excitatory x Connectivity")
straight from the connectome. The synaptic weight scale (w_syn) is applied at
runtime by ConnectomeBrain so it stays a tunable knob, exactly like the paper's
free parameter.
"""
from __future__ import annotations
import json
import pickle
import sys
import pathlib

import numpy as np
import pandas as pd
import scipy.sparse as sp

HERE = pathlib.Path(__file__).parent
BRAIN = HERE / "fly_brain_local" / "fly_brain"
CACHE = HERE / "cache"

COMP_CSV = BRAIN / "Completeness_783.csv"
CON_PQT = BRAIN / "Connectivity_783.parquet"
SEZ_PKL = BRAIN / "sez_neurons.pickle"

# Sugar-sensing gustatory receptor neurons, right hemisphere (from the paper's
# example.ipynb). These are the sensory input for feeding. One of the original 21
# was dropped between FlyWire v630 and v783; the loader keeps whatever resolves.
SUGAR_IDS = [
    720575940624963786, 720575940630233916, 720575940637568838, 720575940638202345,
    720575940617000768, 720575940630797113, 720575940632889389, 720575940621754367,
    720575940621502051, 720575940640649691, 720575940639332736, 720575940616885538,
    720575940639198653, 720575940620900446, 720575940617937543, 720575940632425919,
    720575940633143833, 720575940612670570, 720575940628853239, 720575940629176663,
    720575940611875570,
]
# MN9: the proboscis motor neuron. Sugar -> ... -> MN9 -> proboscis extension is
# the connectome pathway the Shiu et al. paper validated against real flies.
MN9_ID = 720575940660219265


def build(force: bool = False) -> None:
    W_path = CACHE / "W_783.npz"
    if W_path.exists() and not force:
        print(f"[cache] {W_path} exists; pass --force to rebuild. Nothing to do.")
        return

    CACHE.mkdir(exist_ok=True)

    print(f"[load] {COMP_CSV.name} ...")
    comp = pd.read_csv(COMP_CSV, index_col=0)
    flyids = comp.index.to_numpy(dtype=np.int64)          # matrix index -> flywire id
    N = len(flyids)
    id2idx = {int(f): i for i, f in enumerate(flyids)}
    print(f"       {N} neurons")

    print(f"[load] {CON_PQT.name} (this is the big one) ...")
    con = pd.read_parquet(
        CON_PQT,
        columns=["Presynaptic_Index", "Postsynaptic_Index", "Excitatory x Connectivity"],
    )
    pre = con["Presynaptic_Index"].to_numpy(dtype=np.int32)
    post = con["Postsynaptic_Index"].to_numpy(dtype=np.int32)
    wsyn = con["Excitatory x Connectivity"].to_numpy(dtype=np.float32)
    print(f"       {len(pre)} synapse entries")

    # W[post, pre] = signed synapse count. COO sums duplicate (pre,post) pairs.
    # CSC so the stepper can gather columns of neurons that just fired cheaply.
    W = sp.coo_matrix((wsyn, (post, pre)), shape=(N, N), dtype=np.float32).tocsc()
    W.eliminate_zeros()
    print(f"[build] CSC matrix {W.shape}  nnz={W.nnz}  "
          f"({W.data.nbytes / 1e6:.0f} MB data)")

    sp.save_npz(W_path, W)
    np.save(CACHE / "neurons_783.npy", flyids)

    def resolve(ids):
        return [id2idx[int(f)] for f in ids if int(f) in id2idx]

    sugar_idx = resolve(SUGAR_IDS)
    mn9_idx = id2idx.get(MN9_ID)
    print(f"[map]   sugar GRNs resolved: {len(sugar_idx)}/{len(SUGAR_IDS)}  "
          f"MN9 index: {mn9_idx}")

    sez_groups: dict[str, list[int]] = {}
    if SEZ_PKL.exists():
        with open(SEZ_PKL, "rb") as f:
            sez = pickle.load(f)
        for name, ids in sez.items():
            idxs = resolve(ids)
            if idxs:
                sez_groups[str(name)] = idxs
        print(f"[map]   SEZ named groups resolved: {len(sez_groups)}")

    meta = {
        "version": 783,
        "N": int(N),
        "sugar_idx": sugar_idx,
        "mn9_idx": int(mn9_idx) if mn9_idx is not None else None,
        "sez_groups": sez_groups,
    }
    (CACHE / "meta_783.json").write_text(json.dumps(meta))
    print(f"[done]  cache written to {CACHE}")


if __name__ == "__main__":
    build(force="--force" in sys.argv)
