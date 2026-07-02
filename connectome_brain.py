"""
connectome_brain.py  --  the real mapped fly brain, stepped live
================================================================

Loads the FlyWire v783 connectome cache (see build_connectome.py) and runs it as
a closed-loop-friendly leaky integrate-and-fire network. This is NOT a random
evolved net: every neuron and every synapse is the actual mapped Drosophila
brain (138,639 neurons, 15 M synapses), with the excitatory/inhibitory signs the
connectome ships.

The dynamics reproduce the Shiu et al. connectome model (model.py, Brian2):

    dv/dt = (v_0 - v + g) / t_mbr        leaky membrane, decays to rest
    dg/dt = -g / tau                     synaptic input decays
    spike when v > v_th                  then v -> v_rst, g -> 0, refractory 2.2 ms
    presynaptic spike: g_post += w       w = signed synapse count * w_syn, 1.8 ms delay

Constants are Kakaria & de Bivort 2017 (membrane) / Lazar et al. (refractory) /
Paul et al. (delay), same as the paper's default_params.

Why not Brian2 directly: Brian2 is built for offline batch experiments and does
not step cleanly inside a per-frame physics loop with changing sensory input.
This stepper is the same equations vectorised in NumPy/scipy so it can be driven
one control tick at a time. validate_connectome.py checks it reproduces the
paper's sugar -> MN9 result, which is the correctness anchor for the port.

Coordinates/units: potentials in mV, time in ms.
"""
from __future__ import annotations
import json
import pathlib
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
import scipy.sparse as sp

CACHE = pathlib.Path(__file__).parent / "cache"


@dataclass
class BrainParams:
    # Kakaria & de Bivort 2017
    v_0: float = -52.0        # resting potential (mV)
    v_rst: float = -52.0      # reset potential after a spike (mV)
    v_th: float = -45.0       # spike threshold (mV)
    t_mbr: float = 20.0       # membrane time constant (ms)
    # Jurgensen et al.
    tau: float = 5.0          # synaptic time constant (ms)
    # Lazar et al.
    t_rfc: float = 2.2        # refractory period (ms)
    # Paul et al.
    t_dly: float = 1.8        # synaptic transmission delay (ms)
    # free parameters (paper)
    w_syn: float = 0.275      # mV per unit of signed synapse count
    f_poi: float = 250.0      # Poisson input scaling (one event reliably spikes)
    # readout
    tau_rate: float = 100.0   # low-pass window for firing-rate readout (ms)


class ConnectomeBrain:
    def __init__(
        self,
        dt_ms: float = 1.0,
        params: Optional[BrainParams] = None,
        seed: Optional[int] = None,
        cache_dir: pathlib.Path = CACHE,
    ):
        self.p = params or BrainParams()
        self.dt = float(dt_ms)
        self.rng = np.random.default_rng(seed)

        W_path = cache_dir / "W_783.npz"
        if not W_path.exists():
            raise FileNotFoundError(
                f"{W_path} not found. Run `uv run build_connectome.py` first."
            )
        # W[post, pre] = signed synapse count, CSC for cheap column gathering.
        self.W: sp.csc_matrix = sp.load_npz(W_path).tocsc().astype(np.float32)
        self.flyids: np.ndarray = np.load(cache_dir / "neurons_783.npy")
        meta = json.loads((cache_dir / "meta_783.json").read_text())
        self.N: int = int(meta["N"])
        self.sugar_idx = np.asarray(meta["sugar_idx"], dtype=np.int64)
        self.mn9_idx: Optional[int] = meta["mn9_idx"]
        self.sez_groups: dict[str, list[int]] = meta.get("sez_groups", {})

        # precompute exponential decay factors for exp-Euler integration
        self._decay_v = np.exp(-self.dt / self.p.t_mbr).astype(np.float32)
        self._decay_g = np.exp(-self.dt / self.p.tau).astype(np.float32)
        self._rate_alpha = np.float32(self.dt / self.p.tau_rate)
        self._poi_kick = np.float32(self.p.w_syn * self.p.f_poi)

        # synaptic delay ring buffer (spike vectors delayed by t_dly)
        self._delay_steps = max(0, int(round(self.p.t_dly / self.dt)))
        self._delay_buf: list[np.ndarray] = []
        self._delay_ptr = 0

        # sensory drive: Hz per neuron, sparse via an index/rate list
        self._drive_idx = np.empty(0, dtype=np.int64)
        self._drive_hz = np.empty(0, dtype=np.float32)

        # neurons exempt from the refractory period (Poisson sensory targets),
        # so they track their drive rate faithfully like the paper's PoissonInput.
        self._no_refrac = np.zeros(self.N, dtype=bool)
        self._no_refrac[self.sugar_idx] = True

        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        p = self.p
        self.v = np.full(self.N, p.v_0, dtype=np.float32)
        self.g = np.zeros(self.N, dtype=np.float32)
        self.refrac = np.zeros(self.N, dtype=np.float32)   # ms remaining
        self.rate = np.zeros(self.N, dtype=np.float32)     # Hz, low-passed
        self.spikes = np.zeros(self.N, dtype=np.float32)   # last-step fired flags
        self.last_spike_count = 0
        self._delay_buf = [np.zeros(self.N, dtype=np.float32)
                           for _ in range(max(1, self._delay_steps))]
        self._delay_ptr = 0

    # ------------------------------------------------------------------ drive
    def set_drive(self, indices: Sequence[int], rate_hz: float) -> None:
        """Set (replace) the Poisson sensory drive to `indices` at `rate_hz`.

        Replaces any previous drive. Call with rate_hz=0 or empty indices to clear.
        """
        idx = np.asarray(list(indices), dtype=np.int64)
        if idx.size == 0 or rate_hz <= 0:
            self._drive_idx = np.empty(0, dtype=np.int64)
            self._drive_hz = np.empty(0, dtype=np.float32)
        else:
            self._drive_idx = idx
            self._drive_hz = np.full(idx.size, float(rate_hz), dtype=np.float32)

    def set_sugar_drive(self, rate_hz: float) -> None:
        """Drive the sugar-sensing GRNs -- the sim's 'I smell/taste food' signal."""
        self.set_drive(self.sugar_idx, rate_hz)

    # ------------------------------------------------------------------- step
    def step(self, n_steps: int = 1) -> None:
        p = self.p
        dt = self.dt
        W = self.W
        v_th, v_rst, v_0 = p.v_th, p.v_rst, p.v_0
        decay_v, decay_g = self._decay_v, self._decay_g
        rate_alpha = self._rate_alpha
        hz_per_step = np.float32(1000.0 / dt)   # a spike this step -> this many Hz
        total_fired = 0

        for _ in range(n_steps):
            active = self.refrac <= 0.0

            # 1. synaptic input: decay g, then deliver spikes that fired t_dly ago.
            self.g *= decay_g
            delayed = self._delay_buf[self._delay_ptr]
            fired_idx = np.flatnonzero(delayed)
            if fired_idx.size:
                # sum the connectome columns of the neurons that just spiked.
                # near-silent baseline => few columns => this is cheap.
                contrib = np.asarray(W[:, fired_idx].sum(axis=1),
                                     dtype=np.float32).ravel()
                self.g += p.w_syn * contrib

            # 2. sensory Poisson injection straight onto v (paper: target_var='v')
            if self._drive_idx.size:
                lam = self._drive_hz * (dt / 1000.0)
                events = self.rng.poisson(lam).astype(np.float32)
                np.add.at(self.v, self._drive_idx, events * self._poi_kick)

            # 3. integrate membrane (exp-Euler) for non-refractory neurons only.
            steady = v_0 + self.g
            v_new = steady + (self.v - steady) * decay_v
            self.v = np.where(active, v_new, self.v).astype(np.float32)

            # 4. spikes
            fired = active & (self.v >= v_th)
            self.spikes = fired.astype(np.float32)
            nfired = int(fired.sum())
            total_fired += nfired

            # 5. reset fired neurons (v -> v_rst, g -> 0, enter refractory)
            if nfired:
                self.v[fired] = v_rst
                self.g[fired] = 0.0
                enter_ref = fired & ~self._no_refrac
                self.refrac[enter_ref] = p.t_rfc

            # 6. refractory countdown
            self.refrac = np.maximum(0.0, self.refrac - dt).astype(np.float32)

            # 7. low-pass firing-rate readout (Hz)
            emission = self.spikes * hz_per_step
            self.rate += (emission - self.rate) * rate_alpha

            # 8. push this step's spikes into the delay ring buffer
            self._delay_buf[self._delay_ptr] = self.spikes.copy()
            self._delay_ptr = (self._delay_ptr + 1) % len(self._delay_buf)

        self.last_spike_count = total_fired

    # ---------------------------------------------------------------- readout
    def rate_of(self, indices: Sequence[int]) -> float:
        idx = np.asarray(list(indices), dtype=np.int64)
        if idx.size == 0:
            return 0.0
        return float(self.rate[idx].mean())

    def mn9_rate(self) -> float:
        """Proboscis motor-neuron firing rate (Hz). High => extend proboscis / feed."""
        if self.mn9_idx is None:
            return 0.0
        return float(self.rate[self.mn9_idx])

    def sugar_rate(self) -> float:
        return self.rate_of(self.sugar_idx)

    def group_rate(self, name: str) -> float:
        return self.rate_of(self.sez_groups.get(name, []))

    def mean_rate(self) -> float:
        return float(self.rate.mean())

    def active_count(self) -> int:
        """How many neurons carry non-trivial activity right now."""
        return int((self.rate > 1.0).sum())
