"""
FLYKITCHEN-LIVE trainer
=======================

MuJoCo physics + vectorized LIF brain population + GA + WebSocket bridge.
The browser viewer (fly-kitchen-live.html) connects to ws://localhost:8765 and
receives the scene state at 30Hz while this process runs training as fast as
it can in the background.

Usage:
    conda activate decipede
    python train_fly.py

Then open fly-kitchen-live.html in your browser.

Coordinate conventions:
    MuJoCo uses Z-up, right-handed. three.js viewer uses Y-up. The viewer
    does the conversion at render time; Python stays in MuJoCo space.
"""

from __future__ import annotations
import asyncio
import json
import threading
import queue
import time
import pathlib
import sys
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import mujoco
import websockets


# =========================================================================
# Config
# =========================================================================

CFG = {
    # population & GA
    "pop":              20,
    "trial_sec":        20.0,
    "mut_rate":         0.12,
    "mut_strength":     0.35,
    "elitism":          2,
    "tournament_k":     3,
    # brain — 3 motor neurons, read as bipolar tanh(rate-centered). each axis gets
    # persistent directional bias from random init instead of ±x pairs cancelling.
    "nIn":              20,
    "N":                60,
    "nOut":             3,
    "sparsity":         0.30,
    # physics
    "gravity":          3.0,
    "timestep":         0.002,
    # fly dynamics
    "thrust":           2.5,
    "fly_mass":         0.08,
    "fly_radius":       0.014,
    "joint_damping":    0.3,     # damping on each freejoint DoF — was 0.5, too restrictive; 0.3 gives terminal ~8 m/s
    "fly_friction":     0.10,    # sliding friction on fly vs surfaces (low → slides off walls easily)
    "stuck_speed":      0.05,    # if speed below this for stuck_time seconds → die ("stuck")
    "stuck_time":       4.0,
    "stuck_grace":      6.0,     # don't apply stuck check until this many seconds into trial
    # ecology
    "energy_drain":     0.035,   # ~28s till starvation — flies survive the 20s trial by default
    "warm_rate":        0.05,
    "bite_radius":      0.06,
    "trash_radius":     0.20,
    "stove_lethal_r":   0.12,
    "stove_warm_outer": 0.40,
    "stove_burn_time":  0.25,
    "trash_freshness":  2,        # 0..3
    "stove_on":         True,
    # runtime
    "sim_speed":        5.0,      # target faster-than-realtime multiplier
    "running":          False,
}

# World constants (kitchen positions in MuJoCo Z-up world frame)
APPLE_POS = np.array([0.3,  0.4,  0.795], dtype=np.float32)
TRASH_POS = np.array([1.6, -1.7,  0.50],  dtype=np.float32)
STOVE_POS = np.array([-1.5, -0.5, 0.95],  dtype=np.float32)

WS_HOST = "localhost"
WS_PORT = 8765


# =========================================================================
# LIF Population (vectorized across whole cohort)
# =========================================================================

class LIFPopulation:
    """A population of recurrent LIF networks, simulated in parallel with NumPy.

    Shapes:
        W_in:   (pop, nIn, N)
        W_rec:  (pop, N, N)
        v, rate, refrac, spikes: (pop, N)
    """

    def __init__(self, pop: int, nIn: int, N: int, nOut: int,
                 sparsity: float = 0.30, rng: Optional[np.random.Generator] = None):
        self.pop = pop
        self.nIn = nIn
        self.N   = N
        self.nOut = nOut
        self.sparsity = sparsity
        self.rng = rng if rng is not None else np.random.default_rng()

        self.tau_v = 0.025
        self.tau_r = 0.060
        self.vThr  = 1.0
        self.refractoryDur = 0.003

        self.W_in  = np.zeros((pop, nIn, N), dtype=np.float32)
        self.W_rec = np.zeros((pop, N, N),   dtype=np.float32)
        self.v      = np.zeros((pop, N), dtype=np.float32)
        self.refrac = np.zeros((pop, N), dtype=np.float32)
        self.spikes = np.zeros((pop, N), dtype=np.float32)
        self.rate   = np.zeros((pop, N), dtype=np.float32)
        self.randomize_all()

    def randomize_all(self):
        self.W_in[:]  = self.rng.normal(0, 1.1, size=self.W_in.shape).astype(np.float32)
        mask = (self.rng.random(size=self.W_rec.shape) < self.sparsity).astype(np.float32)
        self.W_rec[:] = (self.rng.normal(0, 0.45, size=self.W_rec.shape) * mask).astype(np.float32)
        # no self-connections
        for p in range(self.pop):
            np.fill_diagonal(self.W_rec[p], 0.0)
        self.reset_state()

    def randomize_individual(self, idx: int):
        self.W_in[idx]  = self.rng.normal(0, 1.1, size=self.W_in[idx].shape).astype(np.float32)
        mask = (self.rng.random(size=self.W_rec[idx].shape) < self.sparsity).astype(np.float32)
        self.W_rec[idx] = (self.rng.normal(0, 0.45, size=self.W_rec[idx].shape) * mask).astype(np.float32)
        np.fill_diagonal(self.W_rec[idx], 0.0)

    def reset_state(self):
        self.v[:] = 0
        self.refrac[:] = 0
        self.spikes[:] = 0
        self.rate[:] = 0

    def step(self, inputs: np.ndarray, dt: float) -> np.ndarray:
        """inputs: (pop, nIn). Returns motor outputs (pop, nOut) in [0,1]."""
        # Input current: (pop, N) = sum_i inputs[p,i] * W_in[p,i,n]
        I = np.einsum('pi,pin->pn', inputs, self.W_in)
        # Recurrent from previous-step spikes
        I += np.einsum('pn,pnm->pm', self.spikes, self.W_rec)

        alpha = dt / self.tau_v
        active = self.refrac <= 0
        # Integrate membrane potential
        self.v = np.where(active, self.v + (-self.v + I) * alpha, 0.0).astype(np.float32)
        # Refractory countdown
        self.refrac = np.maximum(0.0, self.refrac - dt).astype(np.float32)
        # Detect spikes
        fired = self.v >= self.vThr
        self.spikes = fired.astype(np.float32)
        self.v = np.where(fired, 0.0, self.v).astype(np.float32)
        self.refrac = np.where(fired, self.refractoryDur, self.refrac).astype(np.float32)
        # Low-pass firing rate
        beta = dt / self.tau_r
        emission = self.spikes / max(dt, 1e-4)
        self.rate += ((emission - self.rate) * beta).astype(np.float32)
        # Motor output = normalized rate of first nOut neurons
        return np.minimum(1.0, self.rate[:, :self.nOut] / 180.0).astype(np.float32)

    # ---- GA operations ----
    def clone_from_sorted(self, sorted_indices: np.ndarray, cfg: dict) -> "LIFPopulation":
        """Produce the next generation. sorted_indices[0] = best, etc."""
        new = LIFPopulation(self.pop, self.nIn, self.N, self.nOut, self.sparsity, self.rng)
        # Elites: copy top K unchanged
        elitism = cfg["elitism"]
        for i in range(elitism):
            src = sorted_indices[i]
            new.W_in[i]  = self.W_in[src]
            new.W_rec[i] = self.W_rec[src]
        # Rest: tournament crossover + mutation
        k = cfg["tournament_k"]
        mut_rate = cfg["mut_rate"]
        mut_s    = cfg["mut_strength"]
        for i in range(elitism, self.pop):
            a = self._tournament(sorted_indices, k)
            b = self._tournament(sorted_indices, k)
            self._crossover_into(new, i, a, b)
            self._mutate_inplace(new, i, mut_rate, mut_s)
        new.reset_state()
        return new

    def _tournament(self, sorted_indices: np.ndarray, k: int) -> int:
        # sorted_indices is ordered best-first. Pick k random ranks,
        # return the population index at the winning (lowest) rank.
        ranks = self.rng.integers(0, len(sorted_indices), size=k)
        return int(sorted_indices[int(ranks.min())])

    def _crossover_into(self, dst: "LIFPopulation", di: int, ai: int, bi: int):
        mask_in  = self.rng.random(self.W_in[ai].shape)  < 0.5
        dst.W_in[di]  = np.where(mask_in,  self.W_in[ai],  self.W_in[bi])
        mask_rec = self.rng.random(self.W_rec[ai].shape) < 0.5
        dst.W_rec[di] = np.where(mask_rec, self.W_rec[ai], self.W_rec[bi])
        np.fill_diagonal(dst.W_rec[di], 0.0)

    def _mutate_inplace(self, dst: "LIFPopulation", di: int,
                        rate: float, strength: float):
        # W_in: gaussian drift
        m = self.rng.random(dst.W_in[di].shape) < rate
        dst.W_in[di] += (m * self.rng.normal(0, strength, size=dst.W_in[di].shape)).astype(np.float32)
        # W_rec: grow / perturb / prune
        rec = dst.W_rec[di]
        m = self.rng.random(rec.shape) < rate
        zero_mask = (rec == 0)
        # Grow: where mask & zero & grow-prob
        grow = m & zero_mask & (self.rng.random(rec.shape) < 0.25)
        rec += (grow * self.rng.normal(0, strength * 0.5, size=rec.shape)).astype(np.float32)
        # Drift: where mask & nonzero
        drift = m & (~zero_mask)
        rec += (drift * self.rng.normal(0, strength, size=rec.shape)).astype(np.float32)
        # Prune: small chance
        prune = drift & (self.rng.random(rec.shape) < 0.02)
        rec[prune] = 0.0
        np.fill_diagonal(rec, 0.0)

    def total_synapses(self) -> int:
        """Count active synapses for the first individual (leader-diagnostic)."""
        nonzero = int(np.count_nonzero(self.W_rec[0]))
        return int(self.W_in[0].size + nonzero)

    def mean_rate(self) -> float:
        return float(self.rate.mean())

    # ---- Serialization ----
    def to_individual_json(self, idx: int, meta: dict) -> str:
        payload = {
            "type": "flykitchen-brain",
            "version": 1,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "source": "python/mujoco",
            "generation": meta.get("generation", 0),
            "fitness": meta.get("fitness", 0),
            "allTimeBest": meta.get("allTimeBest", 0),
            "N": self.N,
            "sparsity": self.sparsity,
            "net": {
                "nIn": self.nIn, "N": self.N, "nOut": self.nOut,
                "sparsity": self.sparsity,
                "W_in":  self.W_in[idx].flatten().tolist(),
                "W_rec": self.W_rec[idx].flatten().tolist(),
            },
        }
        return json.dumps(payload)

    def load_individual_json(self, idx: int, data: dict):
        """Overwrite individual idx from a flykitchen-brain JSON payload."""
        net = data["net"]
        W_in = np.asarray(net["W_in"], dtype=np.float32).reshape(self.W_in[idx].shape)
        W_rec = np.asarray(net["W_rec"], dtype=np.float32).reshape(self.W_rec[idx].shape)
        self.W_in[idx]  = W_in
        self.W_rec[idx] = W_rec
        np.fill_diagonal(self.W_rec[idx], 0.0)


# =========================================================================
# MuJoCo Kitchen XML
# =========================================================================

def build_kitchen_xml(n_flies: int) -> str:
    """Return an MJCF XML string for the kitchen scene with n_flies free bodies.

    Collision plan: all static furniture contype=1 conaffinity=1. Flies contype=2
    conaffinity=1 — they collide with the world but not each other. Apple has
    contype=0 conaffinity=0 (purely visual), and geom group=3 so raycasts that
    filter to group 0 ignore it.
    """
    fly_bodies = ""
    for i in range(n_flies):
        angle = 2.0 * np.pi * i / n_flies
        r = 0.8
        x = r * np.cos(angle)
        y = r * np.sin(angle)
        z = 1.5
        fly_bodies += (
            f'    <body name="fly{i}" pos="{x:.3f} {y:.3f} {z:.3f}">\n'
            f'      <joint type="free" damping="{CFG["joint_damping"]:.3f}"/>\n'
            f'      <geom type="sphere" size="{CFG["fly_radius"]:.4f}" '
            f'mass="{CFG["fly_mass"]:.4f}" contype="2" conaffinity="1" '
            f'friction="{CFG["fly_friction"]:.3f} 0.001 0.0001" '
            f'rgba="0.48 0.34 0.30 1"/>\n'
            f'    </body>\n'
        )

    return f"""<?xml version="1.0"?>
<mujoco model="flykitchen">
  <option timestep="{CFG['timestep']:.4f}" gravity="0 0 -{CFG['gravity']:.3f}"
          integrator="RK4" iterations="20" solver="Newton"/>
  <default>
    <geom contype="1" conaffinity="1" condim="3" friction="0.6 0.005 0.001"/>
  </default>
  <worldbody>
    <light name="sun" pos="0 0 3" dir="0 0 -1" castshadow="true"/>
    <!-- floor -->
    <geom name="floor" type="plane" size="4 4 0.1" rgba="0.11 0.13 0.21 1"/>
    <!-- walls (thick) -->
    <geom name="wall_back"  type="box" size="4 0.25 1.25" pos="0 -2 1.25" rgba="0.17 0.14 0.12 1"/>
    <geom name="wall_front" type="box" size="4 0.25 1.25" pos="0  2 1.25" rgba="0.17 0.14 0.12 1"/>
    <geom name="wall_left"  type="box" size="0.25 2 1.25" pos="-2 0 1.25" rgba="0.17 0.14 0.12 1"/>
    <geom name="wall_right" type="box" size="0.25 2 1.25" pos=" 2 0 1.25" rgba="0.17 0.14 0.12 1"/>
    <!-- ceiling -->
    <geom name="ceiling" type="box" size="4 4 0.15" pos="0 0 2.5" rgba="0.05 0.05 0.1 1"/>
    <!-- counter (base under stove) -->
    <geom name="counter" type="box" size="0.5 1.4 0.45" pos="-1.5 -0.6 0.45" rgba="0.22 0.2 0.17 1"/>
    <!-- stovetop -->
    <geom name="stovetop" type="box" size="0.3 0.3 0.02" pos="-1.5 -0.5 0.92" rgba="0.04 0.04 0.05 1"/>
    <!-- lit burner visual (contype 0 — it's a marker, physics handled via heat math) -->
    <geom name="burner" type="cylinder" size="0.09 0.01" pos="-1.5 -0.5 0.96"
          contype="0" conaffinity="0" group="2" rgba="1.0 0.25 0.08 1"/>
    <!-- table top -->
    <geom name="table_top" type="cylinder" size="0.55 0.02" pos="0.3 0.4 0.75" rgba="0.35 0.23 0.13 1"/>
    <!-- table legs -->
    <geom name="leg1" type="cylinder" size="0.035 0.36" pos="0.65 0.75 0.37" rgba="0.22 0.14 0.08 1"/>
    <geom name="leg2" type="cylinder" size="0.035 0.36" pos="-0.05 0.75 0.37" rgba="0.22 0.14 0.08 1"/>
    <geom name="leg3" type="cylinder" size="0.035 0.36" pos="0.65 0.05 0.37" rgba="0.22 0.14 0.08 1"/>
    <geom name="leg4" type="cylinder" size="0.035 0.36" pos="-0.05 0.05 0.37" rgba="0.22 0.14 0.08 1"/>
    <!-- apple (visual only; NOT in physics or line-of-sight raycasts) -->
    <geom name="apple" type="sphere" size="0.04" pos="{APPLE_POS[0]} {APPLE_POS[1]} {APPLE_POS[2]}"
          contype="0" conaffinity="0" group="3" rgba="0.9 0.23 0.12 1"/>
    <!-- trash bin -->
    <geom name="trash" type="cylinder" size="0.15 0.25" pos="{TRASH_POS[0]} {TRASH_POS[1]} {TRASH_POS[2]}"
          rgba="0.13 0.13 0.15 1"/>
{fly_bodies}  </worldbody>
</mujoco>
"""


# =========================================================================
# Trainer — owns state, runs training loop
# =========================================================================

@dataclass
class GenSummary:
    gen: int
    best: float
    mean: float
    std: float
    all_time_best: float
    bites: int
    trash: int
    burn: int
    mean_surv: float


class Trainer:
    def __init__(self):
        self.cfg = dict(CFG)
        self.rng = np.random.default_rng()
        self.generation = 0
        self.trial_time = 0.0
        self.phase = 0.0
        self.running = False
        self.all_time_best = 0.0
        self.history: list[GenSummary] = []
        self.sim_fps = 0.0
        self.pending_events: list[dict] = []

        self.lif: LIFPopulation = LIFPopulation(
            self.cfg["pop"], self.cfg["nIn"], self.cfg["N"],
            self.cfg["nOut"], self.cfg["sparsity"], self.rng,
        )
        self.build_world()
        self.reset_trial()

    def build_world(self):
        xml = build_kitchen_xml(self.cfg["pop"])
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data  = mujoco.MjData(self.model)
        self.fly_body_ids = np.array(
            [self.model.body(f"fly{i}").id for i in range(self.cfg["pop"])],
            dtype=np.int32,
        )
        # qpos layout per freejoint: 7 scalars (x,y,z, qw,qx,qy,qz)
        self.fly_qpos_adr = np.array([
            self.model.jnt_qposadr[self.model.body_jntadr[bid]]
            for bid in self.fly_body_ids
        ], dtype=np.int32)
        # qvel layout per freejoint: 6 scalars (vx,vy,vz, wx,wy,wz)
        self.fly_qvel_adr = np.array([
            self.model.jnt_dofadr[self.model.body_jntadr[bid]]
            for bid in self.fly_body_ids
        ], dtype=np.int32)

    def reset_trial(self):
        pop = self.cfg["pop"]
        self.trial_time = 0.0
        self.phase = 0.0
        self.energy        = np.ones(pop,  dtype=np.float32)
        self.bites         = np.zeros(pop, dtype=np.int32)
        self.trash_hits    = np.zeros(pop, dtype=np.int32)
        self.burn_exposure = np.zeros(pop, dtype=np.float32)
        self.warm_time     = np.zeros(pop, dtype=np.float32)
        self.alive         = np.ones(pop,  dtype=bool)
        self.death_reason  = [""] * pop
        self.death_time    = np.full(pop, -1.0, dtype=np.float32)
        self.last_bite_t   = np.full(pop, -999.0, dtype=np.float32)
        self.last_trash_t  = np.full(pop, -999.0, dtype=np.float32)
        self.min_dist_apple = np.full(pop, np.inf, dtype=np.float32)
        self.min_dist_trash = np.full(pop, np.inf, dtype=np.float32)
        self.min_dist_stove = np.full(pop, np.inf, dtype=np.float32)
        self.spawn_pos     = np.zeros((pop, 3), dtype=np.float32)
        self.max_dist_from_spawn = np.zeros(pop, dtype=np.float32)
        self.stuck_time    = np.zeros(pop, dtype=np.float32)

        # Reset MjData
        mujoco.mj_resetData(self.model, self.data)
        # Random spawn around room
        for i in range(pop):
            angle = 2 * np.pi * i / pop + self.rng.uniform(-0.15, 0.15)
            r = 0.6 + self.rng.uniform(0, 0.6)
            x = r * np.cos(angle)
            y = r * np.sin(angle)
            z = 1.4 + self.rng.uniform(0, 0.4)
            adr = int(self.fly_qpos_adr[i])
            self.data.qpos[adr:adr+3]   = [x, y, z]
            self.data.qpos[adr+3:adr+7] = [1, 0, 0, 0]  # quaternion (identity)
            vadr = int(self.fly_qvel_adr[i])
            self.data.qvel[vadr:vadr+6] = 0.0
            self.spawn_pos[i] = [x, y, z]
        mujoco.mj_forward(self.model, self.data)
        self.lif.reset_state()

    # ----- sensing + acting, vectorized -----
    def sense(self) -> np.ndarray:
        """Build (pop, nIn) input tensor for the LIF population."""
        pop = self.cfg["pop"]
        inputs = np.zeros((pop, self.cfg["nIn"]), dtype=np.float32)

        # fly positions and velocities
        pos = np.stack([self.data.qpos[adr:adr+3] for adr in self.fly_qpos_adr]).astype(np.float32)
        vel = np.stack([self.data.qvel[adr:adr+3] for adr in self.fly_qvel_adr]).astype(np.float32)

        def grad_and_intensity(target, scale=1.0):
            d = target[None, :] - pos
            dist = np.linalg.norm(d, axis=1) + 1e-5
            dir_ = d / dist[:, None]
            intens = scale / (1.0 + dist * dist)
            return dir_, dist, intens

        # apple
        ad, adist, aint = grad_and_intensity(APPLE_POS)
        inputs[:, 0:3] = np.clip(ad, -1, 1)
        inputs[:, 3]   = np.clip(aint, 0, 1)
        # trash (scaled by freshness)
        td, tdist, tint = grad_and_intensity(TRASH_POS,
                                              scale=self.cfg["trash_freshness"] / 3.0)
        inputs[:, 4:7] = np.clip(td, -1, 1)
        inputs[:, 7]   = np.clip(tint, 0, 1)
        # stove (0 when off)
        sd, sdist, sint = grad_and_intensity(STOVE_POS,
                                              scale=(1.0 if self.cfg["stove_on"] else 0.0))
        inputs[:, 8:11] = np.clip(sd, -1, 1)
        inputs[:, 11]   = np.clip(sint, 0, 1)
        # velocity
        inputs[:, 12:15] = np.clip(vel / 3.0, -1, 1)
        # altitude (Z in MuJoCo)
        inputs[:, 15] = np.clip(pos[:, 2] / 2.5, 0, 1)
        # grounded flag (heuristic: low speed + low z OR low speed + contact)
        speed = np.linalg.norm(vel, axis=1)
        # cheap grounded: slow + close-to-floor OR close to table top
        grounded = (speed < 0.15) & ((pos[:, 2] < 0.05) | (np.abs(pos[:, 2] - 0.77) < 0.04))
        inputs[:, 16] = grounded.astype(np.float32)
        # energy
        inputs[:, 17] = np.clip(self.energy, 0, 1)
        # phase
        inputs[:, 18] = np.sin(self.phase)
        inputs[:, 19] = np.cos(self.phase)

        # stash for evaluate_step
        self._last_pos = pos
        self._last_vel = vel
        self._last_apple_dist = adist
        self._last_trash_dist = tdist
        self._last_stove_dist = sdist
        return inputs

    def act(self, outputs: np.ndarray):
        """outputs: (pop, nOut=3) in [0,1]. Read each neuron as a bipolar axis force:
        center at 0.5 → [-T, T]. Persistent per-axis directional bias comes from the
        random-init firing rates (a neuron biased above/below ~90 Hz pushes +/- on its
        axis), instead of ±pairs cancelling. See the CFG 'brain' note."""
        T = self.cfg["thrust"]
        bip = (outputs - 0.5) * 2.0          # [0,1] → [-1,1]
        fx = bip[:, 0] * T
        fy = bip[:, 1] * T
        fz = bip[:, 2] * T
        # Kill forces on dead flies
        mask = self.alive.astype(np.float32)
        fx *= mask; fy *= mask; fz *= mask
        # Apply to xfrc (external force) on each fly body
        for i, bid in enumerate(self.fly_body_ids):
            self.data.xfrc_applied[bid, 0] = fx[i]
            self.data.xfrc_applied[bid, 1] = fy[i]
            self.data.xfrc_applied[bid, 2] = fz[i]

    def evaluate_step(self, dt: float):
        self.phase += dt * 4.0
        inputs = self.sense()
        outputs = self.lif.step(inputs, dt)
        self.act(outputs)

        # energy / food / stove processing
        self.energy -= self.cfg["energy_drain"] * dt

        # apple bite — require line of sight (height check suffices given table geometry)
        apple_height_ok = self._last_pos[:, 2] >= APPLE_POS[2] - 0.05
        close_to_apple = self._last_apple_dist < self.cfg["bite_radius"]
        biting = self.alive & close_to_apple & apple_height_ok
        if biting.any():
            self.energy[biting] = np.minimum(1.0, self.energy[biting] + 0.6 * dt)
            can_count = biting & (self.trial_time - self.last_bite_t > 0.5)
            self.bites[can_count] += 1
            self.last_bite_t[can_count] = self.trial_time

        # trash visit — require above-rim
        at_rim = self._last_pos[:, 2] > TRASH_POS[2] - 0.05
        close_to_trash = self._last_trash_dist < self.cfg["trash_radius"]
        trash_visit = self.alive & close_to_trash & at_rim
        if trash_visit.any():
            richness = 0.2 + self.cfg["trash_freshness"] * 0.25
            self.energy[trash_visit] = np.minimum(1.0, self.energy[trash_visit] + richness * dt)
            can_count = trash_visit & (self.trial_time - self.last_trash_t > 0.5)
            self.trash_hits[can_count] += 1
            self.last_trash_t[can_count] = self.trial_time

        # stove zones
        if self.cfg["stove_on"]:
            in_lethal = self.alive & (self._last_stove_dist < self.cfg["stove_lethal_r"])
            self.burn_exposure[in_lethal] += dt
            burned = self.alive & (self.burn_exposure >= self.cfg["stove_burn_time"])
            self._kill_batch(burned, "burned")

            in_warm = (self.alive & (~in_lethal) &
                       (self._last_stove_dist < self.cfg["stove_warm_outer"]))
            self.energy[in_warm] = np.minimum(1.0, self.energy[in_warm] + self.cfg["warm_rate"] * dt)
            self.warm_time[in_warm] += dt
            cooling = self.alive & (~in_lethal)
            self.burn_exposure[cooling] = np.maximum(0.0, self.burn_exposure[cooling] - dt * 0.5)

        # starvation
        starved = self.alive & (self.energy <= 0)
        self._kill_batch(starved, "starved")

        # out-of-world (shouldn't happen with MuJoCo CCD, but safety)
        lost = self.alive & ((self._last_pos[:, 2] < -1) |
                             (np.abs(self._last_pos[:, 0]) > 5) |
                             (np.abs(self._last_pos[:, 1]) > 5))
        self._kill_batch(lost, "lost")

        # track closest approach to each stimulus (used for fitness proximity bonuses)
        self.min_dist_apple = np.minimum(self.min_dist_apple, self._last_apple_dist)
        self.min_dist_trash = np.minimum(self.min_dist_trash, self._last_trash_dist)
        self.min_dist_stove = np.minimum(self.min_dist_stove, self._last_stove_dist)

        # track max distance from spawn (exploration)
        dist_from_spawn = np.linalg.norm(self._last_pos - self.spawn_pos, axis=1)
        self.max_dist_from_spawn = np.maximum(self.max_dist_from_spawn, dist_from_spawn)

        # stuck detection — kill flies that have been near-stationary for too long,
        # but grant a grace period at the start so fresh flies don't get killed while
        # their random initial output drifts them slowly.
        speed = np.linalg.norm(self._last_vel, axis=1)
        is_slow = speed < self.cfg["stuck_speed"]
        self.stuck_time = np.where(is_slow, self.stuck_time + dt, 0.0)
        if self.trial_time > self.cfg["stuck_grace"]:
            stuck = self.alive & (self.stuck_time > self.cfg["stuck_time"])
            self._kill_batch(stuck, "stuck")

    def _kill_batch(self, mask: np.ndarray, reason: str):
        if not mask.any():
            return
        for idx in np.where(mask)[0]:
            self.alive[idx] = False
            self.death_reason[idx] = reason
            self.death_time[idx] = self.trial_time

    def finalize_generation(self) -> GenSummary:
        pop = self.cfg["pop"]
        fitness = np.zeros(pop, dtype=np.float32)
        for i in range(pop):
            survivalT = (self.cfg["trial_sec"] if self.alive[i]
                         else (self.death_time[i] if self.death_time[i] > 0 else 0.0))
            burned_penalty = -2.0 if self.death_reason[i] == "burned" else 0.0
            stuck_penalty  = -1.0 if self.death_reason[i] == "stuck"  else 0.0
            # proximity bonuses — nonlinear (squared) so the gradient sharpens as the fly gets close.
            # this is the key shaping that makes evolution able to find food/warmth from random init.
            apple_prox = max(0.0, 1.5 - float(self.min_dist_apple[i])) ** 2 * 0.8
            trash_prox = max(0.0, 1.5 - float(self.min_dist_trash[i])) ** 2 * 0.7
            stove_prox = max(0.0, 1.0 - float(self.min_dist_stove[i])) ** 2 * 0.5
            mobility   = float(self.max_dist_from_spawn[i]) * 1.0
            warmth     = self.warm_time[i] * 0.5
            fitness[i] = (survivalT
                          + self.bites[i] * 2.5
                          + self.trash_hits[i] * 2.0
                          + warmth
                          + apple_prox
                          + trash_prox
                          + stove_prox
                          + mobility
                          + burned_penalty
                          + stuck_penalty)
        order = np.argsort(-fitness)
        best = float(fitness[order[0]])
        mean = float(fitness.mean())
        std  = float(fitness.std())
        if best > self.all_time_best:
            self.all_time_best = best

        total_bites = int(self.bites.sum())
        total_trash = int(self.trash_hits.sum())
        total_burn  = int(sum(1 for r in self.death_reason if r == "burned"))
        mean_surv = float(np.mean([
            self.cfg["trial_sec"] if self.alive[i]
            else (self.death_time[i] if self.death_time[i] > 0 else 0.0)
            for i in range(pop)
        ]))
        summary = GenSummary(
            gen=self.generation, best=best, mean=mean, std=std,
            all_time_best=self.all_time_best,
            bites=total_bites, trash=total_trash, burn=total_burn,
            mean_surv=mean_surv,
        )
        self.history.append(summary)
        if len(self.history) > 240:
            self.history = self.history[-240:]

        # Breed next generation
        new_pop = self.lif.clone_from_sorted(order, self.cfg)
        self.lif = new_pop
        self.generation += 1
        self.reset_trial()
        return summary

    def get_leader_idx(self) -> int:
        if not self.alive.any():
            return 0
        # rank alive flies by (bites, -apple_dist)
        scores = (self.bites.astype(np.float32) * 10.0
                  + self.trash_hits.astype(np.float32) * 7.0
                  + self.energy * 3.0)
        scores = np.where(self.alive, scores, -np.inf)
        return int(np.argmax(scores))

    # ----- Runtime control -----
    def run(self):   self.running = True
    def pause(self): self.running = False
    def reset_all(self):
        self.generation = 0
        self.all_time_best = 0.0
        self.history.clear()
        self.lif = LIFPopulation(
            self.cfg["pop"], self.cfg["nIn"], self.cfg["N"],
            self.cfg["nOut"], self.cfg["sparsity"], self.rng,
        )
        self.build_world()
        self.reset_trial()


# =========================================================================
# WebSocket server
# =========================================================================

# shared state for cross-thread comms
command_q: "queue.Queue[dict]" = queue.Queue()
broadcast_payload: dict = {}
broadcast_lock = threading.Lock()
trainer_lock = threading.Lock()
shutdown = threading.Event()


def serialize_state(trainer: Trainer) -> dict:
    with trainer_lock:
        pos = trainer._last_pos if hasattr(trainer, "_last_pos") else np.zeros((trainer.cfg["pop"], 3))
        vel = trainer._last_vel if hasattr(trainer, "_last_vel") else np.zeros((trainer.cfg["pop"], 3))
        leader = trainer.get_leader_idx()
        flies = []
        for i in range(trainer.cfg["pop"]):
            flies.append([
                float(pos[i, 0]), float(pos[i, 1]), float(pos[i, 2]),
                float(vel[i, 0]), float(vel[i, 1]), float(vel[i, 2]),
                bool(trainer.alive[i]),
                float(trainer.energy[i]),
                bool(i == leader),
            ])
        last_gen = trainer.history[-1] if trainer.history else None
        events = list(trainer.pending_events)
        trainer.pending_events.clear()
        return {
            "t": "state",
            "gen": trainer.generation,
            "trial": float(trainer.trial_time),
            "trial_sec": trainer.cfg["trial_sec"],
            "alive": int(trainer.alive.sum()),
            "pop": trainer.cfg["pop"],
            "all_time_best": float(trainer.all_time_best),
            "sim_fps": float(trainer.sim_fps),
            "running": trainer.running,
            "flies": flies,
            "leader_idx": leader,
            "leader_bites": int(trainer.bites[leader]),
            "leader_trash": int(trainer.trash_hits[leader]),
            "leader_burn": float(trainer.burn_exposure[leader]),
            "leader_energy": float(trainer.energy[leader]),
            "spikes": trainer.lif.spikes[leader].astype(int).tolist(),
            "mean_rate": trainer.lif.mean_rate(),
            "N": trainer.lif.N,
            "nOut": trainer.lif.nOut,
            "nIn": trainer.lif.nIn,
            "synapses": trainer.lif.total_synapses(),
            "last_gen": (
                None if not last_gen else {
                    "gen": last_gen.gen,
                    "best": last_gen.best,
                    "mean": last_gen.mean,
                    "bites": last_gen.bites,
                    "trash": last_gen.trash,
                    "burn": last_gen.burn,
                    "mean_surv": last_gen.mean_surv,
                }
            ),
            "history": [
                {"gen": h.gen, "best": h.best, "mean": h.mean}
                for h in trainer.history[-60:]
            ],
            "events": events,
            "cfg_snap": {
                "gravity": trainer.cfg["gravity"],
                "sim_speed": trainer.cfg["sim_speed"],
                "trial_sec": trainer.cfg["trial_sec"],
                "mut_rate": trainer.cfg["mut_rate"],
                "mut_strength": trainer.cfg["mut_strength"],
                "pop": trainer.cfg["pop"],
                "stove_on": trainer.cfg["stove_on"],
                "trash_freshness": trainer.cfg["trash_freshness"],
                "N": trainer.lif.N,
            },
        }


async def ws_handler(websocket):
    print(f"[ws] client connected")
    try:
        async def sender():
            while not shutdown.is_set():
                with broadcast_lock:
                    data = dict(broadcast_payload)
                if data:
                    await websocket.send(json.dumps(data))
                await asyncio.sleep(1.0 / 30.0)

        async def receiver():
            async for msg in websocket:
                try:
                    cmd = json.loads(msg)
                    command_q.put(cmd)
                except Exception as e:
                    print(f"[ws] bad msg: {e}")

        await asyncio.gather(sender(), receiver())
    except websockets.exceptions.ConnectionClosed:
        pass
    finally:
        print(f"[ws] client disconnected")


# =========================================================================
# Training thread
# =========================================================================

def training_thread(trainer: Trainer):
    target_dt = trainer.cfg["timestep"]
    last_wall = time.time()
    accumulator = 0.0
    fps_window = []

    while not shutdown.is_set():
        # Handle commands
        while True:
            try:
                cmd = command_q.get_nowait()
            except queue.Empty:
                break
            apply_command(trainer, cmd)

        if not trainer.running:
            # Still broadcast state so viewer shows kitchen paused
            with broadcast_lock:
                broadcast_payload.clear()
                broadcast_payload.update(serialize_state(trainer))
            time.sleep(0.03)
            last_wall = time.time()
            continue

        now = time.time()
        delta_real = now - last_wall
        last_wall = now
        # Advance sim by delta_real * sim_speed, stepping target_dt each step
        accumulator += delta_real * trainer.cfg["sim_speed"]
        steps = 0
        t_inner = time.time()
        while accumulator >= target_dt and steps < 200:
            with trainer_lock:
                trainer.evaluate_step(target_dt)
                mujoco.mj_step(trainer.model, trainer.data)
                trainer.trial_time += target_dt
                accumulator -= target_dt
                # end-of-trial triggers
                if trainer.trial_time >= trainer.cfg["trial_sec"]:
                    summary = trainer.finalize_generation()
                    print(f"[gen {summary.gen-1}] best={summary.best:.2f} "
                          f"mean={summary.mean:.2f} allTime={summary.all_time_best:.2f} "
                          f"bites={summary.bites} trash={summary.trash} burn={summary.burn}")
                    accumulator = 0.0
                    break
                if not trainer.alive.any():
                    summary = trainer.finalize_generation()
                    print(f"[gen {summary.gen-1}] (all dead) best={summary.best:.2f} "
                          f"mean={summary.mean:.2f} allTime={summary.all_time_best:.2f} "
                          f"burn={summary.burn}")
                    accumulator = 0.0
                    break
            steps += 1

        # Sim FPS tracker
        if steps > 0:
            inner_elapsed = time.time() - t_inner
            fps = steps / max(inner_elapsed, 1e-4)
            fps_window.append(fps)
            if len(fps_window) > 30:
                fps_window.pop(0)
            trainer.sim_fps = float(np.mean(fps_window))

        with broadcast_lock:
            broadcast_payload.clear()
            broadcast_payload.update(serialize_state(trainer))

        # Don't starve other threads
        time.sleep(0.001)


def apply_command(trainer: Trainer, cmd: dict):
    op = cmd.get("op") or cmd.get("t")
    if op == "run":
        trainer.run()
        print("[cmd] run")
    elif op == "pause":
        trainer.pause()
        print("[cmd] pause")
    elif op == "reset":
        with trainer_lock:
            trainer.reset_all()
        print("[cmd] reset")
    elif op == "step":
        with trainer_lock:
            trainer.finalize_generation()
        print("[cmd] step (force-finalize gen)")
    elif op == "param":
        key = cmd.get("key")
        val = cmd.get("value")
        if key in trainer.cfg:
            # simple numeric/bool cast
            if isinstance(trainer.cfg[key], bool):
                trainer.cfg[key] = bool(val)
            elif isinstance(trainer.cfg[key], int):
                trainer.cfg[key] = int(val)
            else:
                trainer.cfg[key] = float(val)
            # Some changes need re-build
            if key in ("pop",):
                with trainer_lock:
                    trainer.reset_all()
            elif key == "gravity":
                trainer.model.opt.gravity[:] = np.array([0, 0, -trainer.cfg["gravity"]])
            print(f"[cmd] param {key}={val}")
    elif op == "export":
        try:
            leader = trainer.get_leader_idx()
            meta = {
                "generation": trainer.generation,
                "fitness": trainer.history[-1].best if trainer.history else 0,
                "allTimeBest": trainer.all_time_best,
            }
            payload = trainer.lif.to_individual_json(leader, meta)
            name = (f"flykitchen-brain-N{trainer.lif.N}-"
                    f"gen{trainer.generation}-fit{trainer.all_time_best:.1f}.json")
            path = pathlib.Path(__file__).parent / "tests" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(payload)
            size_kb = len(payload) / 1024
            msg = f"exported {name} ({size_kb:.1f} KB)"
            print(f"[cmd] {msg}")
            trainer.pending_events.append({"kind": "export_ok", "msg": msg})
        except Exception as e:
            err = f"export failed: {e}"
            print(f"[cmd] {err}")
            trainer.pending_events.append({"kind": "export_err", "msg": err})


# =========================================================================
# main
# =========================================================================

async def main():
    trainer = Trainer()
    print(f"[init] pop={trainer.cfg['pop']} N={trainer.cfg['N']} "
          f"timestep={trainer.cfg['timestep']} trial={trainer.cfg['trial_sec']}")

    t = threading.Thread(target=training_thread, args=(trainer,), daemon=True)
    t.start()

    print(f"[ws] starting server on ws://{WS_HOST}:{WS_PORT}")
    print(f"[viewer] open fly-kitchen-live.html in a browser")
    async with websockets.serve(ws_handler, WS_HOST, WS_PORT):
        try:
            await asyncio.Future()  # run forever
        except (asyncio.CancelledError, KeyboardInterrupt):
            pass

    shutdown.set()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        shutdown.set()
        print("\n[exit] shutting down")
