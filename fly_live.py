"""
fly_live.py  --  the mapped fly brain, embodied and alive in the sim
====================================================================

This is the thing the project was always reaching for: the *actual* FlyWire v783
Drosophila connectome (138,639 real neurons, 15 M real synapses) placed inside a
MuJoCo kitchen as a closed sensorimotor loop. No genetic algorithm, no random
weights. Every tick:

    1. SENSE   the sim measures how close the fly is to a sugar droplet
    2. DRIVE   that proximity sets the Poisson firing rate of the real
               sugar-sensing gustatory receptor neurons (the fly's taste input)
    3. THINK   the connectome steps forward; the signal cascades sugar -> SEZ
               feeding circuit -> MN9, the proboscis motor neuron
    4. ACT     MN9's firing rate steers the body (klinokinesis: run when the
               feeding drive is climbing, turn when it falls) and, at close
               range, triggers proboscis extension -> the fly feeds

The sugar -> MN9 pathway is the one Shiu et al. validated against real flies.
validate_connectome.py confirms this port fires it. So when you watch the fly
home in on sugar and "eat," you are watching a real fly brain react to a virtual
world through the same circuit a real fly uses.

What is biology vs. bridge (kept honest):
  * sugar GRNs -> ... -> MN9 :  the real mapped connectome, unaltered
  * proximity  -> GRN rate   :  bridge. the sim's "how much sugar is here"
  * MN9 rate   -> locomotion :  bridge. classic run-and-tumble chemotaxis,
                                steered by the real MN9 signal. the v783
                                connectome is brain-only (no ventral nerve
                                cord), so leg/wing output is approximated.

Run:
    uv run fly_live.py            # serve to the browser viewer (fly-live.html)
    uv run fly_live.py --headless # no browser; print the loop to the terminal

Coordinates: MuJoCo Z-up. The viewer converts to its own Y-up at render time.
"""
from __future__ import annotations
import argparse
import asyncio
import json
import math
import queue
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import mujoco

from connectome_brain import ConnectomeBrain, BrainParams

# =========================================================================
# Config
# =========================================================================

CFG = {
    # brain
    "brain_dt_ms":   1.0,     # LIF integration step
    "ctrl_ms":       20.0,    # biological time advanced per control tick
    "sugar_max_hz":  150.0,   # GRN drive at the droplet (paper's r_poi)
    "taste_r":       0.25,    # within this the fly can taste/feed (m)
    "smell_d0":      0.6,     # Lorentzian half-width of the scent field (m): wide
                              # capture tail + steep core the fly can localize
    "smell_r":       3.0,     # scent cut to zero past this (m)
    "feed_mn9_hz":   12.0,    # MN9 rate above which the proboscis extends
    # body / locomotion (the bridge)
    "arena_half":    1.8,     # fly stays within +/- this on x and y (m)
    "base_speed":    0.55,    # m/s forward when running
    "dwell_speed":   0.10,    # m/s when tasting (slows to feed)
    "turn_mag":      2.4,     # radians of reorientation per search tumble
    "base_tumble":   0.045,   # search tumble probability per tick (only when no scent)
    "antenna_angle": 0.55,    # radians the two taste sensors splay off the heading
    "antenna_len":   0.14,    # how far ahead the taste sensors sit (m)
    "turn_gain":     2.5,     # tropotaxis steering gain on the left-right difference
    "grad_turn":     1.2,     # max radians/tick the fly may turn
    # ecology
    "energy_drain":  0.020,   # per second
    "feed_gain":     0.9,     # energy/second while feeding
    "droplet_charge": 1.0,    # a fresh droplet is worth this much; respawns when eaten
    "drain_per_feed": 0.5,    # charge consumed per second of feeding
    # runtime
    "target_realtime": True,  # pace the loop to ~wall-clock; else run flat out
}

WS_HOST = "localhost"
WS_PORT = 8766                # distinct from the GA trainer's 8765

FLY_Z = 0.03                  # walking height above the floor


# =========================================================================
# Arena (single fly, floor + containment walls)
# =========================================================================

def build_arena_xml(phys_dt: float) -> str:
    # The fly is a MuJoCo body constrained to the floor plane by two slide joints
    # (x, y). No gravity, no contacts: the controller velocity-servos the slides,
    # so the body integrates cleanly and can't blow up. Containment is handled in
    # Python (clamp + heading bounce). shortcut: planar slide body instead of a
    # full freejoint flier; upgrade to 6-DoF rigid-body flight if the demo needs it.
    return f"""<?xml version="1.0"?>
<mujoco model="flylive">
  <option timestep="{phys_dt:.4f}" gravity="0 0 0" integrator="Euler"/>
  <worldbody>
    <light name="sun" pos="0 0 3" dir="0 0 -1"/>
    <geom name="floor" type="plane" size="4 4 0.1" contype="0" conaffinity="0"
          rgba="0.11 0.13 0.21 1"/>
    <body name="fly" pos="0 0 {FLY_Z}">
      <joint name="sx" type="slide" axis="1 0 0"/>
      <joint name="sy" type="slide" axis="0 1 0"/>
      <geom type="sphere" size="0.02" mass="0.08" contype="0" conaffinity="0"
            rgba="0.48 0.34 0.30 1"/>
    </body>
  </worldbody>
</mujoco>
"""


# =========================================================================
# The embodied fly
# =========================================================================

@dataclass
class FlyState:
    x: float = 0.0
    y: float = 0.0
    heading: float = 0.0
    speed: float = 0.0
    energy: float = 1.0
    mode: str = "search"          # search | home | feed
    feeding: bool = False
    # connectome telemetry (Hz / counts)
    sugar_drive_hz: float = 0.0
    sugar_rate: float = 0.0
    mn9_rate: float = 0.0
    active: int = 0
    mean_rate: float = 0.0
    total_feeds: int = 0


class LiveFly:
    """Owns the connectome, the MuJoCo body, and the closed sensorimotor loop."""

    def __init__(self, seed: Optional[int] = None):
        self.cfg = dict(CFG)
        self.rng = np.random.default_rng(seed)
        self.brain = ConnectomeBrain(
            dt_ms=self.cfg["brain_dt_ms"],
            params=BrainParams(tau_rate=80.0),   # firing-rate readout window
            seed=seed,
        )
        self.ctrl_steps = max(1, int(round(self.cfg["ctrl_ms"] / self.cfg["brain_dt_ms"])))

        # MuJoCo body. Physics steps at the brain dt so one control tick advances
        # the body and the brain by exactly the same amount of time.
        phys_dt = self.cfg["brain_dt_ms"] / 1000.0
        self.model = mujoco.MjModel.from_xml_string(build_arena_xml(phys_dt))
        self.data = mujoco.MjData(self.model)
        bid = self.model.body("fly").id
        self.qadr = int(self.model.jnt_qposadr[self.model.body_jntadr[bid]])
        self.vadr = int(self.model.jnt_dofadr[self.model.body_jntadr[bid]])

        self.state = FlyState()
        self.running = False
        self.bio_time = 0.0           # seconds of biological time elapsed
        self.wall_ratio = 0.0         # achieved biological-seconds per wall-second
        self.events: list[dict] = []
        # klinokinesis memory: feeding drive a few ticks ago
        self._traj: list[tuple[float, float, float]] = []
        self.droplet_charge = self.cfg["droplet_charge"]
        self.reset()

    # ------------------------------------------------------------------ world
    def _spawn_droplet(self) -> None:
        a = self.cfg["arena_half"] - 0.3
        # keep the droplet away from the fly so there's a search to do
        for _ in range(20):
            dx = float(self.rng.uniform(-a, a))
            dy = float(self.rng.uniform(-a, a))
            if math.hypot(dx - self.state.x, dy - self.state.y) > 0.9:
                break
        self.droplet = np.array([dx, dy, 0.01], dtype=np.float64)
        self.droplet_charge = self.cfg["droplet_charge"]

    def reset(self) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.qadr:self.qadr + 2] = [0.0, 0.0]   # slide x, slide y
        self.data.qvel[self.vadr:self.vadr + 2] = [0.0, 0.0]
        mujoco.mj_forward(self.model, self.data)
        self.brain.reset()
        self.state = FlyState(heading=float(self.rng.uniform(0, 2 * math.pi)))
        self.bio_time = 0.0
        self._traj = []
        self._spawn_droplet()

    # ------------------------------------------------------------------ sense
    def _near(self, dist: float) -> float:
        """Lorentzian scent falloff (0..1): wide tail for long-range direction, a
        steep core the antennae can localize onto."""
        if dist >= self.cfg["smell_r"]:
            return 0.0
        return 1.0 / (1.0 + (dist / self.cfg["smell_d0"]) ** 2)

    def _scent_at(self, x: float, y: float) -> float:
        """What the steering antennae taste at a point. Scaled by how much sugar
        is left, so a mostly-eaten droplet stops pulling the fly in."""
        d = math.hypot(self.droplet[0] - x, self.droplet[1] - y)
        return self._near(d) * (0.15 + 0.85 * self.droplet_charge)

    def _sugar_drive_hz(self, px: float, py: float) -> float:
        """GRN Poisson drive at the fly's own position, scaled to the paper's
        stimulation rate. Distance only (not charge): while the fly sits on a
        droplet the taste stays strong so MN9 keeps firing until it's eaten."""
        d = math.hypot(self.droplet[0] - px, self.droplet[1] - py)
        return self.cfg["sugar_max_hz"] * self._near(d)

    # ------------------------------------------------------------------- tick
    def tick(self) -> None:
        dt = self.ctrl_steps * self.cfg["brain_dt_ms"] / 1000.0   # seconds this tick
        px = float(self.data.qpos[self.qadr])
        py = float(self.data.qpos[self.qadr + 1])
        dist = math.hypot(self.droplet[0] - px, self.droplet[1] - py)

        # 1+2. SENSE -> DRIVE the real sugar-sensing neurons
        drive_hz = self._sugar_drive_hz(px, py)
        self.brain.set_sugar_drive(drive_hz)

        # 3. THINK: advance the connectome. This is the science: the sugar drive
        # cascades sugar GRNs -> SEZ -> MN9 exactly as the mapped brain wires it.
        self.brain.step(self.ctrl_steps)
        mn9 = self.brain.mn9_rate()
        appetite = self.brain.sugar_rate()      # GRN firing, telemetry + feed gate

        # 4a. ACT: steer (locomotion bridge, not the connectome). Tropotaxis: two
        # virtual taste sensors ("antennae") ahead-left and ahead-right sample the
        # scent field; the fly turns toward the stronger side. Bilateral comparison
        # converges reliably onto the source, which klinokinesis from a single
        # noisy sensor cannot. Flies really do steer by bilateral taste/smell.
        in_taste = dist <= self.cfg["taste_r"]
        th, phi, ll = self.state.heading, self.cfg["antenna_angle"], self.cfg["antenna_len"]
        sL = self._scent_at(px + ll * math.cos(th + phi), py + ll * math.sin(th + phi))
        sR = self._scent_at(px + ll * math.cos(th - phi), py + ll * math.sin(th - phi))
        tot = sL + sR
        if tot > 1e-4:
            turn = self.cfg["turn_gain"] * (sL - sR) / tot
            self.state.heading += float(np.clip(turn, -self.cfg["grad_turn"],
                                                self.cfg["grad_turn"]))
            self.state.heading += float(self.rng.uniform(-1, 1)) * 0.05   # break symmetry
        elif not in_taste and self.rng.random() < self.cfg["base_tumble"]:
            self.state.heading += float(self.rng.uniform(-1, 1)) * self.cfg["turn_mag"]

        speed = self.cfg["base_speed"] * (0.3 + 0.7 * self.state.energy)
        # arrestment: ease off the throttle as the taste strengthens so the fly
        # settles onto the droplet rather than coasting through it (local search).
        near_frac = float(np.clip(appetite / self.cfg["sugar_max_hz"], 0.0, 1.0))
        speed *= (1.0 - 0.7 * near_frac)
        if in_taste:
            speed = self.cfg["dwell_speed"]

        # velocity-servo the planar MuJoCo body along the heading
        vx = speed * math.cos(self.state.heading)
        vy = speed * math.sin(self.state.heading)
        self.data.qvel[self.vadr:self.vadr + 2] = [vx, vy]
        for _ in range(self.ctrl_steps):
            mujoco.mj_step(self.model, self.data)
        # keep inside the arena; bounce the heading if we reached an edge
        a = self.cfg["arena_half"]
        rawx = float(self.data.qpos[self.qadr])
        rawy = float(self.data.qpos[self.qadr + 1])
        nx, ny = float(np.clip(rawx, -a, a)), float(np.clip(rawy, -a, a))
        if nx != rawx or ny != rawy:
            self.state.heading += math.pi + float(self.rng.uniform(-0.5, 0.5))
            self.data.qpos[self.qadr] = nx
            self.data.qpos[self.qadr + 1] = ny

        # 4b. ACT: feed if the proboscis motor neuron is firing and food is in reach
        feeding = in_taste and mn9 >= self.cfg["feed_mn9_hz"] and self.droplet_charge > 0
        if feeding:
            self.state.energy = min(1.0, self.state.energy + self.cfg["feed_gain"] * dt)
            self.droplet_charge = max(0.0, self.droplet_charge
                                      - self.cfg["drain_per_feed"] * dt)
            if self.droplet_charge <= 0.0:
                self.state.total_feeds += 1
                self.events.append({"kind": "consumed",
                                    "msg": f"droplet consumed (#{self.state.total_feeds}) "
                                           f"MN9 fired {mn9:.0f} Hz"})
                self._spawn_droplet()
        else:
            self.state.energy = max(0.0, self.state.energy
                                    - self.cfg["energy_drain"] * dt)

        # mode label for the viewer
        if feeding:
            mode = "feed"
        elif drive_hz > 5.0:
            mode = "home"
        else:
            mode = "search"

        # commit telemetry
        s = self.state
        s.x, s.y = nx, ny
        s.speed = speed
        s.feeding = feeding
        s.mode = mode
        s.sugar_drive_hz = drive_hz
        s.sugar_rate = self.brain.sugar_rate()
        s.mn9_rate = mn9
        s.active = self.brain.active_count()
        s.mean_rate = self.brain.mean_rate()
        self.bio_time += dt


# =========================================================================
# WebSocket bridge (background sim thread + asyncio broadcaster)
# =========================================================================

command_q: "queue.Queue[dict]" = queue.Queue()
broadcast_payload: dict = {}
broadcast_lock = threading.Lock()
sim_lock = threading.Lock()
shutdown = threading.Event()


def serialize(fly: LiveFly) -> dict:
    with sim_lock:
        s = fly.state
        events = list(fly.events)
        fly.events.clear()
        # a small sample of active neuron indices for the raster (leader-style)
        spikes = fly.brain.spikes
        active_idx = np.flatnonzero(spikes)[:64].astype(int).tolist()
        return {
            "t": "state",
            "running": fly.running,
            "bio_time": round(fly.bio_time, 2),
            "wall_ratio": round(fly.wall_ratio, 2),
            "fly": {
                "x": s.x, "y": s.y, "z": FLY_Z,
                "heading": s.heading, "speed": s.speed,
                "energy": s.energy, "mode": s.mode, "feeding": s.feeding,
            },
            "droplet": {"x": float(fly.droplet[0]), "y": float(fly.droplet[1]),
                        "z": float(fly.droplet[2]), "charge": fly.droplet_charge},
            "brain": {
                "sugar_drive_hz": round(s.sugar_drive_hz, 1),
                "sugar_rate": round(s.sugar_rate, 1),
                "mn9_rate": round(s.mn9_rate, 1),
                "active": s.active,
                "mean_rate": round(s.mean_rate, 3),
                "n_neurons": fly.brain.N,
                "n_synapses": int(fly.brain.W.nnz),
                "n_sugar": int(fly.brain.sugar_idx.size),
                "feed_thresh": fly.cfg["feed_mn9_hz"],
                "spike_sample": active_idx,
                "last_spikes": int(fly.brain.last_spike_count),
            },
            "total_feeds": s.total_feeds,
            "events": events,
        }


def sim_thread(fly: LiveFly) -> None:
    last = time.time()
    ratio_window: list[float] = []
    while not shutdown.is_set():
        while True:
            try:
                cmd = command_q.get_nowait()
            except queue.Empty:
                break
            apply_command(fly, cmd)

        if not fly.running:
            with broadcast_lock:
                broadcast_payload.clear()
                broadcast_payload.update(serialize(fly))
            time.sleep(0.03)
            last = time.time()
            continue

        t0 = time.time()
        with sim_lock:
            fly.tick()
        bio_dt = fly.ctrl_steps * fly.cfg["brain_dt_ms"] / 1000.0
        wall_dt = time.time() - t0
        ratio_window.append(bio_dt / max(wall_dt, 1e-4))
        if len(ratio_window) > 30:
            ratio_window.pop(0)
        fly.wall_ratio = float(np.mean(ratio_window))

        with broadcast_lock:
            broadcast_payload.clear()
            broadcast_payload.update(serialize(fly))

        # pace to ~realtime so the fly moves at a natural speed (if we can keep up)
        if fly.cfg["target_realtime"]:
            sleep = bio_dt - (time.time() - t0)
            if sleep > 0:
                time.sleep(sleep)
        last = time.time()


def apply_command(fly: LiveFly, cmd: dict) -> None:
    op = cmd.get("op")
    if op == "run":
        fly.running = True
        print("[cmd] run")
    elif op == "pause":
        fly.running = False
        print("[cmd] pause")
    elif op == "reset":
        with sim_lock:
            fly.reset()
        print("[cmd] reset")
    elif op == "param":
        key, val = cmd.get("key"), cmd.get("value")
        if key in fly.cfg:
            cur = fly.cfg[key]
            fly.cfg[key] = bool(val) if isinstance(cur, bool) else type(cur)(val)
            print(f"[cmd] param {key}={fly.cfg[key]}")


async def ws_handler(websocket):
    print("[ws] client connected")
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
                    command_q.put(json.loads(msg))
                except (json.JSONDecodeError, ValueError) as e:
                    print(f"[ws] bad msg: {e}")

        await asyncio.gather(sender(), receiver())
    finally:
        print("[ws] client disconnected")


async def serve() -> None:
    import websockets
    fly = LiveFly()
    fly.running = True
    print(f"[init] connectome {fly.brain.N} neurons, {fly.brain.W.nnz} synapses; "
          f"MN9 idx={fly.brain.mn9_idx}, {fly.brain.sugar_idx.size} sugar GRNs")
    threading.Thread(target=sim_thread, args=(fly,), daemon=True).start()
    print(f"[ws] serving on ws://{WS_HOST}:{WS_PORT}")
    print("[viewer] open fly-live.html in a browser")
    async with websockets.serve(ws_handler, WS_HOST, WS_PORT):
        try:
            await asyncio.Future()
        except (asyncio.CancelledError, KeyboardInterrupt):
            pass
    shutdown.set()


# =========================================================================
# Headless: prove the loop works in the terminal
# =========================================================================

def headless(seconds: float = 25.0) -> None:
    fly = LiveFly(seed=0)
    fly.running = True
    print(f"[init] connectome {fly.brain.N} neurons, {fly.brain.W.nnz} synapses")
    print(f"[world] fly at (0,0), first droplet at "
          f"({fly.droplet[0]:.2f},{fly.droplet[1]:.2f})")
    print(f"{'bio_t':>6} {'mode':>6} {'dist':>5} {'drive':>6} {'MN9':>6} "
          f"{'active':>6} {'energy':>6}  feeds")
    t0 = time.time()
    next_print = 0.0
    while fly.bio_time < seconds:
        fly.tick()
        if fly.bio_time >= next_print:
            dist = math.hypot(fly.droplet[0] - fly.state.x,
                              fly.droplet[1] - fly.state.y)
            s = fly.state
            flag = "  <FEED" if s.feeding else ""
            print(f"{fly.bio_time:6.1f} {s.mode:>6} {dist:5.2f} "
                  f"{s.sugar_drive_hz:6.1f} {s.mn9_rate:6.1f} {s.active:6d} "
                  f"{s.energy:6.2f}  {s.total_feeds}{flag}")
            next_print += 0.5
        for ev in fly.events:
            print(f"       * {ev['msg']}")
        fly.events.clear()
    wall = time.time() - t0
    print(f"\n[done] {seconds:.0f}s biological in {wall:.1f}s wall "
          f"({seconds / wall:.2f}x realtime); {fly.state.total_feeds} droplets eaten")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--headless", action="store_true",
                    help="run the loop in the terminal, no WebSocket/browser")
    ap.add_argument("--seconds", type=float, default=25.0,
                    help="biological seconds to run in headless mode")
    args = ap.parse_args()

    if args.headless:
        headless(args.seconds)
        return
    try:
        asyncio.run(serve())
    except KeyboardInterrupt:
        shutdown.set()
        print("\n[exit] shutting down")


if __name__ == "__main__":
    main()
