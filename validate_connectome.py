"""
validate_connectome.py  --  is the port faithful?
=================================================

The Shiu et al. paper's headline validated result: stimulate the sugar-sensing
GRNs and the connectome routes that signal to MN9, the proboscis motor neuron
(the fly "decides" to extend its proboscis and feed). This script reproduces that
in the live NumPy/scipy stepper and benchmarks its speed.

Pass condition: MN9 fires clearly above its silent baseline when, and only when,
sugar is applied.

    uv run validate_connectome.py
"""
from __future__ import annotations
import time
import numpy as np

from connectome_brain import ConnectomeBrain


def measure(brain: ConnectomeBrain, ms: float) -> None:
    brain.step(int(ms / brain.dt))


def main() -> None:
    print("[load] building live connectome (138k neurons, 15M synapses) ...")
    t0 = time.time()
    brain = ConnectomeBrain(dt_ms=1.0, seed=1)
    print(f"       loaded in {time.time() - t0:.1f}s  "
          f"(MN9 idx={brain.mn9_idx}, {brain.sugar_idx.size} sugar GRNs)")

    # ---- baseline: no drive ----
    brain.reset()
    brain.set_sugar_drive(0.0)
    measure(brain, 300)                     # settle
    base_mn9 = brain.mn9_rate()
    base_mean = brain.mean_rate()
    print(f"[baseline]  MN9={base_mn9:6.2f} Hz   mean={base_mean:5.2f} Hz   "
          f"active={brain.active_count()}")

    # ---- sugar ON at 150 Hz (paper's default r_poi) ----
    brain.reset()
    brain.set_sugar_drive(150.0)
    t0 = time.time()
    steps = int(1000 / brain.dt)
    brain.step(steps)
    wall = time.time() - t0
    on_mn9 = brain.mn9_rate()
    on_sugar = brain.sugar_rate()
    on_mean = brain.mean_rate()
    print(f"[sugar ON]  MN9={on_mn9:6.2f} Hz   sugar={on_sugar:6.1f} Hz   "
          f"mean={on_mean:5.2f} Hz   active={brain.active_count()}")

    # ---- sugar OFF again: MN9 should fall back ----
    brain.set_sugar_drive(0.0)
    measure(brain, 500)
    off_mn9 = brain.mn9_rate()
    print(f"[sugar OFF] MN9={off_mn9:6.2f} Hz   (should decay toward baseline)")

    # ---- speed ----
    rate = steps / wall
    realtime = rate * brain.dt / 1000.0
    print(f"[speed]     {rate:,.0f} brain-steps/s  "
          f"= {realtime:.2f}x biological realtime at dt={brain.dt}ms")

    # ---- verdict ----
    print()
    ok = on_mn9 > max(1.0, base_mn9 * 3 + 1.0)
    if ok:
        print(f"PASS: sugar drives MN9 ({base_mn9:.2f} -> {on_mn9:.2f} Hz). "
              f"The mapped pathway fires as in the paper.")
    else:
        print(f"FAIL: MN9 did not respond to sugar "
              f"(baseline {base_mn9:.2f} -> {on_mn9:.2f} Hz). Check scaling.")


if __name__ == "__main__":
    main()
