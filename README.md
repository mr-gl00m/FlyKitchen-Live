# FLYKITCHEN-LIVE · Python backend + browser viewer

MuJoCo physics + vectorized LIF spiking brains + genetic algorithm, streamed live to a browser viewer over WebSocket.

A population of flies with recurrent spiking-neuron brains learns to survive in a kitchen (eat the apple, huddle in the stove's warm zone, or feed at the trash) with nothing but evolution over synaptic weights. No behavioral rules anywhere.

## What this is

* **`train_fly.py`**: headless Python trainer. Builds a MuJoCo kitchen, runs a population of flies with LIF brains, evolves weights with tournament GA, broadcasts state at 30 Hz.
* **`fly-kitchen-live.html`**: pure three.js viewer. No physics, no brain. Connects to `ws://localhost:8765` and renders whatever Python sends. Parameter sliders and buttons round-trip back to Python.
* **`tests/*.json`**: exported champion brains, cross-compatible with the standalone JS sim in `archive/fly-kitchen.html`.
* **`archive/`**: earlier standalone browser iterations (`fly-evolve.html`, `fly-kitchen.html`). Self-contained, kept for reference.

The brain: each fly is a recurrent population of leaky integrate-and-fire neurons. Three motor neurons are read **bipolar**: each one's firing rate, centered, drives thrust on one world axis (±x, ±y, ±z). Direction comes from how the random-initialized weights bias each neuron, not from explicit rules.

## Setup

Uses [uv](https://docs.astral.sh/uv/). Once per machine:

```bash
uv sync          # creates .venv from pyproject.toml (mujoco, numpy, websockets)
```

Sanity check:

```bash
uv run python -c "import mujoco, numpy, websockets; print('ok')"
```

## Run

Two pieces, the trainer and the viewer:

```bash
uv run train_fly.py
```

You'll see:

```
[init] pop=20 N=60 timestep=0.002 trial=20.0
[ws] starting server on ws://localhost:8765
[viewer] open fly-kitchen-live.html in a browser
```

Then **open `fly-kitchen-live.html` in a browser** (double-click, or drag into Chrome/Edge/Firefox). The `DISCONNECTED` banner switches to `CONNECTED` within a second.

Click **Run**. Evolution starts. Generations advance in the Python terminal every few seconds (at 5× sim-speed default, a 20-second trial takes ~4 wall-clock seconds).

## Controls

Everything on the left panel sends live commands to Python:

* **Run / Pause / Skip Gen / Reset**: trainer control
* **Population / Mutation Rate / Mut Strength / Trial / Sim Speed**: GA parameters, live-editable
* **Gravity**: world physics
* **Stove On**: toggle the burner (off = neither burns nor warms)
* **Trash Freshness**: 0 (empty) to 3 (foul). Higher = stronger scent + more energy per visit
* **Export ★**: saves the current leader brain to `tests/flykitchen-brain-NXX-genYY-fitZZ.json`

## What to expect

* **First ~5 generations**: flies drift, bonk walls, starve or burn. Mean survival ~2 to 4 s. Best fitness ~3 to 8.
* **Gen 10 to 30**: some lineages discover warmth (stove warm zone, 12 to 40 cm from the burner), which sustains energy and dodges the lethal radius. Fitness climbs past ~12.
* **Gen 30 to 80**: apple-biting or trash-feeding behaviors emerge. Fitness past ~20 to 30.
* **Later**: one dominant strategy locks in (apple eating, trash huddling, or warmth hugging), depending on which evolution finds first.

Per-generation breakdown in the Python terminal:

```
[gen 23] best=24.17 mean=11.84 allTime=28.91 bites=14 trash=3 burn=5
```

## Troubleshooting

* **Viewer shows DISCONNECTED forever**: check the Python terminal shows `[ws] starting server on ws://localhost:8765`. Windows firewall may block localhost; allow it.
* **`ModuleNotFoundError`**: run through `uv run` so the project env is active.
* **`Module 'websockets' has no attribute 'serve'`**: old websockets. `uv sync` pulls a current version.
* **Training feels slow**: raise the Sim Speed slider (up to 40×). The backend can simulate 100× realtime with 20 flies.

## Layout

```
proj_fly_kitchen/
├── train_fly.py              ← run this in Python
├── fly-kitchen-live.html     ← open this in a browser (talks to train_fly.py)
├── pyproject.toml            ← uv-managed deps
├── tests/
│   └── *.json                ← exported champion brains (cross-compatible)
└── archive/
    ├── fly-kitchen.html      ← standalone JS sim (works on its own)
    └── fly-evolve.html       ← older, simpler JS version
```

## Extending

* **Load JS-run brains**: the JSONs from `archive/fly-kitchen.html` share the same shape; Python can read them via `LIFPopulation.load_individual_json` if wired up as an import command.
* **Better optimizer**: swap the tournament GA in `Trainer.finalize_generation` for CMA-ES (`uv add cma`) once the architecture is stable.

## License

MIT. See [LICENSE](LICENSE).
