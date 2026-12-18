# Living Brain

Experiments on Living Thing principle #1 (2026-12-18):

> Every Living Thing grows and develops its own neural network. The heat the network produces is used for the
> thing's own heat exchange. The electricity the network needs is made by the thing itself, from inter-membrane,
> mitochondria-like structures. Instead of food, the thing takes artificial "nutrition": electricity, gas, water
> and future inputs.

**The neural network comes first.** Energy and heat serve the network; the question is what a thing gains from
having its own growing, learning brain — not battery tricks alone.

Objects: drone first, then house, car, aircraft and others, all on one shared core.

- `experiments/drone_energy_v0.py` — first energy/heat baseline for the drone (no learning yet).
- `experiments/drone_brain_v1.py` — the drone's own learning, growing net decides when to come home over a
  400-mission life (cold, aging, wind, silent damage). Compared with a timer, rules and fixed net sizes.
  Run: `python drone_brain_v1.py 10` (about 4 minutes).
- `core.py` — shared core for all things: vectorised growing brains, memory, caution (fear of the new, scar,
  comfort), battery physics.
- `experiments/drone_fleet.py` — 200 drones live a year; own brain per drone vs one fleet brain vs rules.
  Run: `python drone_fleet.py 200 400` (several minutes). Result: `experiments/fleet_200x400.txt`.
- `docs/` — designs.
