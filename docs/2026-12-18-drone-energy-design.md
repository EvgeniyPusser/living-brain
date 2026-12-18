# Living drone: neural net heat + distributed energy — design (approved 2026-12-18)

**Why.** Jenia's Living Thing principle #1: every thing grows its own neural net; the net's heat is used for the
thing's heat exchange; the net is powered from distributed, mitochondria-like stores inside the body. The drone is
the first object because weight, cold and damage make every effect visible. Output: a numbers model, result only.

**Compared (same 1.0 kg drone, same 0.40 kg of energy storage):**
- A ordinary: one LiPo pack, net heat dumped to air.
- B warm: one LiPo pack in an insulated box with the net; thermostat vents when hot.
- C living: B's heat use + storage split: main pack 0.30 kg, structural-battery arms (+0.05 kg over plain arms),
  0.05 kg supercapacitor reserved for the net.

**Scenarios:** warm +25 °C calm; cold −10 °C; forest +10 °C with random hits (bus cut / arm hit / pack puncture).

**Measured:** flight minutes; energy lost to cold; crash vs controlled landing; minutes the net keeps working after
the flight is forced to end.

**Approaches considered:** (1) one-step energy/heat time simulation + Monte Carlo hits — chosen, small and readable;
(2) full electrochemical battery model — too heavy, needs data we don't have; (3) evolve the storage split as a gene
(egregor-style) — next step once the base model is trusted.

**Forecast before run:** C wins in cold and forest, loses a little in warm calm.

**Assumptions to verify before client use:** LiPo pack 150 Wh/kg; structural battery 25 Wh/kg (Chalmers 2024
order); supercap 5 Wh/kg; LiPo usable capacity and resistive loss vs temperature curves; hit rates.
