# The Living Thing system — axes and variants (agreed with Jenia 2026-12-18)

Jenia's three points:
1. Almost every part of a living thing carries a piece of the neural network. Neurons embed into the parts while
   the object forms, and so they know its actual (as-built) structure.
2. The energy the network releases while working (heat) is used by the object itself.
3. The parts make their own electricity from membranes (mitochondria-like), from the thing's "food".

A living thing is one choice on every axis. The set of choices is its gene.

| Axis | Variants |
|---|---|
| A. Where the net is | 1 one central brain · 2 centre + nodes in key parts (vertebrate) · 3 a piece in every part (octopus) · 4 no centre, parts agree among themselves |
| B. How the net appears | 1 installed after assembly (firmware, knows the drawing) · 2 embedded during formation (knows the real body) · 3 embedded + innate experience from the genome |
| C. How the net learns | 1 own experience only · 2 parts teach each other · 3 shared experience of the fleet · 4 inheritance from earlier generations |
| D. Where the net's heat goes | 1 thrown away · 2 heats its own part · 3 carried where needed (like blood) · 4 as 3, plus "shivering": thinks more to make heat when cold |
| E. Where electricity comes from | 1 one battery · 2 battery + stores in parts · 3 every part makes its own from membranes |
| F. What the thing eats | electricity · gas · water · light · future inputs |
| G. How parts are linked | 1 one shared cable · 2 wireless · 3 body-like: fast "nerves" + slow "hormones" |

Objects: drone, aircraft, ship, car, road, house.

Without F: 4 x 3 x 4 x 4 x 3 x 3 = 1728 living things per object. Each is lived through the same year (cold,
aging, wind, damage) and scored; the result is which genes win for which object and conditions.

## How the drone model represents each axis (experiments/drone_system.py)

Learning is not trained neuron by neuron here (1728 x 20 drones would take days); it is a learning curve
calibrated on drone_brain_v1 and drone_fleet: the energy estimate error shrinks with experience from about
3.3 Wh to 0.3 Wh. What differs between variants is how much experience counts and what the net can see.

- A: neuron count and power; whether damage is seen at once (A2-A4 have nodes in the battery) or only later
  (A1); single points of failure (body hit kills A1; A2 nodes do a reflex landing; A3/A4 fly home); A4 decides
  less precisely (consensus noise x1.3).
- B: real drones deviate from the drawing (capacity +-6 %, power +-5 %). B1 does not know its real body until it
  learns it; B2/B3 know it from birth; B3 also starts with innate experience (no childhood).
- C: experience = own missions (C1), x2 (C2), own + half of the fleet's (C3), own + the parent's (C4, the new
  drone inherits when one is lost). Knowing that hits happen (scar) comes from own life, fleet or parent.
- D: how much net heat reaches the battery; D4 adds 6 W of "shivering" when the battery is under 10 C.
- E: E1 one 60 Wh pack; E2 45 Wh pack + 5 Wh in the arms; E3 54 Wh spread over all parts (60 % battery part),
  3 % less wire loss. Stores outside the battery part are at air temperature unless heat is carried (D3/D4).
- G: G1 one cable can be cut (bus hit); G2 wireless costs 0.5 W; G3 body-like links cost 0.3 W.
- Hits from day 150: pack (cells lost), bus, body, arm. Effects depend on A, E, G as above.

Score per drone-year: survey hours - 20 x drones lost (a lost drone = 20 hours of work, assumption).
All numbers are assumptions to verify before client use.
