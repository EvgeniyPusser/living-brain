"""Living drone: neural-net heat reuse + distributed energy storage.

Compares three 1.0 kg quadcopters with the same 0.40 kg storage budget:
  A ordinary  - one LiPo, net heat dumped to air
  B warm      - one LiPo in an insulated box with the net, thermostat vent
  C living    - B + storage split: main LiPo, structural-battery arms, supercap for the net

Run:  python drone_model.py
All numbers are rough assumptions (see ASSUMPTIONS) to be verified before client use.
"""
import math
import random

# ---------------- assumptions ----------------
G, RHO = 9.81, 1.225
MASS = 1.0                      # kg, all drones
ROTOR_AREA = 4 * math.pi * 0.127 ** 2   # four 10-inch props, m^2
FIGURE_OF_MERIT = 0.6
MOTOR_EFF = 0.8
NET_POWER = 10.0                # W, onboard neural net computer
LIPO_WH_PER_KG = 150.0
STRUCT_WH_PER_KG = 25.0         # structural battery (Chalmers 2024 order of magnitude)
SUPERCAP_WH_PER_KG = 5.0
LIPO_HEAT_CAP = 1000.0          # J/(kg K)
UA_OPEN = 0.8                   # W/K, pack in prop wash, no insulation
UA_BOX = 0.25                   # W/K, insulated box
VENT_ON = 30.0                  # C, thermostat opens vent and dumps net heat outside
LANDING_S = 60.0                # s at hover power for a controlled emergency landing
DT = 2.0                        # s

# temperature curves: (T_C, usable capacity fraction, resistive loss fraction of power drawn)
CURVE = [(-20, 0.65, 0.25), (-10, 0.78, 0.15), (0, 0.88, 0.10), (10, 0.95, 0.06), (25, 1.00, 0.04), (45, 1.00, 0.04)]

# forest hits
HIT_RATE_PER_MIN = 1 / 30
HIT_TYPES = [("bus", 0.25), ("arm", 0.50), ("pack", 0.25)]


def interp(t, idx):
    if t <= CURVE[0][0]:
        return CURVE[0][idx]
    for (t0, *a), (t1, *b) in zip(CURVE, CURVE[1:]):
        if t <= t1:
            k = (t - t0) / (t1 - t0)
            return a[idx - 1] + k * (b[idx - 1] - a[idx - 1])
    return CURVE[-1][idx]


def usable_frac(t):
    return interp(t, 1)


def loss_frac(t):
    return interp(t, 2)


HOVER_POWER = (MASS * G) ** 1.5 / math.sqrt(2 * RHO * ROTOR_AREA) / (FIGURE_OF_MERIT * MOTOR_EFF)


class Drone:
    def __init__(self, kind, ambient):
        self.kind = kind
        self.ambient = ambient
        main_kg = 0.40 if kind in "AB" else 0.30
        self.main_cap = main_kg * LIPO_WH_PER_KG * 3600     # J
        self.main = self.main_cap
        self.main_T = ambient
        self.main_heat_cap = main_kg * LIPO_HEAT_CAP
        if kind == "C":
            arms_cap = 0.20 * STRUCT_WH_PER_KG * 3600       # 0.20 kg of load-bearing battery in the arms
            self.arm = [arms_cap / 4] * 4
            self.arm_cap = arms_cap / 4
            self.cap = 0.05 * SUPERCAP_WH_PER_KG * 3600
        else:
            self.arm, self.arm_cap, self.cap = [0.0] * 4, 0.0, 0.0
        self.bus_ok = True
        self.cold_loss = 0.0       # J lost to resistance beyond the warm (25 C) baseline

    # usable energy of each store right now
    def main_usable(self):
        return max(0.0, self.main - self.main_cap * (1 - usable_frac(self.main_T)))

    def arms_usable(self):
        return sum(max(0.0, a - self.arm_cap * (1 - usable_frac(self.ambient))) for a in self.arm)

    def total_usable(self):
        return (self.main_usable() if self.bus_ok else 0.0) + self.arms_usable()

    def draw(self, power, dt):
        """Draw power for dt from main + arms (by usable share). Returns False if not enough."""
        need = power * dt
        mu = self.main_usable() if self.bus_ok else 0.0
        au = self.arms_usable()
        if mu + au < need:
            return False
        share_main = mu / (mu + au)
        e_main, e_arms = need * share_main, need * (1 - share_main)
        lm = loss_frac(self.main_T)
        self.main -= e_main * (1 + lm)
        self.cold_loss += e_main * (lm - loss_frac(25))
        if e_arms > 0:
            la = loss_frac(self.ambient)
            for i in range(4):
                self.arm[i] -= e_arms / 4 * (1 + la)
            self.cold_loss += e_arms * (la - loss_frac(25))
        self._heat(e_main * lm, dt)
        return True

    def _heat(self, joule_loss, dt):
        q_in = joule_loss / dt
        if self.kind == "A":
            ua = UA_OPEN
        else:
            vent = self.main_T > VENT_ON
            ua = UA_OPEN if vent else UA_BOX
            if not vent:
                q_in += NET_POWER          # net heat goes into the battery box
        q_out = ua * (self.main_T - self.ambient)
        self.main_T += (q_in - q_out) * dt / self.main_heat_cap

    def hit(self, kind):
        if kind == "bus":
            self.bus_ok = False
        elif kind == "arm" and self.kind == "C":
            i = random.randrange(4)
            self.arm[i] = 0.0
        elif kind == "pack":
            self.main *= 0.5

    def net_after(self):
        """Minutes the net keeps working after landing, on what is left (supercap + any usable store)."""
        left = self.cap + self.total_usable()
        return left / NET_POWER / 60


def fly(kind, ambient, forest=False):
    d = Drone(kind, ambient)
    t = 0.0
    power = HOVER_POWER + NET_POWER
    while True:
        if forest and random.random() < HIT_RATE_PER_MIN * DT / 60:
            r, acc = random.random(), 0.0
            for name, p in HIT_TYPES:
                acc += p
                if r < acc:
                    break
            d.hit(name)
            if name == "bus":
                # A/B lose all power at once; C tries to land on arm batteries
                if d.kind == "C" and d.arms_usable() >= HOVER_POWER * LANDING_S:
                    d.draw(HOVER_POWER, LANDING_S)
                    return t / 60, "landed", d.net_after(), d
                return t / 60, "crash", 0.0 if d.kind != "C" else d.cap / NET_POWER / 60, d
        if not d.draw(power, DT):
            return t / 60, "landed", d.net_after(), d
        t += DT


def scenario(name, ambient, forest=False, runs=1):
    print(f"\n=== {name}: {ambient:+d} C{'  (forest, hits)' if forest else ''} ===")
    print(f"{'drone':<12}{'flight min':>11}{'lost to cold Wh':>17}{'crash %':>9}{'net after, min':>16}")
    for kind, label in (("A", "A ordinary"), ("B", "B warm"), ("C", "C living")):
        mins, cold, crash, after = 0.0, 0.0, 0, 0.0
        for _ in range(runs):
            m, end, a, d = fly(kind, ambient, forest)
            mins += m
            cold += d.cold_loss / 3600
            crash += end == "crash"
            after += a
        print(f"{label:<12}{mins / runs:>11.1f}{cold / runs:>17.1f}{100 * crash / runs:>9.0f}{after / runs:>16.1f}")


if __name__ == "__main__":
    random.seed(1)
    print(f"hover power {HOVER_POWER:.0f} W + net {NET_POWER:.0f} W")
    scenario("Warm, calm", 25)
    scenario("Cold", -10)
    scenario("Forest", 10, forest=True, runs=2000)
