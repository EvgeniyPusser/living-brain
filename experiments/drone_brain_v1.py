"""Drone brain v1: does the drone's own growing, learning neural net pay for itself?

A drone lives 400 missions (one year: summer -> winter -> spring). Each mission: fly out 1-3 km, survey
(this is the useful work), decide when to come home, fly back. Run empty before home = drone lost, life over.

What changes over the life and no rule foresaw: cold (less usable battery), battery aging, wind, and from
mission 150 silent damage (cells lost, the coulomb counter does not know).

Variants (same body, same heat use: all electronics heat goes into the insulated battery box):
  timer      no brain: survey 12 min, then home
  rules-15   coulomb counter on the measured pack capacity, come home at 15% reserve (tuned on a new battery in summer)
  rules-35   same, 35% reserve (cautious)
  net-N      neural net of N neurons learns, from its own flights, how much usable energy is really left
  net-grow   starts with 4 neurons, adds neurons while its error stays high

The net is not free: every neuron costs power (and gives heat to the battery box).
Simplification: after each mission the true usable energy along the flight is revealed (charger test).

Run:  python drone_brain_v1.py
"""
import math
import sys

import numpy as np

# ---------------- body ----------------
G, RHO = 9.81, 1.225
MASS = 1.0
ROTOR_AREA = 4 * math.pi * 0.127 ** 2
HOVER = (MASS * G) ** 1.5 / math.sqrt(2 * RHO * ROTOR_AREA) / (0.6 * 0.8)   # ~91 W
CAP_WH = 60.0                    # 0.4 kg LiPo, 150 Wh/kg
SPEED = 10.0                     # m/s
BASE_W = 2.0                     # flight controller, always on
NEURON_W = 0.04                  # W per neuron
R0 = 0.04                        # ohm, 4S pack, new, 25 C
HEAT_CAP = 400.0                 # J/K battery
UA_BOX, UA_VENT, VENT_ON = 0.25, 0.8, 30.0
DT = 10.0
LIFE = 400
USABLE = [(-20, 0.65), (-10, 0.78), (0, 0.88), (10, 0.95), (25, 1.0), (60, 1.0)]


def usable_frac(t):
    if t <= USABLE[0][0]:
        return USABLE[0][1]
    for (t0, a), (t1, b) in zip(USABLE, USABLE[1:]):
        if t <= t1:
            return a + (t - t0) / (t1 - t0) * (b - a)
    return 1.0


# ---------------- brain ----------------
class Net:
    def __init__(self, n, rng, n_in=8):
        self.rng = rng
        self.W1 = rng.normal(0, 0.5, (n_in, n))
        self.b1 = np.zeros(n)
        self.W2 = rng.normal(0, 0.1, n)
        self.b2 = 0.0
        self.L = np.zeros(n_in)            # direct (linear) path, helps extrapolate
        self._adam_reset()

    @property
    def n(self):
        return self.W2.size

    def _adam_reset(self):
        self.m = [np.zeros_like(p) for p in (self.W1, self.b1, self.W2, self.L)] + [0.0]
        self.v = [np.zeros_like(p) for p in (self.W1, self.b1, self.W2, self.L)] + [0.0]
        self.t = 0

    def predict(self, x):
        return float(np.tanh(x @ self.W1 + self.b1) @ self.W2 + x @ self.L + self.b2)

    def train(self, X, y, epochs=2, batch=64, lr=0.005):
        idx = np.arange(len(X))
        for _ in range(epochs):
            self.rng.shuffle(idx)
            for s in range(0, len(idx), batch):
                b = idx[s:s + batch]
                h = np.tanh(X[b] @ self.W1 + self.b1)
                err = h @ self.W2 + X[b] @ self.L + self.b2 - y[b]
                gW2 = h.T @ err / len(b)
                gb2 = err.mean()
                dh = np.outer(err, self.W2) * (1 - h ** 2)
                gW1 = X[b].T @ dh / len(b)
                gb1 = dh.mean(0)
                gL = X[b].T @ err / len(b)
                self.t += 1
                for i, (p, g) in enumerate(((self.W1, gW1), (self.b1, gb1), (self.W2, gW2), (self.L, gL))):
                    self.m[i] = 0.9 * self.m[i] + 0.1 * g
                    self.v[i] = 0.999 * self.v[i] + 0.001 * g * g
                    p -= lr * (self.m[i] / (1 - 0.9 ** self.t)) / (np.sqrt(self.v[i] / (1 - 0.999 ** self.t)) + 1e-8)
                self.m[4] = 0.9 * self.m[4] + 0.1 * gb2
                self.v[4] = 0.999 * self.v[4] + 0.001 * gb2 * gb2
                self.b2 -= lr * (self.m[4] / (1 - 0.9 ** self.t)) / (math.sqrt(self.v[4] / (1 - 0.999 ** self.t)) + 1e-8)

    def grow(self, k):
        self.W1 = np.hstack([self.W1, self.rng.normal(0, 0.5, (self.W1.shape[0], k))])
        self.b1 = np.concatenate([self.b1, np.zeros(k)])
        self.W2 = np.concatenate([self.W2, np.zeros(k)])   # new neurons start silent: nothing breaks
        self._adam_reset()


# ---------------- world ----------------
def season(m, rng):
    c = math.cos(2 * math.pi * m / LIFE)
    temp = 5 + 15 * c + rng.normal(0, 4)
    if c < 0 and rng.random() < 0.08:
        temp -= 10                                   # cold snap
    wind = abs(rng.normal(0.05 + 0.15 * (1 - c) / 2, 0.05))
    return temp, wind


def live(variant, seed):
    rng = np.random.default_rng(seed)
    world = np.random.default_rng(10_000 + seed)     # same weather/damage for every variant with this seed
    net = None
    if variant.startswith("net"):
        n0 = 4 if variant == "net-grow" else int(variant.split("-")[1])
        net = Net(n0, rng)
    health, damage_C, damage_R = 1.0, 1.0, 1.0
    X_buf, y_buf = [], []
    survey_h, err_hist, last_win_err, trained = 0.0, [], None, 0
    winter_err = []
    e_last = []
    seen_lo = seen_hi = None
    scar = 0.0                                       # memory of the worst surprise ever lived through, Wh
    novel_steps = brain_steps = 0
    comfort = None                                   # lowest true reserve at landing the brain has lived through
    for m in range(LIFE):
        amb, wind = season(m, world)
        wind_ret = max(0.0, wind + world.normal(0, 0.06))
        dist = world.uniform(1000, 3000)
        hit_at = world.uniform(0, 1800) if (m >= 150 and world.random() < 0.04) else None
        hit_frac = world.uniform(0.1, 0.3)
        brain_w = BASE_W + (NEURON_W * net.n if net else 0.0)
        C = CAP_WH * 3600 * health * damage_C
        E = C
        cap_meas = C / 3600 * (1 + rng.normal(0, 0.03))   # charger/BMS: how much the pack took, Wh
        T = amb
        consumed = 0.0
        t, pos, phase = 0.0, 0.0, "out"           # pos = metres from home
        survey_s = 0.0
        X_m, y_m, e_m = [], [], []
        lost = False
        # caution = the brain's own worst recent surprises, not its average error
        mae = np.mean(err_hist[-200:]) if err_hist else 99.0
        p99 = np.percentile(err_hist[-2000:], 99) if err_hist else 99.0
        last_max = max(e_last) if e_last else 0.0
        while True:
            if hit_at is not None and t >= hit_at:
                E *= 1 - hit_frac
                C *= 1 - hit_frac
                damage_C *= 1 - hit_frac
                damage_R *= 1.3
                hit_at = None
            w = wind_ret if phase == "home" else wind
            P = HOVER * (1 + w) + brain_w
            R = R0 * (1 + 1.5 * (1 - health)) * damage_R * math.exp(-0.03 * (T - 25))
            soc = max(E / C, 0.0)
            ocv = 4 * (3.4 + 0.8 * soc)
            I = P / max(ocv - 0.5, 1.0)
            I = P / max(ocv - I * R, 1.0)
            V = ocv - I * R + rng.normal(0, 0.02)
            loss = I * I * R
            usable = E - C * (1 - usable_frac(T))
            # ---- decide: go home? ----
            if phase in ("out", "survey"):
                home_s = pos / SPEED
                cnt_left = cap_meas - consumed / 3600
                novel = False
                if variant == "timer":
                    go = phase == "survey" and survey_s >= 720
                else:
                    x = np.array([consumed / 3600 / CAP_WH, V / 16.8, I / 10, T / 40, amb / 40, m / LIFE, P / 150, cap_meas / CAP_WH])
                    # fear of the unknown: a sensor reading outside everything the brain has lived through
                    novel = net is not None and seen_lo is not None and bool(
                        np.any(x[1:] < seen_lo[1:] - 0.02) or np.any(x[1:] > seen_hi[1:] + 0.02))
                if variant == "timer":
                    pass
                elif variant.startswith("rules") or (net is not None and (trained < 10 or novel)):
                    reserve = 0.15 if variant == "rules-15" else 0.35
                    go = cnt_left - home_s * (HOVER + BASE_W) / 3600 < reserve * CAP_WH
                    if net is not None:
                        novel_steps += 1
                elif net is not None:
                    pred = net.predict(x) * CAP_WH
                    need = home_s * P * 1.15 / 3600
                    go = pred - need < max(2.0, 1.5 * p99, 1.5 * last_max, scar, 0.85 * comfort)
                    brain_steps += 1
                if go:
                    phase = "home"
            if net is not None:
                x = np.array([consumed / 3600 / CAP_WH, V / 16.8, I / 10, T / 40, amb / 40, m / LIFE, P / 150, cap_meas / CAP_WH])
                X_m.append(x)
                y_m.append(usable / 3600 / CAP_WH)
                if trained >= 10:
                    e_m.append(abs(net.predict(x) * CAP_WH - usable / 3600))
            # ---- physics ----
            E -= (P + loss) * DT
            consumed += P * DT
            vent = T > VENT_ON
            q = loss + brain_w - (UA_VENT if vent else UA_BOX) * (T - amb)
            T += q * DT / HEAT_CAP
            if phase == "out":
                pos += SPEED * DT
                if pos >= dist:
                    phase = "survey"
            elif phase == "survey":
                survey_s += DT
            else:
                pos -= SPEED * DT
                if pos <= 0:
                    break
            t += DT
            if E - C * (1 - usable_frac(T)) <= 0:
                lost = True
                break
        survey_h += survey_s / 3600
        landed = (E - C * (1 - usable_frac(T))) / 3600
        comfort = landed if comfort is None else min(comfort, max(landed, 0.0))
        health -= 0.0005 * (3 if amb < 0 else 1)
        e_last = e_m
        if e_m:
            scar = max(scar, max(e_m))
        if e_m:
            err_hist.extend(e_m)
            if amb < 0:
                winter_err.extend(e_m)
        if lost:
            return dict(survey_h=survey_h, missions=m, lost=True, cautious=novel_steps / max(1, novel_steps + brain_steps), n=net.n if net else 0,
                        winter_err=np.mean(winter_err) if winter_err else float("nan"), brain_w=brain_w)
        if net is not None:
            X_buf.append(np.array(X_m))
            y_buf.append(np.array(y_m))
            Xa = np.array(X_m)
            seen_lo = Xa.min(0) if seen_lo is None else np.minimum(seen_lo, Xa.min(0))
            seen_hi = Xa.max(0) if seen_hi is None else np.maximum(seen_hi, Xa.max(0))
            X_buf, y_buf = X_buf[-15:], y_buf[-15:]
            net.train(np.vstack(X_buf), np.concatenate(y_buf), epochs=3 if trained < 10 else 2)
            trained += 1
            if variant == "net-grow" and m % 10 == 9 and trained > 10:
                win_err = np.mean(err_hist[-1500:])
                if win_err > 0.8 and (last_win_err is None or win_err > 0.9 * last_win_err) and net.n < 256:
                    net.grow(4)
                last_win_err = win_err
    return dict(survey_h=survey_h, missions=LIFE, lost=False, cautious=novel_steps / max(1, novel_steps + brain_steps), n=net.n if net else 0,
                winter_err=np.mean(winter_err) if winter_err else float("nan"), brain_w=brain_w)


VARIANTS = ["timer", "rules-15", "rules-35", "net-4", "net-16", "net-64", "net-256", "net-grow"]

if __name__ == "__main__":
    lives = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    print(f"hover {HOVER:.0f} W, {lives} lives per variant, {LIFE} missions per life\n")
    print(f"{'variant':<10}{'survey h/life':>14}{'missions':>10}{'lost %':>8}{'neurons':>9}"
          f"{'brain W':>9}{'winter err Wh':>15}{'cautious %':>12}")
    for v in VARIANTS:
        res = [live(v, s) for s in range(lives)]
        print(f"{v:<10}{np.mean([r['survey_h'] for r in res]):>14.1f}"
              f"{np.mean([r['missions'] for r in res]):>10.0f}"
              f"{100 * np.mean([r['lost'] for r in res]):>8.0f}"
              f"{np.mean([r['n'] for r in res]):>9.0f}"
              f"{np.mean([r['brain_w'] for r in res]):>9.1f}"
              f"{np.nanmean([r['winter_err'] for r in res]):>15.2f}"
              f"{100 * np.mean([r['cautious'] for r in res]):>12.0f}", flush=True)
