"""Drone fleet: 200 drones live one year (400 days, one mission a day each).

Same world as drone_brain_v1 (cold, aging, wind, silent damage from day 150), now for a whole fleet.
A lost drone is replaced the next day by a new one.

  rules-15    coulomb counter, home at 15% reserve
  rules-35    same, 35% reserve
  own-brain   every drone has its own growing net; a new drone starts with a newborn brain
  fleet-brain one shared growing net learns from every flight of every drone (big statistics);
              a new drone gets the fleet brain at once

Run:  python drone_fleet.py [drones] [days]
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import Caution, Memory, VecBrain, hover_power, internal_r, usable_frac  # noqa: E402

HOVER = hover_power(1.0, 4 * np.pi * 0.127 ** 2)
CAP_WH, SPEED, BASE_W, NEURON_W = 60.0, 10.0, 2.0, 0.04
R0, HEAT_CAP, UA_BOX, UA_VENT, VENT_ON = 0.04, 400.0, 0.25, 0.8, 30.0
DT, MAX_STEPS = 10.0, 600
N_IN, H_MAX, H_START = 8, 64, 4
CHILDHOOD = 10          # missions a brain must live (on rules) before it decides itself


def senses(consumed, V, I, T, amb, day, life, P, cap_meas):
    return np.stack([consumed / 3600 / CAP_WH, V / 16.8, I / 10, T / 40, amb / 40,
                     np.full_like(T, day / life), P / 150, cap_meas / CAP_WH], 1)


def run(variant, n=200, life=400, seed=0):
    world = np.random.default_rng(1000 + seed)
    rng = np.random.default_rng(seed)
    brainy = variant in ("own-brain", "fleet-brain")
    K = n if variant == "own-brain" else 1
    bid = np.arange(n) if variant == "own-brain" else np.zeros(n, dtype=int)
    if brainy:
        brain = VecBrain(K, N_IN, H_MAX, H_START, rng)
        mem = Memory(K, 4000 if K > 1 else 60000, N_IN, rng)
        caut = Caution(K, N_IN, floor=2.0)
    health = np.ones(n)
    dmg_C = np.ones(n)
    dmg_R = np.ones(n)
    survey_h, lost_total, hits_total = 0.0, 0, 0
    season_h = np.zeros(4)
    errs_log = []
    for day in range(life):
        c = np.cos(2 * np.pi * day / life)
        snap = -10.0 if (c < 0 and world.random() < 0.08) else 0.0
        amb = 5 + 15 * c + world.normal(0, 4) + snap + world.normal(0, 2, n)
        wind = np.abs(world.normal(0.05 + 0.15 * (1 - c) / 2, 0.05, n))
        wind_ret = np.maximum(0, wind + world.normal(0, 0.06, n))
        dist = world.uniform(1000, 3000, n)
        hit = (day >= 150) & (world.random(n) < 0.04)
        hit_at = np.where(hit, world.uniform(0, 1800, n), np.inf)
        hit_f = world.uniform(0.1, 0.3, n)

        brain_w = BASE_W + (NEURON_W * brain.active[bid] if brainy else 0.0)
        C = CAP_WH * 3600 * health * dmg_C
        E = C.copy()
        cap_meas = C / 3600 * (1 + rng.normal(0, 0.03, n))
        T = amb.copy()
        consumed = np.zeros(n)
        pos = np.zeros(n)
        phase = np.zeros(n, dtype=int)          # 0 out, 1 survey, 2 home, 3 landed, 4 lost
        survey_s = np.zeros(n)
        if brainy:
            margin = caut.margin()
            margin[[not e for e in caut.errs]] = 99.0   # never decided yet: no idea how wrong it can be
            grown = caut.lived[bid] >= CHILDHOOD
        Xs, ys, alive_steps = [], [], []
        mission_err = np.zeros(n)
        for step in range(MAX_STEPS):
            flying = phase < 3
            if not flying.any():
                break
            t = step * DT
            h = flying & (t >= hit_at)
            if h.any():
                E[h] *= 1 - hit_f[h]
                C[h] *= 1 - hit_f[h]
                dmg_C[h] *= 1 - hit_f[h]
                dmg_R[h] *= 1.3
                hit_at[h] = np.inf
                hits_total += int(h.sum())
            w = np.where(phase == 2, wind_ret, wind)
            P = HOVER * (1 + w) + brain_w
            R = internal_r(R0, T, health, dmg_R)
            ocv = 4 * (3.4 + 0.8 * np.clip(E / C, 0, 1))
            I = P / np.maximum(ocv - 0.5, 1)
            I = P / np.maximum(ocv - I * R, 1)
            V = ocv - I * R + rng.normal(0, 0.02, n)
            usable = E - C * (1 - usable_frac(T))
            home_s = pos / SPEED
            deciding = phase <= 1
            rule_reserve = 0.15 if variant == "rules-15" else 0.35
            go_rule = cap_meas - consumed / 3600 - home_s * (HOVER + BASE_W) / 3600 < rule_reserve * CAP_WH
            if brainy:
                X = senses(consumed, V, I, T, amb, day, life, P, cap_meas)
                pred = brain.predict(X, bid) * CAP_WH
                need = home_s * P * 1.15 / 3600
                go_brain = pred - need < margin[bid]
                use_brain = grown & ~caut.novel(X, bid)
                go = np.where(use_brain, go_brain, go_rule)
                err = np.abs(pred - usable / 3600)
                mission_err = np.where(flying, np.maximum(mission_err, err), mission_err)
                Xs.append(X)
                ys.append(usable / 3600 / CAP_WH)
                alive_steps.append(flying.copy())
            else:
                go = go_rule
            phase = np.where(deciding & go, 2, phase)
            # physics
            loss = I * I * R
            E = np.where(flying, E - (P + loss) * DT, E)
            consumed = np.where(flying, consumed + P * DT, consumed)
            ua = np.where(T > VENT_ON, UA_VENT, UA_BOX)
            T = np.where(flying, T + (loss + brain_w - ua * (T - amb)) * DT / HEAT_CAP, T)
            out = phase == 0
            pos = np.where(out, pos + SPEED * DT, pos)
            phase = np.where(out & (pos >= dist), 1, phase)
            survey_s = np.where(phase == 1, survey_s + DT, survey_s)
            back = phase == 2
            pos = np.where(back, pos - SPEED * DT, pos)
            phase = np.where(back & (pos <= 0), 3, phase)
            dead = (phase < 3) & (E - C * (1 - usable_frac(T)) <= 0)
            phase = np.where(dead, 4, phase)
        phase = np.where(phase < 3, 4, phase)   # out of time in the air = lost
        lost = phase == 4
        survey_h += survey_s.sum() / 3600
        season_h[min(3, day * 4 // life)] += survey_s.sum() / 3600
        lost_total += int(lost.sum())
        landed_reserve = (E - C * (1 - usable_frac(T))) / 3600

        if brainy:
            Xa = np.stack(Xs, 1)                 # (n, steps, 8)
            ya = np.stack(ys, 1)
            ok = np.stack(alive_steps, 1)
            for b in range(K):
                mine = bid == b
                Xb = Xa[mine][ok[mine]]
                yb = ya[mine][ok[mine]]
                # errors and surprises count only once the brain decides itself (not its childhood)
                adult = mine & grown
                Xg = Xa[adult][ok[adult]]
                eb = np.abs(brain.predict(Xg, np.full(len(Xg), b)) * CAP_WH - ya[adult][ok[adult]] * CAP_WH)
                if K == 1 and len(eb) > 3000:
                    eb = rng.choice(eb, 3000, replace=False)
                caut.live(b, Xb, eb, mission_err[adult].tolist(), landed_reserve[mine & ~lost])
                mem.add(b, Xb, yb)
                errs_log.extend(eb[:50].tolist() if K > 1 else eb[:2000].tolist())
            steps = 30 if K > 1 else 120
            for _ in range(steps):
                brain.train_step(*mem.sample(64 if K > 1 else 256))
            # growth: every 10 days, brains whose error is still high wake 4 more neurons
            if day % 10 == 9:
                for b in range(K):
                    e = np.mean(caut.errs[b][-1500:]) if caut.errs[b] else 0
                    if e > 0.8 and brain.active[b] < H_MAX:
                        brain.grow(b)
        # aging, and replacing the lost
        health -= 0.0005 * np.where(amb < 0, 3, 1)
        if lost.any():
            health[lost], dmg_C[lost], dmg_R[lost] = 1.0, 1.0, 1.0
            if variant == "own-brain":
                ids = np.where(lost)[0]
                brain.reset(ids)
                mem.reset(ids)
                caut.reset(ids)
    out = dict(survey_h=survey_h, lost=lost_total, hits=hits_total, season_h=season_h)
    if brainy:
        out["neurons"] = brain.active.mean()
        out["err"] = float(np.mean(errs_log)) if errs_log else float("nan")
    return out


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    life = int(sys.argv[2]) if len(sys.argv) > 2 else 400
    print(f"fleet of {n} drones, {life} days\n")
    print(f"{'variant':<13}{'survey h':>10}{'per drone':>10}{'lost':>7}{'neurons':>9}{'err Wh':>8}"
          f"   survey h by season: summer / autumn / winter / spring")
    for v in ("rules-15", "rules-35", "own-brain", "fleet-brain"):
        r = run(v, n, life)
        s = " / ".join(f"{x:.0f}" for x in r["season_h"])
        print(f"{v:<13}{r['survey_h']:>10.0f}{r['survey_h'] / n:>10.1f}{r['lost']:>7}"
              f"{r.get('neurons', 0):>9.0f}{r.get('err', float('nan')):>8.2f}   {s}", flush=True)
