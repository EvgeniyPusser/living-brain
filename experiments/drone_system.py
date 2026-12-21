"""All 1728 living drones (axes A, B, C, D, E, G) live the same year, 20 drones each, plus two ordinary
drones on rules. See docs/2026-12-18-living-thing-system.md for what every variant means in the model.

Run:  python drone_system.py [drones_per_gene] [days]
Writes experiments/drone_system_result.txt
"""
import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import hover_power, usable_frac  # noqa: E402

HOVER = hover_power(1.0, 4 * np.pi * 0.127 ** 2)
SPEED, BASE_W, NEURON_W = 10.0, 2.0, 0.04
HEAT_CAP, UA_OPEN, UA_BOX, UA_VENT, VENT_ON = 400.0, 0.8, 0.25, 0.8, 30.0
DT, MAX_STEPS = 20.0, 200
LOST_COST_H = 20.0
LOSS_CURVE = np.array([(-20, 0.25), (-10, 0.15), (0, 0.10), (10, 0.06), (25, 0.04), (60, 0.04)])

NEURONS = {0: 0, 1: 16, 2: 32, 3: 36, 4: 36}
NET_HEAT_TO_BATTERY_D2 = {0: 0.0, 1: 0.3, 2: 0.4, 3: 0.17, 4: 0.17}
LINK_W = {1: 0.0, 2: 0.5, 3: 0.3}
MAIN_WH = {1: 60.0, 2: 45.0, 3: 54.0 * 0.6}
PARTS_WH = {1: 0.0, 2: 5.0, 3: 54.0 * 0.4}
MAIN_MASS_SHARE = {1: 1.0, 2: 0.75, 3: 0.6}


def loss_frac(t):
    return np.interp(t, LOSS_CURVE[:, 0], LOSS_CURVE[:, 1])


def genes():
    g = [dict(A=a, B=b, C=c, D=d, E=e, G=l, reserve=0.0)
         for a, b, c, d, e, l in itertools.product((1, 2, 3, 4), (1, 2, 3), (1, 2, 3, 4), (1, 2, 3, 4),
                                                   (1, 2, 3), (1, 2, 3))]
    # ordinary drones: no net, one battery, heat thrown away, one cable
    g += [dict(A=0, B=1, C=1, D=1, E=1, G=1, reserve=0.15), dict(A=0, B=1, C=1, D=1, E=1, G=1, reserve=0.35)]
    return g


def run(F=20, life=400, seed=0):
    gs = genes()
    NG = len(gs)
    M = NG * F
    grp = np.repeat(np.arange(NG), F)
    col = lambda k: np.repeat(np.array([g[k] for g in gs]), F)  # noqa: E731
    A, B, C, D, E, Gl, RES = col("A"), col("B"), col("C"), col("D"), col("E"), col("G"), col("reserve")
    brainy = A > 0
    world = np.random.default_rng(1000 + seed)
    rng = np.random.default_rng(seed)

    neurons = np.vectorize(NEURONS.get)(A).astype(float)
    p_net = neurons * NEURON_W + np.vectorize(LINK_W.get)(Gl) + np.where(D >= 3, 0.2, 0.0)
    p_net = np.where(brainy, p_net, 0.0)
    share_d2 = np.vectorize(NET_HEAT_TO_BATTERY_D2.get)(A)
    main_nom = np.vectorize(MAIN_WH.get)(E)
    parts_nom = np.vectorize(PARTS_WH.get)(E)
    heat_cap = HEAT_CAP * np.vectorize(MAIN_MASS_SHARE.get)(E)
    wire = np.where(E == 3, 0.97, 1.0)

    def new_body(ids):
        cf[ids] = rng.normal(1, 0.06, ids.size)
        ef[ids] = rng.normal(1, 0.05, ids.size)
        health[ids] = 1.0
        dmg[ids] = 1.0

    cf, ef, health, dmg = (np.ones(M) for _ in range(4))
    new_body(np.arange(M))
    n_own = np.zeros(M)
    n_inh = np.zeros(M)
    knows_own = np.zeros(M, bool)
    knows_inh = np.zeros(M, bool)
    fleet_n = np.zeros(NG)
    fleet_knows = np.zeros(NG, bool)

    survey = np.zeros(NG)
    lost_n = np.zeros(NG)
    lost_why = {k: np.zeros(NG) for k in ("empty", "bus", "body")}

    for day in range(life):
        c = np.cos(2 * np.pi * day / life)
        snap = -10.0 if (c < 0 and world.random() < 0.08) else 0.0
        tile = lambda x: np.tile(x, NG)  # noqa: E731
        amb = tile(5 + 15 * c + world.normal(0, 4) + snap + world.normal(0, 2, F))
        wind = tile(np.abs(world.normal(0.05 + 0.15 * (1 - c) / 2, 0.05, F)))
        wind_ret = np.maximum(0, wind + tile(world.normal(0, 0.06, F)))
        dist = tile(world.uniform(1000, 3000, F))
        hit = tile((day >= 150) & (world.random(F) < 0.04))
        hit_at = np.where(hit, tile(world.uniform(0, 1800, F)), np.inf)
        hit_type = tile(world.choice(4, F, p=[0.4, 0.2, 0.2, 0.2]))   # pack, bus, body, arm
        hit_f = tile(world.uniform(0.1, 0.3, F))
        mission_eps = rng.normal(0, 1, M)

        Cm = main_nom * health * dmg * cf * 3600
        Cp = parts_nom * health * cf * 3600
        Em, Ep = Cm.copy(), Cp.copy()
        T = amb.copy()
        bus_ok = np.ones(M, bool)
        unseen = np.zeros(M)                      # energy lost that an A1 net has not noticed, J
        consumed = np.zeros(M)
        cap_meas = (Cm + Cp) / 3600 * (1 + rng.normal(0, 0.03, M))
        pos = np.zeros(M)
        phase = np.zeros(M, int)                  # 0 out 1 survey 2 home 3 landed 4 lost
        why = np.zeros(M, int)                    # 1 empty 2 bus 3 body
        surv_s = np.zeros(M)

        # how much the net knows
        n_eff = np.select([C == 1, C == 2, C == 3, C == 4],
                          [n_own, 2 * n_own, n_own + np.minimum(0.5 * fleet_n[grp], 2000), n_own + n_inh])
        n_eff = n_eff + np.where(B == 3, 30, 0)
        sigma = (0.3 + 3.0 / np.sqrt(1 + n_eff / 5)) * np.where(A == 4, 1.3, 1.0)
        knows = np.select([C == 3, C == 4], [fleet_knows[grp] | knows_own, knows_own | knows_inh], knows_own)
        margin = np.maximum.reduce([np.full(M, 2.0), 2.5 * sigma, np.where(knows, 6.0, 0.0)])
        child = brainy & (n_eff < 10)
        use_rule = ~brainy | child
        reserve = np.where(brainy, 0.35, RES)
        bias_b1 = np.where(B == 1, (1 - cf) * (main_nom + parts_nom) * np.exp(-n_own / 10), 0.0)

        for step in range(MAX_STEPS):
            fly = phase < 3
            if not fly.any():
                break
            t = step * DT
            h = fly & (t >= hit_at)
            if h.any():
                hit_at[h] = np.inf
                knows_own[h] = True
                fleet_knows[np.unique(grp[h])] = True
                pk = h & (hit_type == 0)
                lostE = Em * hit_f
                Em = np.where(pk, Em - lostE, Em)
                Cm = np.where(pk, Cm * (1 - hit_f), Cm)
                dmg = np.where(pk, dmg * (1 - hit_f), dmg)
                unseen = np.where(pk & (A <= 1), unseen + lostE, unseen)
                bus = h & (hit_type == 1) & (Gl == 1)
                can_land = (A >= 2) & (E >= 2) & ((Ep - Cp * (1 - usable_frac(amb))) > HOVER * 60)
                phase = np.where(bus & can_land, 3, phase)
                why = np.where(bus & ~can_land, 2, why)
                phase = np.where(bus & ~can_land, 4, phase)
                body = h & (hit_type == 2)
                why = np.where(body & (A <= 1), 3, why)
                phase = np.where(body & (A <= 1), 4, phase)
                phase = np.where(body & (A == 2), 3, phase)
                phase = np.where(body & (A >= 3) & (phase < 2), 2, phase)
                arm = h & (hit_type == 3)
                phase = np.where(arm & (phase < 3), 3, phase)
                fly = phase < 3

            Tp = np.where(D >= 3, T, amb)
            um = np.maximum(0, Em - Cm * (1 - usable_frac(T))) * bus_ok
            up = np.maximum(0, Ep - Cp * (1 - usable_frac(Tp)))
            usable = um + up
            w = np.where(phase == 2, wind_ret, wind)
            shiver = np.where((D == 4) & (T < 10) & brainy, 6.0, 0.0)
            P = HOVER * (1 + w) * ef * wire + BASE_W + p_net + shiver
            # decide
            home_s = pos / SPEED
            deciding = fly & (phase <= 1)
            go_rule = cap_meas - consumed / 3600 - home_s * (HOVER + BASE_W) / 3600 < reserve * (main_nom + parts_nom)
            est = (usable + unseen) / 3600 + bias_b1 + sigma * mission_eps
            go_net = est - home_s * P * 1.1 / 3600 < margin
            go = np.where(use_rule, go_rule, go_net)
            phase = np.where(deciding & go, 2, phase)
            # energy
            share_m = np.where(usable > 0, um / np.maximum(usable, 1e-9), 0)
            dm = P * DT * share_m
            dp = P * DT * (1 - share_m)
            lm = loss_frac(T)
            Em = np.where(fly, Em - dm * (1 + lm), Em)
            Ep = np.where(fly, Ep - dp * (1 + loss_frac(Tp)), Ep)
            consumed = np.where(fly, consumed + P * DT, consumed)
            # heat
            vent = T > VENT_ON
            net_heat = np.select([D == 1, D == 2], [0.0, share_d2 * (p_net + BASE_W)], p_net + BASE_W + shiver)
            net_heat = np.where(vent, 0.0, net_heat)
            ua = np.where(D == 1, UA_OPEN, np.where(vent, UA_VENT, UA_BOX))
            T = np.where(fly, T + (dm / DT * lm + net_heat - ua * (T - amb)) * DT / heat_cap, T)
            # move
            out = phase == 0
            pos = np.where(out, pos + SPEED * DT, pos)
            phase = np.where(out & (pos >= dist), 1, phase)
            surv_s = np.where(phase == 1, surv_s + DT, surv_s)
            back = phase == 2
            pos = np.where(back, pos - SPEED * DT, pos)
            phase = np.where(back & (pos <= 0), 3, phase)
            um2 = np.maximum(0, Em - Cm * (1 - usable_frac(T)))
            up2 = np.maximum(0, Ep - Cp * (1 - usable_frac(Tp)))
            empty = (phase < 3) & (um2 + up2 <= 0)
            why = np.where(empty, 1, why)
            phase = np.where(empty, 4, phase)
        why = np.where(phase < 3, 1, why)
        lost = (phase == 4) | (phase < 3)
        np.add.at(survey, grp, surv_s / 3600)
        np.add.at(lost_n, grp, lost)
        for k, code in (("empty", 1), ("bus", 2), ("body", 3)):
            np.add.at(lost_why[k], grp, lost & (why == code))

        np.add.at(fleet_n, grp, 1.0)
        n_own += 1
        health -= 0.0005 * np.where(amb < 0, 3, 1)
        if lost.any():
            ids = np.where(lost)[0]
            n_inh[ids] = np.where(C[ids] == 4, n_own[ids] + n_inh[ids], 0)
            knows_inh[ids] = np.where(C[ids] == 4, knows_own[ids] | knows_inh[ids], False)
            n_own[ids] = 0
            knows_own[ids] = False
            new_body(ids)
    return gs, survey / F, lost_n / F, {k: v / F for k, v in lost_why.items()}


NAMES = {
    "A": {0: "no net", 1: "central brain", 2: "centre + nodes", 3: "net in every part", 4: "no centre"},
    "B": {1: "firmware after assembly", 2: "embedded while forming", 3: "embedded + innate"},
    "C": {1: "own experience", 2: "parts teach each other", 3: "fleet experience", 4: "inheritance"},
    "D": {1: "heat thrown away", 2: "heats own part", 3: "carried where needed", 4: "carried + shivering"},
    "E": {1: "one battery", 2: "battery + part stores", 3: "every part makes its own"},
    "G": {1: "one cable", 2: "wireless", 3: "nerves + hormones"},
}


def gene_code(g):
    return "ordinary" if g["A"] == 0 else "A{A}B{B}C{C}D{D}E{E}G{G}".format(**g)


if __name__ == "__main__":
    F = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    life = int(sys.argv[2]) if len(sys.argv) > 2 else 400
    gs, surv, lost, why = run(F, life)
    score = surv - LOST_COST_H * lost
    lines = [f"{len(gs) - 2} living drones + 2 ordinary, {F} drones each, {life} days",
             f"score = survey hours - {LOST_COST_H:.0f} x lost, per drone-year\n",
             "ordinary drones (rules):"]
    for i in (len(gs) - 2, len(gs) - 1):
        lines.append(f"  reserve {gs[i]['reserve']:.0%}: score {score[i]:6.1f}  survey {surv[i]:6.1f} h"
                     f"  lost {lost[i]:.2f}")
    living = np.arange(len(gs) - 2)
    order = living[np.argsort(-score[living])]
    lines.append("\nbest 10 living drones:")
    for i in order[:10]:
        lines.append(f"  {gene_code(gs[i])}: score {score[i]:6.1f}  survey {surv[i]:6.1f} h  lost {lost[i]:.2f}")
    lines.append("\nworst 3 living drones:")
    for i in order[-3:]:
        lines.append(f"  {gene_code(gs[i])}: score {score[i]:6.1f}  survey {surv[i]:6.1f} h  lost {lost[i]:.2f}"
                     f"  (empty {why['empty'][i]:.2f}, bus {why['bus'][i]:.2f}, body {why['body'][i]:.2f})")
    lines.append("\neach axis: average score of all living drones with that variant")
    for ax in "ABCDEG":
        lines.append(f"  {ax}:")
        for v, name in NAMES[ax].items():
            sel = [i for i in living if gs[i][ax] == v]
            if sel:
                lines.append(f"    {ax}{v} {name:<26} score {score[sel].mean():6.1f}  lost {lost[sel].mean():.2f}")
    text = "\n".join(lines)
    print(text)
    (Path(__file__).parent / "drone_system_result.txt").write_text(text + "\n", encoding="utf-8")
