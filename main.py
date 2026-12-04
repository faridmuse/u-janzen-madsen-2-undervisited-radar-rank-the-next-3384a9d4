"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads one snapshot from $MAKEFUN_INPUT_DIR/<id>.in (default /input) and writes
{"ranked": [...]} to $MAKEFUN_OUTPUT_DIR/<id>.out (default /output).

Method: a small logistic forecaster fitted on the 12 public practice snapshots.
Per game it scores sustained, spike-adjusted growth (log-linear trend of daily
visits, recent momentum, spike penalties), staying power (favorites share and
session length), level versus the visits still needed to reach 100k, and age
(games older than 60 days never broke out in the practice data). A week-level
platform drift, measured from the established (25k+ visits) games, scales
every game's odds: viral weeks lift all growers, dead weeks suppress them.
The shortlist length is chosen to maximise the expected NDCG-style score
under a Poisson model of how many breakouts the week holds, so quiet weeks
get short lists and dead weeks get an empty list.
Standard library only, fully deterministic, no network, no clock.
"""
import json
import math
import os

# --- fitted constants (logistic regression on the 12 practice snapshots) ---
# X order: [log_last3, slope, momentum, spike, spike_hi, spike_max, fav,
#           sess/10, log_age, old60, level_ratio, nnz/14, -resid_std,
#           log_visits, single_day, log_first_day, launch_rise,
#           proj_ratio, young_slope, drift, drift_mom, all_drift,
#           slope*drift*50, log_last3*drift*50, level_ratio*drift*50]
# MU/SD standardise X[1:] (X[0] is the constant 1); W[0] is the intercept.
W = [-4.8277, 0.4325, 0.6434, -0.0011, 0.238, -0.1538, -0.0877, 0.3953, 0.3194, 0.3439, 0.0, 0.3932, -0.0619, 0.9853, 0.3031, 0.6185, -0.0644, 0.0777, 0.6507, -0.23, 0.2366, -0.1342, 0.1657, 0.2494, 0.2563, -0.187]
MU = [5.2776, 0.0137, 0.9163, 0.57, 0.3202, 1.0194, 0.0531, 1.3904, 2.6949, 0.0, -2.7783, 0.7642, -0.1726, 7.8543, 0.0357, 5.1764, 0.0114, -2.6448, -0.0006, -0.0009, -0.0188, 0.0013, 0.0324, -0.2279, 0.1226]
SD = [1.2207, 0.119, 2.0209, 1.2402, 0.8534, 1.0377, 0.0305, 0.7799, 0.9061, 1.0, 1.2548, 0.3337, 0.1725, 1.3491, 0.1855, 1.3858, 0.1201, 1.6549, 0.0864, 0.019, 0.0633, 0.0195, 0.1128, 5.1279, 2.9364]
# drift adjustment: logit += DRIFT_A * (drift - DRIFT_B)
DRIFT_A = 50.0
DRIFT_B = -0.02
# games older than this never broke out in the practice data
MAX_AGE = 60

WT = [1.0 / math.log2(i + 2) for i in range(10)]


def _log(x):
    return math.log(x) if x > 0 else 0.0


def week_feats(games):
    est = [g for g in games if g.get("visits", 0) >= 25000]
    def med_slope(gs):
        ss = []
        for g in gs:
            d = g.get("daily_visits") or []
            pts = [(i, _log(v)) for i, v in enumerate(d) if v > 0]
            if len(pts) >= 2:
                mx = sum(p[0] for p in pts) / len(pts)
                my = sum(p[1] for p in pts) / len(pts)
                den = sum((p[0] - mx) ** 2 for p in pts)
                if den:
                    ss.append(sum((p[0] - mx) * (p[1] - my) for p in pts) / den)
        ss.sort()
        return ss[len(ss) // 2] if ss else 0.0
    def med_mom(gs):
        ms = []
        for g in gs:
            d = g.get("daily_visits") or []
            l3 = sum(d[-3:]) / 3.0 if d else 0.0
            p3 = sum(d[-6:-3]) / 3.0 if len(d) >= 6 else 0.0
            ms.append(math.log((l3 + 1.0) / (p3 + 1.0)))
        ms.sort()
        return ms[len(ms) // 2] if ms else 0.0
    return med_slope(est), med_mom(est), med_slope(games)


def game_feats(g):
    d = g.get("daily_visits") or []
    n = len(d)
    nz = [v for v in d if v > 0]
    nnz = len(nz)
    last3 = sum(d[-3:]) / 3.0 if d else 0.0
    last = d[-1] if d else 0
    pts = [(i, _log(v)) for i, v in enumerate(d) if v > 0]
    if len(pts) >= 2:
        mx = sum(p[0] for p in pts) / len(pts)
        my = sum(p[1] for p in pts) / len(pts)
        den = sum((p[0] - mx) ** 2 for p in pts)
        slope = sum((p[0] - mx) * (p[1] - my) for p in pts) / den if den else 0.0
        resid = [p[1] - (my + slope * (p[0] - mx)) for p in pts]
        rstd = math.sqrt(sum(r * r for r in resid) / len(resid))
    else:
        slope = 0.0
        rstd = 0.0
    prev3 = sum(d[-6:-3]) / 3.0 if n >= 6 else (sum(d[:-3]) / max(1, n - 3))
    mom = math.log((last3 + 1.0) / (prev3 + 1.0))
    base = sorted(v for v in (d[:-3] if n > 3 else d) if v > 0)
    med = base[len(base) // 2] if base else 1
    spike = math.log((last + 1.0) / (med + 1.0))
    spike_max = math.log((max(d) + 1.0) / (med + 1.0)) if d else 0.0
    visits = g.get("visits", 0)
    fav = g.get("favorites", 0) / max(1, visits)
    sess = g.get("avg_session_min", 0) or 0
    age = g.get("days_since_release", 1) or 1
    need_daily = (100000 - visits) / 30.0
    level_ratio = math.log((last3 + 1.0) / (need_daily + 1.0))
    launch_rise = math.log(nz[-1] / nz[0]) / max(1, len(nz) - 1) if len(nz) >= 2 else 0.0
    # projected 30-day visits from a shrunk, capped growth rate
    shrink = len(nz) / (len(nz) + 3.0)
    s = max(-0.2, min(0.08, slope * shrink))
    r = math.exp(s)
    if abs(r - 1.0) > 1e-9:
        proj = last3 * (r ** 31 - r) / (r - 1.0)
    else:
        proj = last3 * 30.0
    proj_ratio = math.log((proj + 1.0) / (100000 - visits + 1.0))
    young_slope = slope if age <= 7 else 0.0
    return [
        1.0,
        math.log(last3 + 1.0),
        slope,
        mom,
        min(spike, 3.0),
        max(0.0, spike - 3.0),
        min(spike_max, 3.0),
        fav,
        sess / 10.0,
        math.log(age + 1.0),
        1.0 if age > MAX_AGE else 0.0,
        level_ratio,
        nnz / 14.0,
        -rstd,
        math.log(visits + 1.0),
        1.0 if nnz == 1 else 0.0,
        math.log((nz[0] if nz else 0) + 1.0),
        launch_rise,
        proj_ratio,
        young_slope,
    ]


def predict(f, wk):
    x = f + [wk[0], wk[1], wk[2], f[2] * wk[0] * 50.0, f[1] * wk[0] * 50.0, f[11] * wk[0] * 50.0]
    z = W[0]
    for i in range(25):
        z += W[i + 1] * (x[i + 1] - MU[i]) / SD[i]
    if z > 30.0:
        z = 30.0
    elif z < -30.0:
        z = -30.0
    return 1.0 / (1.0 + math.exp(-z))


def choose_k(probs):
    """probs: [(p, id)] sorted desc. Pick k maximising expected NDCG score,
    with the number of breakouts N ~ Poisson(sum p). k=0 is the empty list."""
    total = sum(p for p, _ in probs)
    pmf = [math.exp(-total)]
    for n in range(1, 26):
        pmf.append(pmf[-1] * total / n)
    best_k, best_ev = 0, pmf[0]
    top = probs[:10]
    for k in range(1, 11):
        if k > len(top):
            break
        num = sum(p * WT[i] for i, (p, _) in enumerate(top[:k]))
        ev = 0.0
        for n, pn in enumerate(pmf):
            if n == 0:
                continue
            den = sum(WT[:min(max(k, n), 10)])
            ev += pn * num / den
        if ev > best_ev:
            best_ev, best_k = ev, k
    return best_k


def main():
    os.umask(0o022)
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = []
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        names = []
    ins = [nm for nm in names if nm.endswith(".in")] or names
    if not ins:
        return
    in_name = ins[0]
    with open(os.path.join(in_dir, in_name), "r", encoding="utf-8") as fh:
        snap = json.load(fh)
    games = snap.get("games", []) if isinstance(snap, dict) else []
    wk = week_feats(games)
    drift = wk[0]
    scored = []
    for g in games:
        try:
            visits = g.get("visits", 0)
            gid = g.get("id")
        except AttributeError:
            continue
        if visits >= 25000 or not gid:
            continue
        if (g.get("days_since_release", 1) or 1) > MAX_AGE:
            continue
        f = game_feats(g)
        if not any(v > 0 for v in (g.get("daily_visits") or [])):
            continue
        p = predict(f, wk)
        # week drift shifts every game's log-odds
        lo = math.log(p / (1.0 - p)) + DRIFT_A * (drift - DRIFT_B) if 0.0 < p < 1.0 else 0.0
        lo = max(-30.0, min(30.0, lo))
        p = 1.0 / (1.0 + math.exp(-lo))
        if p > 0.0:
            scored.append((p, gid))
    scored.sort(key=lambda t: (-t[0], t[1]))
    k = choose_k(scored)
    ranked = [gid for _, gid in scored[:k]]
    os.makedirs(out_dir, exist_ok=True)
    out_name = in_name[:-3] + ".out" if in_name.endswith(".in") else in_name + ".out"
    out_path = os.path.join(out_dir, out_name)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"ranked": ranked}, fh)
        fh.write("\n")
    try:
        os.chmod(out_path, 0o644)
    except OSError:
        pass


if __name__ == "__main__":
    main()
