"""Build Order Step 1 — scan Kelvins CSVs, score events for three regimes. Stdlib only."""
import csv
from collections import defaultdict
from pathlib import Path

BASE = Path(r"C:\Users\Shadow Knight\Desktop\AI ASSIGNMENT\kelvins_competition_data")
FILES = [BASE / "test_data.csv", BASE / "test_data_private.csv"]

def f(x):
    try:
        return float(x) if x not in ("", None) else None
    except ValueError:
        return None

# rows_by_event[event_id] = list of dicts sorted by descending time_to_tca
rows_by_event = defaultdict(list)
total = 0
for path in FILES:
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            eid = int(row["event_id"])
            rows_by_event[eid].append({
                "time_to_tca": f(row["time_to_tca"]),
                "risk": f(row.get("risk") or row.get("true_risk")),
                "miss_distance": f(row["miss_distance"]),
                "t_sigma_t": f(row["t_sigma_t"]),
                "c_sigma_t": f(row["c_sigma_t"]),
                "mission_id": row["mission_id"],
                "t_j2k_sma": f(row["t_j2k_sma"]),
                "t_j2k_inc": f(row["t_j2k_inc"]),
                "c_object_type": row["c_object_type"],
            })
            total += 1

for eid in rows_by_event:
    rows_by_event[eid].sort(key=lambda r: -r["time_to_tca"])

print(f"Loaded {total:,} CDMs across {len(rows_by_event):,} events")

summaries = []
for eid, rows in rows_by_event.items():
    if len(rows) < 4:
        continue
    risks = [r["risk"] for r in rows if r["risk"] is not None]
    misses = [r["miss_distance"] for r in rows if r["miss_distance"] is not None]
    sigs = [r["t_sigma_t"] for r in rows if r["t_sigma_t"] is not None]
    if not risks or not misses:
        continue
    summaries.append({
        "event_id": eid,
        "n_cdm": len(rows),
        "first_tca": rows[0]["time_to_tca"],
        "last_tca": rows[-1]["time_to_tca"],
        "first_risk": risks[0],
        "last_risk": risks[-1],
        "max_risk": max(risks),
        "risk_delta": risks[-1] - risks[0],
        "final_miss": misses[-1],
        "min_miss": min(misses),
        "first_sigma": sigs[0] if sigs else None,
        "last_sigma": sigs[-1] if sigs else None,
        "sigma_ratio": (sigs[0] / sigs[-1]) if (sigs and sigs[-1] and sigs[-1] > 0) else None,
        "sma": rows[-1]["t_j2k_sma"],
        "inc": rows[-1]["t_j2k_inc"],
        "c_type": rows[-1]["c_object_type"],
    })

def show(rows, cols, n=8):
    hdr = " ".join(f"{c:>12}" for c in cols)
    print(hdr); print("-" * len(hdr))
    for r in rows[:n]:
        print(" ".join(f"{r[c]:>12.3f}" if isinstance(r[c], float) else f"{str(r[c]):>12}" for c in cols))

print("\n" + "="*100)
print("REGIME 1: High-risk escalation (risk grows; final_risk > -4, started below -6)")
print("="*100)
r1 = [s for s in summaries if s["first_risk"] < -6 and s["last_risk"] > -4]
r1.sort(key=lambda s: -s["risk_delta"])
show(r1, ["event_id","n_cdm","first_risk","last_risk","risk_delta","final_miss","min_miss","c_type"])

print("\n" + "="*100)
print("REGIME 2: Low miss, stable HIGH risk (final_risk > -5, |risk_delta| < 1.5, final_miss < 500 m)")
print("="*100)
r2 = [s for s in summaries if s["last_risk"] > -5 and abs(s["risk_delta"]) < 1.5 and s["final_miss"] < 500]
r2.sort(key=lambda s: -s["last_risk"])
show(r2, ["event_id","n_cdm","first_risk","last_risk","risk_delta","final_miss","min_miss","c_type"])

print("\n" + "="*100)
print("REGIME 3: Alarming→benign (first_risk > -5, last_risk < -7, t_sigma_t shrinks >1.5x)")
print("="*100)
r3 = [s for s in summaries if s["first_risk"] > -5 and s["last_risk"] < -7 and s["sigma_ratio"] and s["sigma_ratio"] > 1.5]
r3.sort(key=lambda s: s["risk_delta"])
show(r3, ["event_id","n_cdm","first_risk","last_risk","risk_delta","sigma_ratio","final_miss","c_type"])

print("\n" + "="*100)
print("Event 538 trajectory (handoff called out as candidate R1):")
print("="*100)
if 538 in rows_by_event:
    print(f"{'tca_days':>10} {'risk':>10} {'miss_m':>12} {'t_sig_t':>10} {'c_sig_t':>10}")
    for r in rows_by_event[538]:
        print(f"{r['time_to_tca']:>10.3f} {r['risk']:>10.3f} {r['miss_distance']:>12.1f} "
              f"{(r['t_sigma_t'] or 0):>10.1f} {(r['c_sigma_t'] or 0):>10.1f}")
