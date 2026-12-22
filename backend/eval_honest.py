"""
eval_honest.py  --  tick-level evaluation of the Market Manipulation Detection backend.

Put this file in  backend/  (next to the  app/  folder) and run:

    python eval_honest.py                # full run (about 5-15 min on a laptop)
    python eval_honest.py --reps 4       # quicker run

What it does differently from the dashboard's /api/evaluation endpoint
----------------------------------------------------------------------
1. It scores every tick with the scenario label HIDDEN from the detectors
   (the tick's `meta` is emptied before `score_tick`), so the "ground-truth
   boost" in risk_scorer.py (+40 + 20*progress) and the scenario-to-alert-type
   mapping are NOT applied. Detectors only see price, volume and trades.
   (Use --with-boost to reproduce the old behaviour for comparison.)
2. It compares predictions with labels TICK BY TICK (a tick is positive if it
   lies inside an injected manipulation window), instead of comparing counts.
3. It reports, per manipulation type: confusion matrix, precision, recall, F1,
   false-positive rate, event-level detection rate and detection delay.
4. It reports, per detector and for the ensemble, ROC-AUC and precision/recall/F1
   at the same threshold (score >= 60), so the "ensemble beats single
   detectors" claim can be checked with identical metrics.
5. It measures per-tick latency of score_tick, alert latency and throughput.

It never sends e-mail, never touches your Postgres/Neo4j (it forces the SQLite
and in-memory fallbacks inside a temporary folder) and never calls the
Twelve Data API (synthetic ticks only, seeded for repeatability).

Outputs (written next to this file):  eval_results.json, eval_ticks.csv
"""
import argparse
import csv
import json
import os
import random
import sys
import tempfile
import time
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

ap = argparse.ArgumentParser()
ap.add_argument("--reps", type=int, default=8, help="injections per scenario type")
ap.add_argument("--length", type=int, default=15, help="ticks per injected scenario")
ap.add_argument("--gap", type=int, default=15, help="normal polls after each scenario")
ap.add_argument("--warmup", type=int, default=120, help="normal polls before testing")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--threshold", type=float, default=60.0, help="alert threshold (HIGH)")
ap.add_argument("--with-boost", action="store_true",
                help="DO NOT hide the label (reproduces the old, boosted behaviour)")
ap.add_argument("--smoke", action="store_true",
                help="developer test only: stub torch-based modules (numbers are meaningless)")
args = ap.parse_args()

random.seed(args.seed)
np.random.seed(args.seed)

WORK = tempfile.mkdtemp(prefix="mmd_eval_")
os.chdir(WORK)  # model files / sqlite db go to a throw-away folder

if args.smoke:
    def _stub(name, **attrs):
        m = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(m, k, v)
        sys.modules[name] = m
        return m
    _stub("app.ml.finbert", score_ticker_sentiment=lambda t, headlines=None: -0.2)
    _stub("app.ml.lstm_autoencoder",
          lstm_anomaly_score=lambda t, h: float(min(100, abs(np.random.randn()) * 20)),
          train_and_save=lambda t, h: False)
    _stub("app.ml.gnn", load_or_train_gnn=lambda e: (None, None, None),
          gnn_network_score=lambda m, d, i, ids: float(np.random.rand() * 30))
    for n in ("neo4j", "psycopg", "dotenv", "requests"):
        try:
            __import__(n)
        except Exception:
            _stub(n, GraphDatabase=types.SimpleNamespace(driver=lambda *a, **k: (_ for _ in ()).throw(RuntimeError("stub"))),
                  connect=lambda *a, **k: (_ for _ in ()).throw(RuntimeError("stub")),
                  load_dotenv=lambda *a, **k: None, get=lambda *a, **k: (_ for _ in ()).throw(RuntimeError("stub")))
else:
    try:
        import torch
        torch.manual_seed(args.seed)
    except Exception:
        pass

import app.db.postgres as pg          # noqa: E402
pg.USE_SQLITE = True                  # never touch a real Postgres
from app.db import neo4j_client       # noqa: E402
neo4j_client.USE_MEMORY_GRAPH = True  # never touch a real Neo4j
neo4j_client.driver = None
from app.ingestion.feed import market_feed   # noqa: E402
from app.ml import risk_scorer               # noqa: E402
from app.ml.lstm_autoencoder import train_and_save   # noqa: E402
from app.core.config import TICKER_DISPLAY           # noqa: E402

risk_scorer.notify_authorized_person = lambda *a, **k: None   # no e-mail
market_feed._fetch_twelve_data = lambda: None                  # synthetic ticks only

pg.init_schema()
conn = pg.get_connection()

DETECTORS = ["temporal", "sentiment", "network", "lstm", "reputation", "vwap", "volume_z"]
SCENARIOS = ["pump_and_dump", "insider_trading", "spoofing", "layering"]
DISPLAYS = list(TICKER_DISPLAY.values())

records = []     # one row per scored tick
poll_no = 0
window_id = 0


def maybe_retrain():
    """Mirror main.polling_loop: retrain LSTM on label-free ticks every 20 polls."""
    if poll_no % 20 == 0:
        for tk, hist in market_feed.tick_history.items():
            train_and_save(tk, [t for t in hist if not t["meta"].get("scenario")])


def do_poll(record, win=None):
    global poll_no
    ticks = market_feed.poll(conn)
    for tick in ticks:
        history = market_feed.tick_history[tick["ticker"]]
        label = tick["meta"].get("scenario")          # ground truth (None = normal)
        scored = tick if args.with_boost else {**tick, "meta": {}}
        t0 = time.perf_counter()
        res = risk_scorer.score_tick(conn, scored, history)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if record:
            row = {"poll": poll_no, "ticker": tick["ticker"], "label": label or "normal",
                   "window": win if label else "", "latency_ms": round(dt_ms, 3),
                   "composite": res["composite"], "risk": res["risk"]}
            for d in DETECTORS:
                row[d] = res.get(d, 0.0)
            records.append(row)
    poll_no += 1
    maybe_retrain()


print(f"[eval] warm-up: {args.warmup} polls (no scenarios) ...", flush=True)
for _ in range(args.warmup):
    do_poll(False)

print(f"[eval] testing: {args.reps} x {len(SCENARIOS)} injections, "
      f"{args.length} ticks each, mode={'WITH boost (old)' if args.with_boost else 'label hidden (honest)'}",
      flush=True)
plan = SCENARIOS * args.reps
random.shuffle(plan)
t_start = time.perf_counter()
for i, sc in enumerate(plan, 1):
    window_id += 1
    tk = random.choice(DISPLAYS)
    market_feed.inject_scenario(tk, sc, args.length)
    for _ in range(args.length):
        do_poll(True, win=window_id)
    for _ in range(args.gap):
        do_poll(True)
    if i % 8 == 0:
        print(f"[eval]   {i}/{len(plan)} injections done", flush=True)
total_s = time.perf_counter() - t_start

# ---------------------------------------------------------------- metrics
from sklearn.metrics import roc_auc_score   # noqa: E402

thr = args.threshold


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return round(p, 4), round(r, 4), round(f, 4)


normal = [r for r in records if r["label"] == "normal"]
out = {"mode": "with_boost" if args.with_boost else "label_hidden", "seed": args.seed,
       "threshold": thr, "n_ticks": len(records), "n_normal": len(normal),
       "n_positive": len(records) - len(normal), "n_injections": len(plan),
       "injection_length": args.length}

per = {}
for sc in SCENARIOS + ["ALL"]:
    pos = [r for r in records if (r["label"] != "normal" if sc == "ALL" else r["label"] == sc)]
    tp = sum(1 for r in pos if r["composite"] >= thr)
    fn = len(pos) - tp
    fp = sum(1 for r in normal if r["composite"] >= thr)
    tn = len(normal) - fp
    p, rc, f = prf(tp, fp, fn)
    wins = {}
    for r in pos:
        wins.setdefault(r["window"], []).append(r)
    detected, delays = 0, []
    for w, rows in wins.items():
        rows = sorted(rows, key=lambda x: x["poll"])
        hit = [k for k, x in enumerate(rows) if x["composite"] >= thr]
        if hit:
            detected += 1
            delays.append(hit[0])
    per[sc] = {"TP": tp, "FP": fp, "FN": fn, "TN": tn, "precision": p, "recall": rc, "F1": f,
               "FPR": round(fp / len(normal), 4) if normal else 0.0,
               "events": len(wins), "events_detected": detected,
               "event_recall": round(detected / len(wins), 4) if wins else 0.0,
               "mean_delay_ticks": round(float(np.mean(delays)), 2) if delays else None}
out["per_scenario"] = per

y = np.array([0 if r["label"] == "normal" else 1 for r in records])
abl = {}
for name in DETECTORS + ["composite"]:
    s = np.array([r[name] for r in records], dtype=float)
    try:
        auc = round(float(roc_auc_score(y, s)), 4)
    except Exception:
        auc = None
    flag = s >= thr
    tp = int(np.sum(flag & (y == 1)))
    fp = int(np.sum(flag & (y == 0)))
    fn = int(np.sum(~flag & (y == 1)))
    p, rc, f = prf(tp, fp, fn)
    abl[name] = {"ROC_AUC": auc, "precision": p, "recall": rc, "F1": f, "TP": tp, "FP": fp, "FN": fn}
out["ablation"] = abl

lat = np.array([r["latency_ms"] for r in records])
alert_lat = np.array([r["latency_ms"] for r in records if r["composite"] >= thr])
out["latency_ms"] = {
    "mean": round(float(lat.mean()), 2), "median": round(float(np.median(lat)), 2),
    "p95": round(float(np.percentile(lat, 95)), 2), "p99": round(float(np.percentile(lat, 99)), 2),
    "max": round(float(lat.max()), 2),
    "alert_ticks_mean": round(float(alert_lat.mean()), 2) if len(alert_lat) else None,
    "alert_ticks_p95": round(float(np.percentile(alert_lat, 95)), 2) if len(alert_lat) else None,
    "throughput_ticks_per_s": round(len(records) / (lat.sum() / 1000.0), 2),
    "wall_clock_s": round(total_s, 1)}

with open(os.path.join(HERE, "eval_results.json"), "w") as fh:
    json.dump(out, fh, indent=2)
with open(os.path.join(HERE, "eval_ticks.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(records[0].keys()))
    w.writeheader()
    w.writerows(records)

print("\n=== PER SCENARIO (tick level, threshold %.0f) ===" % thr)
print("%-16s %5s %5s %5s %6s %6s %6s %6s  %s" % ("scenario", "TP", "FP", "FN", "prec", "rec", "F1", "FPR", "events det./total (mean delay)"))
for k, v in per.items():
    print("%-16s %5d %5d %5d %6.3f %6.3f %6.3f %6.3f  %d/%d (%s)" % (
        k, v["TP"], v["FP"], v["FN"], v["precision"], v["recall"], v["F1"], v["FPR"],
        v["events_detected"], v["events"], v["mean_delay_ticks"]))
print("\n=== ENSEMBLE vs SINGLE DETECTORS ===")
print("%-12s %8s %6s %6s %6s" % ("detector", "ROC_AUC", "prec", "rec", "F1"))
for k, v in abl.items():
    print("%-12s %8s %6.3f %6.3f %6.3f" % (k, v["ROC_AUC"], v["precision"], v["recall"], v["F1"]))
print("\n=== LATENCY (ms per tick, score_tick) ===")
print(json.dumps(out["latency_ms"], indent=2))
print("\nSaved eval_results.json and eval_ticks.csv in", HERE)
print("Send me eval_results.json (the numbers I put in the paper come ONLY from this file).")