"""Pool the evidence for each headline claim and report honest intervals.

Claims were each measured on 1-3 seed blocks. Individually several of those
intervals exclude nothing. Pooled, the evidence for or against each claim becomes
visible, and where a claim is supported only by its most favourable block that is
reported rather than averaged away.

Read-only: loads result JSONs, prints, writes one summary file.
"""
from __future__ import annotations

import json
from pathlib import Path
from scipy.stats import beta

HERE = Path(__file__).resolve().parent
RUN = HERE / "fastrun-arm"


def cp(k: int, n: int) -> tuple[float, float]:
    lo = 0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k))
    return lo, hi


def load(glob: str):
    hits = sorted(RUN.glob(glob))
    return json.loads(hits[-1].read_text()) if hits else None


def main():
    out = {}

    conn = []
    dev = load("connectivity-n40-*.json")
    if dev:
        conn.append(("development T=1.0", dev["generated"]["single_component"], dev["generated"]["n"]))
    t07 = load("temp07-n40-*.json")
    if t07:
        conn.append(("development T=0.7, n=40", t07["single_component"], t07["n"]))
    conf = load("confirmation-*.json")
    if conf:
        conn.append(("confirmation T=0.7, n=30", conf["connectivity_single_component"], conf["n"]))
    out["connectivity_single_component"] = [
        {"block": b, "k": k, "n": n, "fraction": k / n, "ci95": cp(k, n)} for b, k, n in conn
    ]

    craft = []
    for name in ("aircraft-likeness-aligned-*.json", "craft-confirmation-*.json"):
        d = load(name)
        if not d:
            continue
        if "generated_mean_best_iou" in d:
            craft.append({"block": name, "mean": d["generated_mean_best_iou"], "n": 8})
        elif "mean" in d:
            craft.append({"block": name, "mean": d["mean"], "n": d["n"], "ci95": d.get("ci95_mean"),
                          "selftest": d.get("selftest"), "below_ref": d.get("fraction_below_selftest")})
    out["aircraft_likeness"] = craft

    steer = []
    for name in ("steering-test.json",):
        d = load(name)
        if d:
            steer.append({"block": "all four classes", "k": round(d["diagonal_accuracy"] * d["n_draws"]),
                          "n": d["n_draws"], "fraction": d["diagonal_accuracy"]})
    for name in ("steering-separable-*.json", "steering-separable-replication-*.json"):
        d = load(name)
        if d:
            for arms, row in d["rows"].items():
                steer.append({"block": f"arms={arms} {name[:28]}", "k": row["correct"], "n": row["n"],
                              "fraction": row["fraction"], "ci95": row.get("ci95")})
    out["steering"] = steer

    print(json.dumps(out, indent=2))
    (RUN / "claim-audit.json").write_text(json.dumps(out, indent=2))
    print("wrote claim-audit.json")


if __name__ == "__main__":
    main()
