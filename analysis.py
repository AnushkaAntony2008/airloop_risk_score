"""
AirLoop Broadband: customer segments and a transparent churn-risk score.

Reproducible: run `python analysis.py` from the project folder. Same inputs and
same rules always give the same outputs (no random steps except a fixed seed).

Inputs  (data/):  airloop_customers_clean.csv, usage_monthly.csv, edge_cases.csv
Outputs (outputs/): scored_customers.csv, segment_table.csv, validation.csv,
                    edge_cases_scored.csv, results.json
"""
import json
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "outputs")
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. The scoring rules (the single source of truth; the workbook copies these)
# ---------------------------------------------------------------------------
RULES = [
    # id, feature, condition in words, points
    ("R1", "Contract", "Month-to-month contract", 2),
    ("R2", "Tenure", "Tenure 6 months or less", 3),
    ("R3", "Payment method", "Pays by cash", 2),
    ("R4", "Late payments (12m)", "1 late payment: +1; 2: +2; 3 or more: +3", "1-3"),
    ("R5", "Support tickets (90d)", "2 or 3 tickets: +2; 4 or more: +4", "2-4"),
    ("R6", "Speed test", "Speed test 70% or below", 2),
]
MAX_POINTS = 2 + 3 + 2 + 3 + 4 + 2  # 16

# Bands on total points
BANDS = [("Low", 0, 4), ("Medium", 5, 7), ("High", 8, 99)]
BAND_ACTION = {
    "High": "Call first (about 176 customers a month). Offer the retention package and fix any open service problem.",
    "Medium": "Call next, highest points first, until the monthly call list reaches 300.",
    "Low": "No proactive call. Keep on standard service messages and re-score monthly.",
    "Review": "Do not score automatically. A person checks the record and fixes the bad field.",
}

CONTRACT_ALIASES = {
    "month-to-month": "Month-to-month", "month to month": "Month-to-month",
    "monthly": "Month-to-month", "m2m": "Month-to-month",
    "one year": "One year", "1 year": "One year", "1-year": "One year",
    "two year": "Two year", "2 year": "Two year", "2-year": "Two year",
}
PAYMENTS = {"UPI AutoPay", "Card AutoPay", "Net banking", "Cash"}
VALID_RANGE = {  # impossible values are rejected, not scored
    "tenure_months": (0, 240),
    "support_tickets_90d": (0, 90),
    "late_payments_12m": (0, 12),
    "speed_test_pct": (0, 200),
}


def clean_record(rec):
    """Return (clean dict, list of problems). Blanks and bad values become problems."""
    problems = []
    out = {}
    # contract: tidy the label, map aliases
    raw = rec.get("contract")
    if pd.isna(raw) or str(raw).strip() == "":
        problems.append("contract blank")
        out["contract"] = None
    else:
        key = str(raw).strip().lower()
        if key in CONTRACT_ALIASES:
            out["contract"] = CONTRACT_ALIASES[key]
            if str(raw).strip() not in CONTRACT_ALIASES.values():
                problems.append(f"contract label '{raw}' mapped to {out['contract']}")
        else:
            problems.append(f"contract label '{raw}' not recognised")
            out["contract"] = None
    # payment method
    raw = rec.get("payment_method")
    if pd.isna(raw) or str(raw).strip() == "":
        problems.append("payment method blank")
        out["payment_method"] = None
    elif str(raw).strip() not in PAYMENTS:
        problems.append(f"payment method '{raw}' not recognised")
        out["payment_method"] = None
    else:
        out["payment_method"] = str(raw).strip()
    # numeric fields
    for field, (lo, hi) in VALID_RANGE.items():
        raw = rec.get(field)
        if pd.isna(raw):
            problems.append(f"{field} blank")
            out[field] = None
            continue
        try:
            val = float(raw)
        except (TypeError, ValueError):
            problems.append(f"{field} '{raw}' not a number")
            out[field] = None
            continue
        if not (lo <= val <= hi):
            problems.append(f"{field} {raw} outside valid range {lo}-{hi}")
            out[field] = None
        else:
            out[field] = int(val)
    return out, problems


def points_breakdown(c):
    """Points for each rule for a cleaned record. Assumes the record has no missing fields."""
    p = {}
    p["R1"] = 2 if c["contract"] == "Month-to-month" else 0
    p["R2"] = 3 if c["tenure_months"] <= 6 else 0
    p["R3"] = 2 if c["payment_method"] == "Cash" else 0
    late = c["late_payments_12m"]
    p["R4"] = 0 if late == 0 else (1 if late == 1 else (2 if late == 2 else 3))
    t = c["support_tickets_90d"]
    p["R5"] = 0 if t <= 1 else (2 if t <= 3 else 4)
    p["R6"] = 2 if c["speed_test_pct"] <= 70 else 0
    return p


def band_for(total):
    for name, lo, hi in BANDS:
        if lo <= total <= hi:
            return name
    raise ValueError(total)


def score_record(rec):
    """Score one customer from a dict of raw fields. Returns a dict (never raises)."""
    clean, problems = clean_record(rec)
    required_ok = all(clean[k] is not None for k in
                      ["contract", "payment_method", "tenure_months",
                       "support_tickets_90d", "late_payments_12m", "speed_test_pct"])
    override = None
    if required_ok:
        pts = points_breakdown(clean)
        total = int(sum(pts.values()))
        band = band_for(total)
        # Documented override: 4+ support tickets in 90 days is High whatever the points
        # (churn 75% for these 32 customers in the file; points alone cannot reach High from this rule).
        if clean["support_tickets_90d"] >= 4 and band != "High":
            band = "High"
            override = "4+ tickets in 90 days: set to High"
    else:
        pts = {}
        total = None
        band = "Review"
    return {"points": total, "band": band, "rule_points": pts, "problems": problems, "override": override}


# ---------------------------------------------------------------------------
# 2. Load data and build behaviour features
# ---------------------------------------------------------------------------
cust = pd.read_csv(os.path.join(DATA, "airloop_customers_clean.csv"))
usage = pd.read_csv(os.path.join(DATA, "usage_monthly.csv"))
edge = pd.read_csv(os.path.join(DATA, "edge_cases.csv"), dtype={"contract": str, "payment_method": str})

cust["churned_flag"] = cust["churned"].eq("Yes").astype(int)
cust_scored = []
for rec in cust.to_dict("records"):
    cust_scored.append(score_record(rec))
cust["points"] = pd.array([r["points"] for r in cust_scored], dtype="Int64")
cust["override"] = [r["override"] for r in cust_scored]
cust["rule_points"] = [r["rule_points"] for r in cust_scored]
cust["band"] = [r["band"] for r in cust_scored]
assert cust["band"].ne("Review").all(), "clean customer file should always score"

# Usage (descriptive only, not in the score: see README and memo)
usage["month_start"] = pd.PeriodIndex(usage["month"], freq="M").to_timestamp()
usage_summary = usage.groupby("customer_id").agg(
    usage_months=("month", "size"),
    avg_data_gb=("data_gb", "mean"),
    avg_logins=("app_logins", "mean"),
).reset_index()
cust = cust.merge(usage_summary, on="customer_id", how="left")

# ---------------------------------------------------------------------------
# 3. Segments: rule-based, mutually exclusive, first match wins
# ---------------------------------------------------------------------------
SEGMENTS = [
    ("Service or payment problems", "2+ support tickets in 90 days, speed test 70% or below, or 2+ late payments in 12 months",
     lambda r: r.support_tickets_90d >= 2 or r.speed_test_pct <= 70 or r.late_payments_12m >= 2),
    ("New monthly customers", "Month-to-month, tenure 12 months or less",
     lambda r: r.contract == "Month-to-month" and r.tenure_months <= 12),
    ("Settled monthly customers", "Month-to-month, tenure over 12 months",
     lambda r: r.contract == "Month-to-month"),
    ("New committed customers", "One or two year contract, tenure 12 months or less",
     lambda r: r.tenure_months <= 12),
    ("Established committed customers", "One or two year contract, tenure over 12 months",
     lambda r: True),
]
SEG_ACTIONS = {
    "Service or payment problems": "Fix the cause first: check the line speed and open tickets, then offer a goodwill credit or a switch to card or UPI AutoPay. Test against a control group.",
    "New monthly customers": "Offer a discount for moving to a 12-month contract in the first year. Test this before rolling out.",
    "Settled monthly customers": "Offer a loyalty upgrade or a plan review, not a discount, to move them onto a longer contract.",
    "New committed customers": "Check onboarding: installation, first bill and speed in the first months.",
    "Established committed customers": "Low priority. Keep standard service messages and loyalty rewards.",
}


def segment_of(r):
    for name, _, test in SEGMENTS:
        if test(r):
            return name
    return "Unassigned"


cust["segment"] = [segment_of(r) for r in cust.itertuples()]
cust["high_value"] = cust["monthly_charges"] >= 899

seg_rows = []
for name, definition, _ in SEGMENTS:
    g = cust[cust.segment == name]
    seg_rows.append({
        "segment": name,
        "definition": definition,
        "customers": int(len(g)),
        "share_of_customers_pct": round(100 * len(g) / len(cust), 1),
        "churned": int(g.churned_flag.sum()),
        "churn_rate_pct": round(100 * g.churned_flag.mean(), 1),
        "share_of_all_churners_pct": round(100 * g.churned_flag.sum() / cust.churned_flag.sum(), 1),
        "avg_monthly_charges_inr": round(g.monthly_charges.mean()),
        "high_value_customers": int(g.high_value.sum()),
        "action": SEG_ACTIONS[name],
    })
segment_table = pd.DataFrame(seg_rows)

# ---------------------------------------------------------------------------
# 4. Validation on the real customers
# ---------------------------------------------------------------------------
def band_table(df):
    rows = []
    for b in ["Low", "Medium", "High"]:
        g = df[df.band == b]
        rows.append({
            "band": b,
            "customers": int(len(g)),
            "churned": int(g.churned_flag.sum()),
            "churn_rate_pct": round(100 * g.churned_flag.mean(), 1) if len(g) else None,
            "share_of_all_churners_pct": round(100 * g.churned_flag.sum() / df.churned_flag.sum(), 1) if df.churned_flag.sum() else None,
            "share_of_customers_pct": round(100 * len(g) / len(df), 1),
        })
    return pd.DataFrame(rows)


validation = band_table(cust)

# Within contract groups: does the score still separate churners?
within = {}
for contract in ["Month-to-month", "One year", "Two year"]:
    sub = cust[cust.contract == contract]
    within[contract] = band_table(sub).to_dict("records")

# Stability check on a fixed random 30 per cent holdout (seed 42)
rng = np.random.default_rng(42)
mask = rng.random(len(cust)) < 0.30
holdout = band_table(cust[mask]).to_dict("records")

# Monotonic check: churn must rise Low -> Medium -> High
rates = validation.set_index("band")["churn_rate_pct"]
monotonic = bool(rates["Low"] < rates["Medium"] < rates["High"])

# ---------------------------------------------------------------------------
# 5. Call list: 300 calls a month (High first, then Medium by points)
# ---------------------------------------------------------------------------
CALL_CAPACITY = 300
cust["_order_band"] = cust.band.map({"High": 0, "Medium": 1, "Low": 2})
call_list = (cust[cust.band.isin(["High", "Medium"])]
             .sort_values(["_order_band", "points", "monthly_charges", "customer_id"],
                          ascending=[True, False, False, True])
             .head(CALL_CAPACITY))
call_summary = {
    "capacity": CALL_CAPACITY,
    "high_in_list": int((call_list.band == "High").sum()),
    "medium_in_list": int((call_list.band == "Medium").sum()),
    "churners_in_list": int(call_list.churned_flag.sum()),
    "churn_rate_in_list_pct": round(100 * call_list.churned_flag.mean(), 1),
    "share_of_all_churners_reached_pct": round(100 * call_list.churned_flag.sum() / cust.churned_flag.sum(), 1),
}

# ---------------------------------------------------------------------------
# 6. Edge cases: same function, no special-casing
# ---------------------------------------------------------------------------
edge_rows = []
for rec in edge.to_dict("records"):
    res = score_record(rec)
    edge_rows.append({
        "case_id": rec["case_id"],
        "description": rec["description"],
        "points": res["points"],
        "band": res["band"],
        "problems": "; ".join(res["problems"]) if res["problems"] else "none",
        "override": res["override"] or "none",
    })
edge_scored = pd.DataFrame(edge_rows)
edge_scored["points"] = edge_scored["points"].astype("Int64")

# Evidence for each rule and tier: churn rate with the condition against without it
def _ev(label, mask):
    a = cust.churned_flag[mask]; b = cust.churned_flag[~mask]
    return {"rule": label, "n_with": int(mask.sum()),
            "rate_with": round(100 * a.mean(), 1) if len(a) else None,
            "n_without": int((~mask).sum()),
            "rate_without": round(100 * b.mean(), 1) if len(b) else None}
rule_evidence = pd.DataFrame([
    _ev("R1 Month-to-month", cust.contract.eq("Month-to-month")),
    _ev("R2 Tenure 6 months or less", cust.tenure_months <= 6),
    _ev("R3 Cash payment", cust.payment_method.eq("Cash")),
    _ev("R4 Late payments 1", cust.late_payments_12m == 1),
    _ev("R4 Late payments 2 or more", cust.late_payments_12m >= 2),
    _ev("R4 Late payments 3 or more", cust.late_payments_12m >= 3),
    _ev("R5 Tickets 2 or 3", cust.support_tickets_90d.between(2, 3)),
    _ev("R5 Tickets 4 or more", cust.support_tickets_90d >= 4),
    _ev("R6 Speed 70% or below", cust.speed_test_pct <= 70),
])

# ---------------------------------------------------------------------------
# 7. Save outputs
# ---------------------------------------------------------------------------
score_cols = ["customer_id", "contract", "tenure_months", "payment_method",
              "late_payments_12m", "support_tickets_90d", "speed_test_pct",
              "monthly_charges", "churned", "segment", "points", "band"]
cust_out = cust[score_cols].copy()
for rule in ["R1", "R2", "R3", "R4", "R5", "R6"]:
    cust_out["pts_" + rule] = [r.get(rule) for r in cust.rule_points]
cust_out.to_csv(os.path.join(OUT, "scored_customers.csv"), index=False)
segment_table.to_csv(os.path.join(OUT, "segment_table.csv"), index=False)
validation.to_csv(os.path.join(OUT, "validation.csv"), index=False)
edge_scored.to_csv(os.path.join(OUT, "edge_cases_scored.csv"), index=False)
rule_evidence.to_csv(os.path.join(OUT, "rule_evidence.csv"), index=False)

results = {
    "rules": [{"id": r[0], "feature": r[1], "condition": r[2], "points": r[3]} for r in RULES],
    "max_points": MAX_POINTS,
    "bands": [{"band": b, "from": lo, "to": hi if hi < 99 else None, "action": BAND_ACTION[b]} for b, lo, hi in BANDS],
    "override": "4+ support tickets in 90 days sets the band to High (evidence: 75% churn, 32 customers)",
    "overrides_applied_in_file": int(cust["override"].notna().sum()),
    "validation": validation.to_dict("records"),
    "within_contract": within,
    "holdout_30pct": holdout,
    "monotonic": monotonic,
    "segments": segment_table.to_dict("records"),
    "call_summary": call_summary,
    "edge_cases": edge_rows,
    "total_customers": int(len(cust)),
    "total_churners": int(cust.churned_flag.sum()),
    "overall_churn_rate_pct": round(100 * cust.churned_flag.mean(), 1),
}
with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o))

if __name__ == "__main__":
    print("Validation (full file):")
    print(validation.to_string(index=False))
    print("\nMonotonic Low < Medium < High:", monotonic)
    print("\nWithin contract:")
    for k, v in within.items():
        print(" ", k, [(r["band"], r["customers"], r["churn_rate_pct"]) for r in v])
    print("\nHoldout 30%:", [(r["band"], r["customers"], r["churn_rate_pct"]) for r in holdout])
    print("\nSegments:")
    print(segment_table[["segment", "customers", "churn_rate_pct", "share_of_all_churners_pct", "avg_monthly_charges_inr"]].to_string(index=False))
    print("\nCall list:", call_summary)
    print("\nEdge cases:")
    print(edge_scored[["case_id", "points", "band", "override"]].to_string(index=False))
