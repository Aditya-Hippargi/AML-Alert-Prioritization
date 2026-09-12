# Metrics Summary

Running record of results as we go, so the final README write-up is just a copy
job rather than a dig-through-notebooks job. We update this after each milestone
that produces a number worth keeping.

**Flagging convention:** anything marked 🔶 **PROXY** below is *not* directly
computable from PaySim's synthetic labels the way it would be in a real
deployment — we're using the best available stand-in and saying so explicitly,
not overstating it as the real thing.

---

## EDA (notebooks/01_eda.ipynb)

| Metric | Value |
|---|---|
| Total transactions | 6,362,620 |
| Fraudulent transactions | 8,213 |
| Fraud rate | 0.1291% |
| Fraud-eligible subset (TRANSFER + CASH_OUT only) | 2,770,409 (43.5% of all transactions) |
| Origin balance fully wiped — fraud rows (within fraud-eligible subset) | 98% |
| Origin balance fully wiped — legitimate rows (within fraud-eligible subset) | 43% |

Fraud is confined entirely to `TRANSFER` and `CASH_OUT` transaction types — `CASH_IN`, `DEBIT`,
and `PAYMENT` have zero fraud rows, confirmed by an assertion in the notebook.

## Model performance

| Metric | Naive threshold (0.5) | Tuned threshold | Notes |
|---|---|---|---|
| PR-AUC | TBD | TBD | |
| Recall @ 1% alert budget | TBD | TBD | Top X% highest-risk transactions |
| Precision @ chosen threshold | TBD | TBD | |

## Alert volume (bank-framed, not just ML metrics)

| Metric | Naive threshold | Tuned threshold |
|---|---|---|
| Total alerts generated | TBD | TBD |
| False positive count | TBD | TBD |
| False positive rate | TBD | TBD |
| False negatives (missed fraud) | TBD | TBD |

## Cost-matrix threshold tuning

- Cost ratio used (FN : FP): TBD — false-positive cost approximates investigator
  time / operational cost; false-negative cost approximates regulatory /
  reputational exposure of a missed SAR. Document the actual numbers and
  reasoning here once chosen, don't leave this as an arbitrary pick.
- Threshold that minimizes total expected cost: TBD
- Total expected cost, naive vs. tuned: TBD

## Tiering (Triage stage)

| Tier | Count | True fraud rate within tier |
|---|---|---|
| Auto-clear | TBD | TBD |
| Review | TBD | TBD |
| Escalate | TBD | TBD |

- **Alert-to-case conversion rate** 🔶 **PROXY** — defined here as the fraction of
  "Escalate" tier alerts that are true fraud, based on PaySim's `isFraud` labels.
  In a real deployment this would be measured from actual investigator case
  dispositions, which we don't have. This is a stand-in, not the real metric.

## Not computed here (documented as future-work proxies only)

- **SAR disclosure rate** — % of filed cases resulting in an actual SAR. Requires
  real regulatory outcome data we don't have and won't fabricate. Mentioned in
  README Future Work only.

## Graph-lite feature notes

- In/out-degree distribution: TBD
- Repeat-pair frequency findings: TBD
- Chain detection (Layering) — number of A→B→C rapid-wipe chains found: TBD,
  fraud rate within detected chains vs. baseline: TBD

---

*Last updated: 2026-09-10 — added EDA numbers from notebooks/01_eda.ipynb*