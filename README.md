# AML Transaction Alert Prioritization System

🚧 **In progress.** Target completion: September 15. This README will be filled in
section by section as the build progresses — right now it's a scaffold so the repo
doesn't look abandoned mid-build.

## Why this project

Most portfolio fraud-detection projects stop at "trained XGBoost on PaySim, got
0.95 AUC." That's not actually what an AML team at a bank does, and it's not the
problem we're trying to solve here.

Real AML alert triage isn't a binary fraud/not-fraud call. It's a resourcing
problem: investigators can only manually review a limited number of flagged
transactions per day, so the system's job is to rank transactions by risk, explain
*why* each one is risky, and hand investigators a manageable, defensible queue —
not to maximize accuracy on a dataset where 99.9% of rows are legitimate anyway.

We're building this as an end-to-end system that outputs a **risk score +
explanation + priority tier**, evaluated the way a bank would actually evaluate
it: recall at a fixed review budget, false-positive volume, and total expected
cost under a cost matrix — not accuracy.

## Where this fits in the real AML workflow

A real AML investigation runs roughly like this:

**Initial Alert → Triage → Case Creation → Information Gathering (CDD) →
Transaction Analysis → Source of Funds Check → Suspicious Activity Reporting (SAR)
→ Record Keeping → Ongoing Monitoring**

This project covers the first two stages and supports the next two:

| Workflow stage | What we built |
|---|---|
| Initial Alert | The model's risk score |
| Triage | Our auto-clear / review / escalate tiering logic |
| Information Gathering / Transaction Analysis | SHAP explanations, used as supporting evidence, not a verdict |
| Source of Funds Check, SAR filing, Record Keeping, Ongoing Monitoring | **Out of scope** — these are downstream human/institutional steps this project doesn't attempt to automate |

We're deliberately not overclaiming here. This system generates and prioritizes
alerts. It doesn't file SARs, doesn't do customer-level due diligence, and doesn't
replace an investigator's judgment.

## Money laundering stage targeted

Money laundering is typically broken into **Placement → Layering → Integration**.
Our graph-lite chain-detection feature (an A→B→C pattern where balances get
rapidly wiped out hop to hop) is specifically aimed at catching **Layering** — the
stage where illicit funds get moved through a series of transactions to obscure
origin. We're not claiming to detect placement or integration; those look
different in the data and would need different signals.

## Dataset & Provenance

We're using **PaySim** (Lopez-Rojas, Elmir & Axelsson, 2016) — roughly 6.3M
synthetic mobile money transactions, with fraud making up about 0.13% of rows,
concentrated only in `TRANSFER` and `CASH_OUT` transaction types.

Worth being upfront about: this is a **synthetic** dataset, simulated from
aggregated real transaction logs from an African mobile money provider, not raw
bank data. That matters for how far we let ourselves generalize any claim in this
README — we treat PaySim as a proof-of-concept environment for the *methodology*
(feature engineering, cost-sensitive thresholding, explainability), not as
evidence this would perform identically on a real bank's transaction stream.

See `data/README.md` for how to get the data locally.

## Approach

1. **EDA** — confirm fraud typology (why only TRANSFER/CASH_OUT), class imbalance
2. **Feature engineering**
   - Base features: `balance_diff_orig`, `balance_diff_dest`,
     `orig_balance_wiped`, amount-to-balance ratio, velocity features
   - Graph-lite features (networkx, not a GNN): in/out-degree, repeat-pair
     frequency, account-age/mule signals, layering chain detection
3. **Time-based train/test split** — split by `step`, not randomly, to avoid
   leaking future information into training
4. **Model** — XGBoost with class weighting (`scale_pos_weight`) rather than
   naive SMOTE oversampling
5. **Evaluation** — PR curve, recall at a fixed alert budget, before/after alert
   volume comparison
6. **Cost-sensitive threshold tuning** — a cost matrix (false negative vs. false
   positive cost) drives the threshold choice instead of the default 0.5 cutoff
7. **SHAP explainability** — top drivers per flagged transaction
8. **Tiering** — auto-clear / review / escalate buckets

## Key Results

*(To be filled in as we go — mirrors `reports/metrics_summary.md`)*

- Recall at 1% review budget: TBD
- False positives at naive threshold vs. tuned threshold: TBD
- Total alert volume, naive vs. tuned: TBD
- Escalate-tier proxy conversion rate: TBD *(proxy — see metrics summary for what
  this is and isn't)*

## How to Run

```bash
pip install -r requirements.txt
python scripts/download_data.py
jupyter notebook notebooks/01_eda.ipynb
# once the pipeline's built out:
streamlit run app/streamlit_app.py
```

## Repo Structure

```
data/            raw + processed data (gitignored, see data/README.md)
notebooks/       numbered notebooks mirroring the build stages
src/             reusable feature/model/eval logic, imported by notebooks
app/             Streamlit app
reports/         curated figures + metrics_summary.md
scripts/         data download script
```

## Explicitly Out of Scope

We want to be precise about what this project is and isn't, rather than let the
AML vocabulary imply more than we built:

- **Customer-level KYC/CDD/EDD** — this project scores *transactions*, not
  customers. In a real deployment this would sit alongside, not replace,
  customer-level due diligence.
- **PEP and sanctions/watchlist screening** — a separate, typically rule-based
  control layer, not part of this project.
- **SAR vs. CTR** — this project's output is SAR-relevant (judgment-based
  suspicion scoring). It has nothing to do with CTRs, which are threshold-based
  and mandatory regardless of suspicion. We're not conflating the two anywhere
  here.
- **Full SAR filing pipeline** — out of scope, downstream human/institutional step.
- **Graph neural network model** — see Future Work below. We considered this and
  deliberately scoped it out.

## Future Work: Graph Neural Network Extension

We built graph-*lite* features (degree, repeat-pair frequency, chain detection)
using networkx rather than a full GNN pipeline. This was a deliberate scope
decision given the project timeline — a rushed, undertrained GNN felt like a
bigger interview liability than a well-executed lightweight graph layer, since it
invites follow-up questions that are hard to defend cleanly on a synthetic dataset
in a few weeks.

In production, this would reasonably extend toward representing accounts and
transactions as a heterogeneous graph and training a GNN for node/edge
classification, drawing on:

- Heterogeneous GNN AML detection deployed at DNB, Norway's largest bank, on
  real-world transaction and business-role graphs.
- The Elliptic dataset literature — the standard academic benchmark for
  graph-based AML / illicit-transaction detection (Bitcoin transaction graph).
- Self-supervised / contrastive pretraining approaches (e.g. graph contrastive
  pretraining for AML), relevant because confirmed fraud labels are always scarce
  relative to total transaction volume in real deployments — same problem we
  face here, just more extreme at bank scale.

Also worth noting for future extension: model risk management / independent
validation is a real requirement in production AML systems, and the SHAP
explainability work in this project exists specifically to support that kind of
review process, not just as a nice-to-have.

**FATF** (Financial Action Task Force) is the standard-setting body behind the
overall AML framework this project sits within — noted here for completeness,
not something this project interacts with directly.

## References

- Lopez-Rojas, E.A., Elmir, A., & Axelsson, S. (2016). *PaySim: A Financial
  Mobile Money Simulator for Fraud Detection.* EMSS 2016.
- Lundberg, S. & Lee, S. (2017). *A Unified Approach to Interpreting Model
  Predictions.* NeurIPS 2017. (SHAP)
- Bahnsen, A.C. et al. — cost-sensitive / Bayes minimum risk thresholding line
  of work.
- Heterogeneous GNN AML detection at DNB (Johannessen & Jullum).
- Elliptic dataset — graph-based AML benchmark literature.

*(Full citation list to be finalized alongside the final README pass.)*