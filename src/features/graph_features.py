"""Graph-lite transaction features: degree, repeat-pair frequency, account
age, and layering chain detection.

Built with pandas joins (merge_asof / searchsorted), not networkx graph
traversal -- at 2.77M edges a join-based approach is faster and easier to
verify than graph construction + traversal. networkx is used separately,
only to render one detected chain as a diagram for the README.

All four features are scoped to GRAPH_EDGE_TYPES (TRANSFER, CASH_OUT) as
graph edges, and describe the transaction's nameOrig account (matching the
convention set by the velocity features in base_features.py). Every feature
is causal: only strictly-earlier-step edges are ever used to compute a
row's own feature value (same-step edges are excluded, matching
repeat_pair_count and the velocity features' convention) -- except chain
detection, where hop 2 is explicitly allowed to occur in the same step as
hop 1 (a mule forwarding funds within the same hour), per the locked
CHAIN_WINDOW_STEPS design.

Rows whose nameOrig never appears in a GRAPH_EDGE_TYPES transaction get the
"no graph history" defaults: 0 degree, 0 repeat-pair count, NaN account age.
"""

import numpy as np
import pandas as pd

from src.config import CHAIN_WINDOW_STEPS, GRAPH_EDGE_TYPES


def _edges(df: pd.DataFrame) -> pd.DataFrame:
    """The graph-edge subset: TRANSFER/CASH_OUT rows only, minimal columns."""
    return df.loc[
        df["type"].isin(GRAPH_EDGE_TYPES),
        ["step", "nameOrig", "nameDest", "orig_balance_wiped"],
    ].copy()


def _causal_prior_count(pairs_df: pd.DataFrame, group_cols: list, step_col: str) -> pd.Series:
    """Count of other rows in the same group with a strictly smaller step value.

    Self-referential causal count: for each row, counts other rows sharing
    the same group_cols with step < this row's own step. Same algorithm as
    base_features.compute_velocity_features' txn_count_last_24h, generalized
    to arbitrary group_cols and with no window cap (cumulative, not trailing
    24 steps). Returns a Series aligned to pairs_df.index.
    """
    sorted_df = pairs_df[group_cols + [step_col]].sort_values(group_cols + [step_col])
    codes = sorted_df.groupby(group_cols, sort=True).ngroup().to_numpy().astype(np.int64)
    steps = sorted_df[step_col].to_numpy().astype(np.int64)

    is_group_start = np.empty(len(codes), dtype=bool)
    is_group_start[0] = True
    is_group_start[1:] = codes[1:] != codes[:-1]
    group_start_positions = np.flatnonzero(is_group_start)
    row_group_start = group_start_positions[codes]

    big = int(steps.max()) + 1
    keys = codes * big + steps

    # First position with key >= own key: since same-step rows share an
    # identical key, side="left" places this before all of them, so it
    # equals the count of this group's rows with a strictly smaller step.
    hi = np.searchsorted(keys, keys, side="left")
    prior_count = hi - row_group_start

    return pd.Series(prior_count, index=sorted_df.index).reindex(pairs_df.index)


def compute_repeat_pair_count(df: pd.DataFrame) -> pd.Series:
    """Count of prior transactions between this exact (nameOrig, nameDest)
    pair, strictly before the current transaction's step. 0 for rows outside
    GRAPH_EDGE_TYPES or for a pair's first-ever transaction.
    """
    edges = _edges(df)
    counts = _causal_prior_count(edges, ["nameOrig", "nameDest"], "step")
    return counts.reindex(df.index).fillna(0).astype(int)


def _causal_degree(df: pd.DataFrame, account_col: str, counterparty_col: str) -> pd.Series:
    """Cumulative distinct-counterparty count for account_col, strictly
    before the current row's step.

    A new counterparty only ever adds to the degree at the step it FIRST
    appears, so: dedupe to one row per (account, counterparty) at its first
    (earliest) step, take a running distinct-count over those first-steps
    per account (sorted ascending), then, for each original edge row,
    asof-join the LATEST running count whose first-step is STRICTLY before
    this row's own step (allow_exact_matches=False -- same-step
    introductions don't count toward their own row's degree, matching
    repeat_pair_count's and velocity's "strictly before" convention).
    """
    edges = _edges(df)

    first_seen = (
        edges.groupby([account_col, counterparty_col], as_index=False)["step"]
        .min()
        .sort_values([account_col, "step"])
    )
    # Running distinct-count must be computed sorted by (account, step) --
    # then merge_asof needs a GLOBAL sort by the "on" column (step) even
    # though "by" groups internally, so re-sort by step alone afterward.
    first_seen["running_degree"] = first_seen.groupby(account_col).cumcount() + 1
    first_seen = first_seen.sort_values("step")

    query = edges[[account_col, "step"]].sort_values("step")
    matched = pd.merge_asof(
        query,
        first_seen[[account_col, "step", "running_degree"]],
        on="step",
        by=account_col,
        direction="backward",
        allow_exact_matches=False,
    )
    degree = matched["running_degree"].fillna(0).astype(int)
    degree.index = query.index

    return degree.reindex(df.index).fillna(0).astype(int)


def compute_out_degree(df: pd.DataFrame) -> pd.Series:
    """Distinct counterparties this account has sent to, strictly before
    the current transaction's step.
    """
    return _causal_degree(df, account_col="nameOrig", counterparty_col="nameDest")


def compute_in_degree(df: pd.DataFrame) -> pd.Series:
    """Distinct counterparties that have sent to this account, strictly
    before the current transaction's step.

    Attached to rows by their nameOrig (matching the other graph features'
    convention) -- this looks at nameOrig's history as a RECEIVER (i.e. its
    appearances as nameDest in other edges), not its history as a sender.
    """
    edges = _edges(df)

    first_seen = (
        edges.groupby(["nameDest", "nameOrig"], as_index=False)["step"]
        .min()
        .sort_values(["nameDest", "step"])
    )
    first_seen["running_degree"] = first_seen.groupby("nameDest").cumcount() + 1
    first_seen = first_seen.sort_values("step")

    query = edges[["nameOrig", "step"]].sort_values("step")
    matched = pd.merge_asof(
        query,
        first_seen[["nameDest", "step", "running_degree"]],
        on="step",
        left_by="nameOrig",
        right_by="nameDest",
        direction="backward",
        allow_exact_matches=False,
    )
    degree = matched["running_degree"].fillna(0).astype(int)
    degree.index = query.index

    return degree.reindex(df.index).fillna(0).astype(int)


def compute_account_age(df: pd.DataFrame) -> pd.Series:
    """current_step - first_seen_step, where first_seen_step is the
    earliest step this account (nameOrig) appears as either nameOrig or
    nameDest, within GRAPH_EDGE_TYPES.

    Computed as a single global groupby-min (not filtered to step <= t):
    this is still fully causal, because the current row's own step is
    itself always one of the candidates the min is taken over, so a
    transaction at a LATER step can never pull the minimum any lower than
    what a step-filtered computation would already give -- BUT that
    guarantee only holds for rows that are themselves edges (GRAPH_EDGE_TYPES),
    since those are the only rows contributing to the min in the first
    place. Applying the result to non-edge rows (e.g. a PAYMENT row from an
    account whose first TRANSFER/CASH_OUT happens later) would produce
    impossible negative ages, since a non-edge row's own step was never one
    of the candidates -- so this is computed for edge rows only; non-edge
    rows get NaN, the same "no history" default as an account with no
    GRAPH_EDGE_TYPES activity at all.
    """
    edges = _edges(df)
    appearances = pd.concat(
        [
            edges[["nameOrig", "step"]].rename(columns={"nameOrig": "account"}),
            edges[["nameDest", "step"]].rename(columns={"nameDest": "account"}),
        ],
        ignore_index=True,
    )
    first_seen_step = appearances.groupby("account")["step"].min()

    account_first_step = edges["nameOrig"].map(first_seen_step)
    age = edges["step"] - account_first_step
    return age.reindex(df.index)


def compute_layering_chain_hop2(df: pd.DataFrame) -> pd.Series:
    """Flags transactions that are hop 2 of an A->B->C layering chain:
    hop 1 (A->B) and hop 2 (B->C) both have orig_balance_wiped == True, and
    hop 1's step <= hop 2's step <= hop 1's step + CHAIN_WINDOW_STEPS.

    hop 2 can occur in the same step as hop 1 (a mule forwarding funds
    within the same hour) -- this is the one graph-lite feature that does
    NOT exclude same-step matches, since forwarding an incoming payment
    within the hour it arrived is a real, causal pattern, not a same-step
    tie-break ambiguity.

    Implementation: for each candidate hop 2 (B->C, wiped), asof-match the
    LATEST wiped incoming edge into B at or before hop 2's step
    (direction="backward", allow_exact_matches=True). If that match exists
    and falls within CHAIN_WINDOW_STEPS, hop 2 is flagged. The closest
    preceding candidate is always the best (or only) chance of falling
    inside the window -- if even it is too far back, no earlier one could
    be closer, so a single asof match is sufficient to detect existence
    without a full self-join across every wiped edge into B.
    """
    edges = _edges(df)
    wiped = edges[edges["orig_balance_wiped"]]

    # Right frame's step column is renamed to hop1_step BEFORE the merge (not
    # inline in the call) so it survives as its own output column -- with
    # on="step" on both sides, merge_asof would keep only one "step" column
    # (the left/hop2 one), silently discarding the matched hop1 step.
    wiped_in = (
        wiped[["nameDest", "step"]]
        .rename(columns={"nameDest": "B", "step": "hop1_step"})
        .sort_values("hop1_step")
    )
    hop2_candidates = (
        wiped[["nameOrig", "step"]].rename(columns={"nameOrig": "B"}).sort_values("step")
    )

    matched = pd.merge_asof(
        hop2_candidates,
        wiped_in,
        left_on="step",
        right_on="hop1_step",
        by="B",
        direction="backward",
        allow_exact_matches=True,
    )
    matched.index = hop2_candidates.index

    within_window = (matched["step"] - matched["hop1_step"]) <= CHAIN_WINDOW_STEPS
    is_hop2 = within_window.fillna(False)

    return is_hop2.reindex(df.index, fill_value=False)
