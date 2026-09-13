"""Base (non-graph) transaction-level features for fraud risk scoring.

Each function takes the raw PaySim dataframe (or a copy already carrying
prior feature columns) and returns a Series aligned to df.index, so callers
can assign columns one at a time in the notebook.
"""

import numpy as np
import pandas as pd

from src.config import BALANCE_EPSILON, VELOCITY_WINDOW_STEPS


def balance_diff_orig(df: pd.DataFrame) -> pd.Series:
    """Signed gap between what the origin balance change *should* be and what it is.

    oldbalanceOrg - newbalanceOrig - amount == 0 for a "clean" transaction
    where the full amount left the origin account and nothing else happened.
    Kept signed (not abs()) because the direction of the discrepancy is
    itself informative: a large positive value means more left the account
    than the transaction amount accounts for, a negative value means less
    did (or the balance went up) — these point to different anomalies, and
    taking abs() would collapse that distinction.
    """
    return df["oldbalanceOrg"] - df["newbalanceOrig"] - df["amount"]


def orig_balance_wiped(df: pd.DataFrame) -> pd.Series:
    """Whether the origin account was emptied by this transaction.

    Uses newbalanceOrig < 1 rather than == 0 because these are simulated
    floats — PaySim can leave tiny non-zero residues from floating-point
    arithmetic that are effectively zero. The EDA notebook found this is one
    of the strongest fraud signals: 98% of fraud transactions wipe the origin
    balance vs. 43% of legitimate ones (within the fraud-eligible subset).
    """
    return df["newbalanceOrig"] < 1


def pct_balance_remaining(df: pd.DataFrame) -> pd.Series:
    """Continuous companion to orig_balance_wiped: what fraction of the
    origin balance survived the transaction.

    orig_balance_wiped is a hard boolean cutoff; this keeps the gradient
    between "wiped" and "untouched" so the model isn't forced to treat a
    99%-drained account the same as a 10%-drained one.
    """
    return df["newbalanceOrig"] / (df["oldbalanceOrg"] + BALANCE_EPSILON)


def balance_diff_dest(df: pd.DataFrame) -> pd.Series:
    """Destination-side equivalent of balance_diff_orig.

    oldbalanceDest + amount - newbalanceDest == 0 for a clean transaction.
    Note from the EDA: destination-side inconsistency is a known PaySim
    data-generation quirk on its own (destination balances are often not
    populated for merchant accounts), not automatically a fraud signal — the
    model gets this as a feature so it can learn how much weight it actually
    deserves, rather than us hand-coding an assumption into the feature.
    """
    return df["oldbalanceDest"] + df["amount"] - df["newbalanceDest"]


def amount_to_balance_ratio(df: pd.DataFrame) -> pd.Series:
    """How large this transaction is relative to what the account held.

    A transaction that moves 95% of an account's balance in one shot reads
    very differently from one moving 2%, even at the same absolute amount —
    this normalizes for account size, which raw `amount` can't do.
    """
    return df["amount"] / (df["oldbalanceOrg"] + BALANCE_EPSILON)


def compute_velocity_features(
    df: pd.DataFrame, window_steps: int = VELOCITY_WINDOW_STEPS
) -> pd.DataFrame:
    """Per-account transaction velocity: txn_count_last_24h, steps_since_last_txn.

    Both features are causal by construction: for a transaction at step t,
    only that account's OTHER transactions with step strictly less than t are
    ever considered. Same-step transactions (PaySim's step is 1-hour
    granularity, so multiple transactions can share a step) are excluded
    entirely — there's no reliable way to order them relative to each other,
    so we don't guess at it, we just don't count them as "prior."

    - txn_count_last_24h: count of that account's transactions with
      step in [t - window_steps, t - 1]. First transaction (or no
      transactions in range) -> 0.
    - steps_since_last_txn: t minus the step of the account's most recent
      strictly-earlier transaction. No such transaction exists -> NaN
      (not a numeric sentinel — XGBoost handles NaN natively via learned
      split directions, and NaN can't be silently misread as a real gap
      the way a sentinel like -1 could be, e.g. if this column were ever
      scaled/normalized downstream).

    Implementation note: a straightforward groupby("nameOrig").apply(...)
    with per-group numpy searchsorted was tried first and is far too slow at
    this scale (millions of mostly single-transaction accounts, timed out at
    5+ minutes on the full file). This version sorts the whole dataframe by
    (nameOrig, step) and encodes each row's (account, step) as a single
    integer key = account_code * BIG + step, where BIG is larger than the
    max step value. Because a full account's-worth of step values (which all
    share the same account_code) can never span a range >= BIG, comparing
    these combined keys with two global (vectorized, not per-group)
    `np.searchsorted` calls reproduces exactly the same per-account,
    step-ordered comparisons as the groupby version, without ever comparing
    across two different accounts' transactions — just ~100x+ faster since
    there's no per-group Python-level call overhead.
    """
    sorted_df = df[["nameOrig", "step"]].sort_values(["nameOrig", "step"])
    codes, _ = pd.factorize(sorted_df["nameOrig"].to_numpy(), sort=False)
    codes = codes.astype(np.int64)
    steps = sorted_df["step"].to_numpy().astype(np.int64)

    # Global row index where each row's own account group begins, since
    # sorted_df is grouped by nameOrig, this is also where we can tell
    # whether a "prior" match found by searchsorted actually belongs to the
    # same account or spilled over from the account before it.
    is_group_start = np.empty(len(codes), dtype=bool)
    is_group_start[0] = True
    is_group_start[1:] = codes[1:] != codes[:-1]
    group_start_positions = np.flatnonzero(is_group_start)
    row_group_start = group_start_positions[codes]

    big = int(steps.max()) + window_steps + 1
    keys = codes * big + steps
    keys_window_lo = codes * big + (steps - window_steps)

    # Global position of the first key >= (own key - window): together with
    # `hi` below, the difference is this account's in-window prior count.
    lo = np.searchsorted(keys, keys_window_lo, side="left")
    # Global position of the first key >= own key: since same-step rows
    # share an identical key, `side="left"` places this before all of them,
    # so it equals the count of this account's transactions with a strictly
    # smaller step (same-group rows only — see row_group_start check below).
    hi = np.searchsorted(keys, keys, side="left")

    txn_count_last_24h = hi - lo

    has_prior_txn = hi > row_group_start
    prev_row_idx = np.where(has_prior_txn, hi - 1, 0)
    steps_since_last_txn = np.where(
        has_prior_txn, steps - steps[prev_row_idx], np.nan
    )

    result = pd.DataFrame(
        {
            "txn_count_last_24h": txn_count_last_24h,
            "steps_since_last_txn": steps_since_last_txn,
        },
        index=sorted_df.index,
    )
    return result.reindex(df.index)
