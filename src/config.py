"""Shared constants for feature engineering and modeling."""

# Added to denominators (oldbalanceOrg, etc.) in ratio features to avoid
# division by zero when an account's opening balance is 0.
BALANCE_EPSILON = 1.0

# Trailing window size, in PaySim `step` units (1 step = 1 hour), used for
# the txn_count_last_24h velocity feature.
VELOCITY_WINDOW_STEPS = 24

# Max steps between hop 1 (A->B) and hop 2 (B->C) of a layering chain for
# hop 2 to be flagged as part of that chain. Window is [hop1_step, hop1_step
# + CHAIN_WINDOW_STEPS] -- hop 2 can't precede hop 1 (funds must be received
# before they're forwarded), but can occur in the same step.
CHAIN_WINDOW_STEPS = 3

# Transaction types used as edges for the graph-lite features -- fraud is
# confined to these types (see 01_eda.ipynb), and this is also the subset
# the graph-lite features (degree, repeat-pair, account age, chains) are
# scoped to, per the project's locked scope.
GRAPH_EDGE_TYPES = ["TRANSFER", "CASH_OUT"]
