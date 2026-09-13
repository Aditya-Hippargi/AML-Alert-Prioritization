"""Shared constants for feature engineering and modeling."""

# Added to denominators (oldbalanceOrg, etc.) in ratio features to avoid
# division by zero when an account's opening balance is 0.
BALANCE_EPSILON = 1.0

# Trailing window size, in PaySim `step` units (1 step = 1 hour), used for
# the txn_count_last_24h velocity feature.
VELOCITY_WINDOW_STEPS = 24
