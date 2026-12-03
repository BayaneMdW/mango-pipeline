"""MANGO pipeline: spacecraft data to 5 s means, and OMNI L1."""

import os

# AMDA is down and must not be relied on. This has to run before anything imports speasy.
_disabled = [p for p in os.environ.get("SPEASY_CORE_DISABLED_PROVIDERS", "").split(",") if p]
if "amda" not in _disabled:
    _disabled.append("amda")
os.environ["SPEASY_CORE_DISABLED_PROVIDERS"] = ",".join(_disabled)

# Bumped on any behaviour change (also on a speasy or spacepy upgrade).
# 2: 3-point median filter replaces the Hampel filter; OMNI unfiltered (2026-12-02).
# 3: Np, V, T joined as one moment unit; n_mom replaces n_Np, n_V, n_T (2026-12-02).
# 4: moments joined within join_tolerance_s (1 ms), not on exact times (2026-12-03).
DATA_VERSION: int = 4
