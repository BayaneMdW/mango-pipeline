"""MANGO pipeline: spacecraft data to 5 s means, and OMNI L1."""

import os

# AMDA is down and must not be relied on. This has to run before anything imports speasy.
_disabled = [p for p in os.environ.get("SPEASY_CORE_DISABLED_PROVIDERS", "").split(",") if p]
if "amda" not in _disabled:
    _disabled.append("amda")
os.environ["SPEASY_CORE_DISABLED_PROVIDERS"] = ",".join(_disabled)

# Bumped on any behaviour change (also on a speasy or spacepy upgrade).
DATA_VERSION: int = 1
