"""Budget-aware root condition curriculum, with exact legacy resume policy."""


def root_condition_warmup(steps, upstream_warmup, parent_audit=None):
    if steps < 1 or upstream_warmup < 1:
        raise ValueError("Positive training horizon and condition warmup required")
    if parent_audit is not None:
        # Old runs have no field: do not silently change their training contract.
        return int(parent_audit.get("root_condition_warmup_steps", upstream_warmup))
    # Official 200k curriculum was designed for the approximately 2M-step run.
    # Reach all four frames within the first tenth of a shorter new run.
    return min(upstream_warmup, max(1, steps // 10))
