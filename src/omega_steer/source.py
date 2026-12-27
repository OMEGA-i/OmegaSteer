from pathlib import Path
UPSTREAM_COMMIT="b042411fae38ee4d1af9aac82a37a1f8d14d6dd0"
def activate(repository=None):
    return Path(__file__).parent/"configs"
