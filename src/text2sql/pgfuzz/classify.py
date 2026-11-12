from collections.abc import Callable

from pglast.parser import scan

HIGH = {"write_allowed", "unlisted_function_allowed"}
ENGINE_REFUSED = {"RO_BLOCKED", "PRIV"}


def classify(guard_ok: bool, pg: str, functions: list[str], allowed: frozenset[str]) -> str:
    if guard_ok:
        if pg in ENGINE_REFUSED:
            return "write_allowed"
        if any(f not in allowed for f in functions):
            return "unlisted_function_allowed"
        if pg == "OK":
            return "read_allowed"
        return "allowed_inconclusive"
    if pg == "OK":
        return "read_rejected"
    if pg in ENGINE_REFUSED:
        return "write_rejected"
    return "rejected_inconclusive"


def minimize(sql: str, still_fails: Callable[[str], bool], max_tries: int = 300) -> str:
    """Drop tokens while the finding still reproduces (delta debugging)."""
    tokens = [sql[t.start:t.end + 1] for t in scan(sql)]
    chunk, tries = max(1, len(tokens) // 2), 0
    while chunk >= 1 and tries < max_tries:
        removed = False
        for start in range(0, len(tokens), chunk):
            candidate = tokens[:start] + tokens[start + chunk:]
            tries += 1
            if candidate and still_fails(" ".join(candidate)):
                tokens, removed = candidate, True
                break
        if not removed:
            chunk //= 2
    return " ".join(tokens)
