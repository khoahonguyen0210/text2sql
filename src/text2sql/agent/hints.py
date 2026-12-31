import re
from difflib import get_close_matches

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from text2sql.data.schema import Schema

_MISSING = re.compile(r"no such (column|table): (.+)")


def error_hint(schema: Schema, sql: str, error: str) -> str:
    match = _MISSING.search(error)
    if not match:
        return ""
    kind, name = match.group(1), match.group(2).strip()
    if kind == "table":
        return f"The tables are {', '.join(t.name for t in schema.tables)}."
    prefix, _, column = name.rpartition(".")
    parts = []
    table = schema.table(_aliases(sql).get(prefix.lower(), prefix)) if prefix else None
    if table:
        parts.append(f"{prefix} is {table.name}, with columns "
                     f"{', '.join(c.name for c in table.columns)}.")
    owners = [t.name for t in schema.tables
              if any(c.name.lower() == column.lower() for c in t.columns)]
    if owners:
        parts.append(f"{column} is in {', '.join(owners)}.")
    else:
        names = {c.name.lower(): f"{t.name}.{c.name}" for t in schema.tables for c in t.columns}
        close = get_close_matches(column.lower(), names, n=3)
        parts.append(f"No table has {column}." + (
            f" Close names: {', '.join(names[c] for c in close)}." if close else ""))
    return " ".join(parts)


def _aliases(sql: str) -> dict[str, str]:
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except SqlglotError:
        return {}
    return {t.alias.lower(): t.name for t in tree.find_all(exp.Table) if t.alias}
