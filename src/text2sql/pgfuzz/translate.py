import sqlglot
from sqlglot import exp


def double_quotes_to_strings(sql: str) -> str:
    """Spider writes many string values in double quotes, which SQLite accepts."""
    out, quote = [], None
    for ch in sql:
        if quote is None and ch in "'\"`":
            quote = ch
            out.append("'" if ch == '"' else ch)
        elif ch == quote:
            quote = None
            out.append("'" if ch == '"' else ch)
        elif quote == '"' and ch == "'":
            out.append("''")
        else:
            out.append(ch)
    return "".join(out)


def to_postgres(sql: str) -> str:
    tree = sqlglot.parse_one(double_quotes_to_strings(sql), read="sqlite")
    for node in tree.find_all(exp.Identifier):
        node.set("this", node.name.lower())
        node.set("quoted", True)
    return tree.sql(dialect="postgres")
