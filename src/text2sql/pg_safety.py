from pglast import ast, parse_sql
from pglast.enums import A_Expr_Kind

from text2sql.sql_safety import MAX_SQL_CHARS, SafetyResult

ALLOWED_NODES = frozenset({
    "RawStmt", "SelectStmt", "ResTarget", "ColumnRef", "String", "A_Star", "A_Const",
    "Integer", "Float", "Boolean", "A_Expr", "BoolExpr", "FuncCall", "JoinExpr", "RangeVar",
    "Alias", "RangeSubselect", "SubLink", "SortBy", "NullTest", "BooleanTest", "CaseExpr",
    "CaseWhen", "CoalesceExpr", "MinMaxExpr", "RowExpr", "TypeCast", "TypeName", "WithClause",
    "CommonTableExpr",
})

ALLOWED_FUNCTIONS = frozenset({
    "count", "sum", "avg", "min", "max",
    "abs", "round", "ceil", "ceiling", "floor", "trunc", "mod", "power", "sqrt", "sign",
    "lower", "upper", "length", "char_length", "character_length", "substr", "substring",
    "btrim", "ltrim", "rtrim", "replace", "concat", "strpos", "position", "left", "right",
    "initcap", "extract", "date_part", "date_trunc",
})

ALLOWED_OPERATORS = frozenset({
    "=", "<>", "!=", "<", ">", "<=", ">=", "+", "-", "*", "/", "%", "||",
    "~~", "!~~", "~~*", "!~~*",
})

ALLOWED_TYPES = frozenset({
    "int2", "int4", "int8", "smallint", "integer", "int", "bigint", "numeric", "decimal",
    "float4", "float8", "real", "text", "varchar", "bpchar", "char", "date", "timestamp",
    "timestamptz", "bool", "boolean",
})

BETWEEN_KINDS = frozenset({
    A_Expr_Kind.AEXPR_BETWEEN, A_Expr_Kind.AEXPR_NOT_BETWEEN,
    A_Expr_Kind.AEXPR_BETWEEN_SYM, A_Expr_Kind.AEXPR_NOT_BETWEEN_SYM,
})


class _Rejected(Exception):
    def __init__(self, reason: str, detail: str = ""):
        super().__init__(reason)
        self.reason = reason
        self.detail = detail


def check_sql_pg(sql: str, tables: set[str] | None = None) -> SafetyResult:
    """Allow one plain SELECT over the given tables, using only listed functions."""
    text = sql.strip()
    if not text:
        return SafetyResult(False, "empty")
    if len(text) > MAX_SQL_CHARS:
        return SafetyResult(False, "too_long")
    try:
        statements = parse_sql(text)
    except Exception:
        return SafetyResult(False, "parse_error")
    if len(statements) != 1:
        return SafetyResult(False, "not_one_statement")
    root = statements[0].stmt
    if not isinstance(root, ast.SelectStmt):
        return SafetyResult(False, "not_select", type(root).__name__)
    try:
        _check_tree(statements[0], tables)
    except _Rejected as e:
        return SafetyResult(False, e.reason, e.detail)
    except Exception:
        return SafetyResult(False, "check_error")
    return SafetyResult(True)


def _walk(root: ast.Node) -> list[ast.Node]:
    nodes, stack = [], [root]
    while stack:
        item = stack.pop()
        if isinstance(item, ast.Node):
            nodes.append(item)
            stack.extend(getattr(item, attr, None) for attr in item)
        elif isinstance(item, tuple | list):
            stack.extend(item)
    return nodes


def _names(parts) -> list[str]:
    return [p.sval for p in parts or () if isinstance(p, ast.String)]


def _catalog_name(parts, allowed: frozenset[str], reason: str) -> None:
    names = _names(parts)
    if not names or names[-1] not in allowed or any(n != "pg_catalog" for n in names[:-1]):
        raise _Rejected(reason, ".".join(names))


def _check_tree(raw: ast.RawStmt, tables: set[str] | None) -> None:
    nodes = _walk(raw)
    cte_names = {n.ctename for n in nodes if isinstance(n, ast.CommonTableExpr)}
    for node in nodes:
        name = type(node).__name__
        if name not in ALLOWED_NODES:
            raise _Rejected("forbidden_syntax", name)
        if isinstance(node, ast.SelectStmt):
            if node.intoClause is not None:
                raise _Rejected("select_into")
            if node.lockingClause:
                raise _Rejected("locking_clause")
            if node.windowClause:
                raise _Rejected("forbidden_syntax", "WINDOW")
        elif isinstance(node, ast.WithClause) and node.recursive:
            raise _Rejected("recursive_cte")
        elif isinstance(node, ast.FuncCall):
            if node.over is not None or node.agg_within_group or node.func_variadic:
                raise _Rejected("forbidden_syntax", "function options")
            _catalog_name(node.funcname, ALLOWED_FUNCTIONS, "forbidden_function")
        elif isinstance(node, ast.A_Expr):
            if node.kind not in BETWEEN_KINDS:
                _catalog_name(node.name, ALLOWED_OPERATORS, "forbidden_operator")
        elif isinstance(node, ast.SubLink) and node.operName:
            _catalog_name(node.operName, ALLOWED_OPERATORS, "forbidden_operator")
        elif isinstance(node, ast.SortBy) and node.useOp:
            raise _Rejected("forbidden_operator", "USING")
        elif isinstance(node, ast.TypeName):
            if node.arrayBounds or node.setof or node.pct_type:
                raise _Rejected("forbidden_type", "array or set")
            _catalog_name(node.names, ALLOWED_TYPES, "forbidden_type")
        elif isinstance(node, ast.RangeVar):
            _check_table(node, tables, cte_names)


def _check_table(node: ast.RangeVar, tables: set[str] | None, cte_names: set[str]) -> None:
    table = node.relname
    if node.schemaname or node.catalogname:
        raise _Rejected("forbidden_table", f"{node.schemaname}.{table}")
    if table in cte_names:
        return
    if tables is None:
        if table.startswith("pg_"):
            raise _Rejected("forbidden_table", table)
    elif table not in tables:
        raise _Rejected("forbidden_table", table)
