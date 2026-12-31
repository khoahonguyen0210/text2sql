import json

from text2sql.data.schema import Schema, serialize_schema
from text2sql.manifest import sha256_text


def _spec(name: str, description: str, properties: dict) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties,
                       "required": list(properties)}}}


TOOL_SPECS = [
    _spec("list_tables", "List the tables in the database.", {}),
    _spec("describe_schema", "Show the columns, types, and keys of the tables you name.",
          {"tables": {"type": "array", "items": {"type": "string"},
                      "description": "Every table the question may need."}}),
    _spec("run_readonly_query", "Run one read-only SELECT and get the rows back.",
          {"sql": {"type": "string"}}),
]

EXPLORE_SYSTEM = (
    "You answer questions about a SQLite database with tools. Call one tool at a time, in this "
    "order. First call list_tables. Then call describe_schema with every table the question may "
    "need, including the tables that link them. Then call run_readonly_query."
)
FIX_SYSTEM = (
    "You are an expert in SQLite. A query failed. Read the error and write a corrected query "
    "that answers the question. Use only the tables and columns in the schema, and take each "
    "column from the table that has it. Reply with the SQL query only."
)


def explore_messages(question: str, history: list[dict]) -> list[dict]:
    messages = [{"role": "system", "content": EXPLORE_SYSTEM},
                {"role": "user", "content": question}]
    for i, step in enumerate(history):
        call_id = f"call_{i}"
        messages.append({"role": "assistant", "content": "", "tool_calls": [{
            "id": call_id, "type": "function", "function": {
                "name": step["tool"], "arguments": json.dumps(step["arguments"])}}]})
        messages.append({"role": "tool", "tool_call_id": call_id, "content": step["output"]})
    return messages


def fix_messages(question: str, schema: Schema, failed: dict) -> list[dict]:
    problem = f"Query: {failed['sql']}\nError: {failed['error']}. {failed['hint']}".strip()
    return [
        {"role": "system", "content": FIX_SYSTEM},
        {"role": "user", "content": f"Database schema:\n\n{serialize_schema(schema)}\n\n"
                                    f"Question: {question}\n\nFailed query:\n\n{problem}"},
    ]


def prompt_hash() -> str:
    return sha256_text(json.dumps([EXPLORE_SYSTEM, FIX_SYSTEM, TOOL_SPECS], sort_keys=True))[:16]
