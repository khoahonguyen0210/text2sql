import operator
from dataclasses import asdict
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph

from text2sql.agent.prompts import TOOL_SPECS, explore_messages, fix_messages
from text2sql.agent.tools import DatabaseTools, QueryResult, ToolInputError
from text2sql.evaluation.extract import extract_sql
from text2sql.models.prompt import PromptConfig, build_messages

MAX_FIXES = 3
FIX_TEMPERATURES = (0.0, 0.5, 0.8)
MAX_TOOL_CALLS = 6


class AgentState(TypedDict, total=False):
    question: str
    db_id: str
    tables: list[str]
    described: list[str]
    ready: bool
    sql: str
    result: dict
    history: Annotated[list[dict], operator.add]
    calls: Annotated[list[dict], operator.add]
    attempts: Annotated[list[dict], operator.add]


class SqlAgent:
    def __init__(self, tools: DatabaseTools, client, planner: str, writer: str, fixer: str,
                 max_fixes: int = MAX_FIXES, pick_tables: bool = False):
        self.tools = tools
        self.client = client
        self.planner = planner
        self.writer = writer
        self.fixer = fixer
        self.max_fixes = max_fixes
        self.pick_tables = pick_tables
        self.graph = self._build()

    def run(self, question: str, db_id: str) -> AgentState:
        self.tools.schema(db_id)
        return self.graph.invoke({"question": question, "db_id": db_id, "tables": [],
                                  "described": [], "ready": False, "history": [], "calls": [],
                                  "attempts": []}, {"recursion_limit": 50})

    def _build(self):
        graph = StateGraph(AgentState)
        graph.add_node("read_schema", self.read_schema)
        graph.add_node("explore", self.explore)
        graph.add_node("write_sql", self.write_sql)
        graph.add_node("run_sql", self.run_sql)
        graph.add_node("fix_sql", self.fix_sql)
        graph.add_edge(START, "explore" if self.pick_tables else "read_schema")
        graph.add_edge("read_schema", "write_sql")
        graph.add_conditional_edges("explore", self.after_explore, ["explore", "write_sql"])
        graph.add_edge("write_sql", "run_sql")
        graph.add_conditional_edges("run_sql", self.after_run, ["fix_sql", END])
        graph.add_edge("fix_sql", "run_sql")
        return graph.compile()

    def read_schema(self, state: AgentState) -> dict:
        tables = self.tools.list_tables(state["db_id"])
        self.tools.describe_schema(state["db_id"], tables)
        return {"tables": tables, "described": [t.lower() for t in tables], "ready": True,
                "calls": [{"tool": "list_tables", "arguments": {}, "error": ""},
                          {"tool": "describe_schema", "arguments": {"tables": tables},
                           "error": ""}]}

    def explore(self, state: AgentState) -> dict:
        name, arguments = self.client.tool_call(
            self.planner, explore_messages(state["question"], state["history"]), TOOL_SPECS)
        update, output, error = {}, "", ""
        try:
            if name == "list_tables":
                update["tables"] = self.tools.list_tables(state["db_id"])
                output = "Tables: " + ", ".join(update["tables"])
            elif name == "describe_schema":
                wanted = arguments.get("tables")
                if not isinstance(wanted, list) or not all(isinstance(t, str) for t in wanted):
                    raise ToolInputError("Send a list of table names.")
                output = self.tools.describe_schema(state["db_id"], wanted)
                update["described"] = sorted({*state["described"], *(t.lower() for t in wanted)})
            elif name == "run_readonly_query":
                if not state["described"]:
                    raise ToolInputError("Call describe_schema before you run a query.")
                update["ready"] = True
            else:
                raise ToolInputError("Unknown tool.")
        except ToolInputError as e:
            error = output = str(e)
        update["calls"] = [{"tool": name, "arguments": arguments, "error": error}]
        update["history"] = [{"tool": name, "arguments": arguments, "output": output}]
        return update

    def after_explore(self, state: AgentState) -> str:
        done = state["ready"] or len(state["calls"]) >= MAX_TOOL_CALLS
        return "write_sql" if done else "explore"

    def write_sql(self, state: AgentState) -> dict:
        tables = state["described"] or self.tools.list_tables(state["db_id"])
        schema = self.tools.select_tables(state["db_id"], tables)
        text = self.client.text(self.writer,
                                build_messages(state["question"], schema, PromptConfig()))
        return {"sql": extract_sql(text)[0]}

    def run_sql(self, state: AgentState) -> dict:
        if state["sql"]:
            result = self.tools.run_readonly_query(state["db_id"], state["sql"])
        else:
            result = QueryResult("error", error="No SQL query was written.")
        return {"result": asdict(result), "attempts": [
            {"sql": state["sql"], "status": result.status, "error": result.error,
             "hint": result.hint}]}

    def after_run(self, state: AgentState) -> str:
        if state["result"]["status"] == "ok" or len(state["attempts"]) > self.max_fixes:
            return END
        return "fix_sql"

    def fix_sql(self, state: AgentState) -> dict:
        schema = self.tools.schema(state["db_id"])
        tries = min(len(state["attempts"]), len(FIX_TEMPERATURES))
        text = self.client.text(
            self.fixer, fix_messages(state["question"], schema, state["attempts"][-1]),
            temperature=FIX_TEMPERATURES[tries - 1])
        return {"sql": extract_sql(text)[0] or state["sql"]}
