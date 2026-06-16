"""
SQL Analyst Agent
=================
LangGraph pipeline:
  schema_retrieval → sql_generation → sql_execution → (error_recovery →)* format_response

Nodes
-----
schema_retrieval  : pulls relevant table/column info from SQLite schema
sql_generation    : LLM generates SQL given schema context + question
sql_execution     : runs SQL against SQLite, captures results or error
error_recovery    : LLM rewrites SQL given the error message (max MAX_RETRIES)
format_response   : LLM formats raw results as a natural-language answer
"""

import sqlite3
import json
import os
from typing import TypedDict, Optional
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel

from langgraph.graph import StateGraph, START, END

load_dotenv()

# ── Config ────────────────────────────────────────────────────────────────────
DB_PATH     = "sales.db"
MAX_RETRIES = 3
LLM_MODEL   = "gpt-5-mini"

llm = ChatOpenAI(model=LLM_MODEL, temperature=0)

# ── State ─────────────────────────────────────────────────────────────────────
class AgentState(TypedDict):
    question:        str           # original natural language question
    needs_db:        bool
    schema_context:  str           # relevant schema info for this question
    sql_query:       str           # generated (or recovered) SQL
    query_result:    Optional[str] # JSON string of results or None
    error_message:   Optional[str] # last execution error or None
    retry_count:     int           # number of error-recovery attempts so far
    final_answer:    str           # formatted natural-language answer


# ── Schema Retrieval ──────────────────────────────────────────────────────────
def get_full_schema(db_path: str) -> str:
    """Returns full schema: tables, columns, types, sample values."""
    conn = sqlite3.connect(db_path)
    cur  = conn.cursor()

    cur.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
    tables = [r[0] for r in cur.fetchall()]

    sections = []
    for table in tables:
        cur.execute(f"PRAGMA table_info({table})")
        cols = cur.fetchall()
        col_defs = ", ".join(f"{c[1]} ({c[2]})" for c in cols)

        # sample 3 rows for context
        cur.execute(f"SELECT * FROM {table} LIMIT 3")
        samples = cur.fetchall()
        sample_str = "\n    ".join(str(r) for r in samples)

        sections.append(
            f"Table: {table}\n"
            f"  Columns: {col_defs}\n"
            f"  Sample rows:\n    {sample_str}"
        )

    conn.close()
    return "\n\n".join(sections)


def schema_retrieval(state: AgentState) -> dict:
    """Node: fetch schema and inject into state."""
    schema = get_full_schema(DB_PATH)
    return {"schema_context": schema}


# ── SQL Generation ────────────────────────────────────────────────────────────
SQL_GEN_SYSTEM = """You are an expert SQL analyst working with a SQLite database.

Given the database schema and a business question, generate a single, correct SQLite SQL query.

Rules:
- Output ONLY the raw SQL query — no markdown, no backticks, no explanation
- Use SQLite-compatible syntax (use strftime for date operations)
- Always use explicit table aliases when joining multiple tables
- For revenue/sales calculations: unit_price * quantity * (1 - discount)
- Limit results to 10 rows unless the user asks for all data
- Use meaningful column aliases in SELECT statements
"""

def sql_generation(state: AgentState) -> dict:
    """Node: LLM generates SQL from schema context + question."""
    prompt = ChatPromptTemplate.from_messages([
        ("system", SQL_GEN_SYSTEM),
        ("human", "Schema:\n{schema}\n\nQuestion: {question}\n\nSQL Query:"),
    ])
    chain    = prompt | llm
    response = chain.invoke({
        "schema":   state["schema_context"],
        "question": state["question"],
    })
    sql = response.content.strip()
    # strip accidental markdown fences
    if sql.startswith("```"):
        sql = sql.split("```")[1]
        if sql.startswith("sql"):
            sql = sql[3:]
    return {"sql_query": sql.strip(), "error_message": None}


# ── SQL Execution ─────────────────────────────────────────────────────────────
def sql_execution(state: AgentState) -> dict:
    """Node: execute SQL against SQLite; capture results or error."""
    try:
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        cur  = conn.cursor()
        cur.execute(state["sql_query"])
        rows = cur.fetchall()
        conn.close()

        if not rows:
            return {"query_result": "[]", "error_message": None}

        # Convert to list of dicts
        result = [dict(r) for r in rows]
        return {
            "query_result":  json.dumps(result, default=str),
            "error_message": None,
        }

    except Exception as e:
        return {
            "query_result":  None,
            "error_message": str(e),
        }


# ── Error Recovery ────────────────────────────────────────────────────────────
SQL_FIX_SYSTEM = """You are an expert SQL debugger working with SQLite.

A SQL query failed with an error. Fix the query so it runs correctly.

Rules:
- Output ONLY the corrected SQL — no markdown, no backticks, no explanation
- Use SQLite-compatible syntax
- Carefully read the error message to understand exactly what went wrong
"""

def error_recovery(state: AgentState) -> dict:
    """Node: LLM rewrites the broken SQL using the error message."""
    prompt = ChatPromptTemplate.from_messages([
        ("system", SQL_FIX_SYSTEM),
        ("human",
         "Schema:\n{schema}\n\n"
         "Original question: {question}\n\n"
         "Broken SQL:\n{sql}\n\n"
         "Error message:\n{error}\n\n"
         "Fixed SQL:"),
    ])
    chain    = prompt | llm
    response = chain.invoke({
        "schema":   state["schema_context"],
        "question": state["question"],
        "sql":      state["sql_query"],
        "error":    state["error_message"],
    })
    fixed_sql = response.content.strip()
    if fixed_sql.startswith("```"):
        fixed_sql = fixed_sql.split("```")[1]
        if fixed_sql.startswith("sql"):
            fixed_sql = fixed_sql[3:]
    return {
        "sql_query":   fixed_sql.strip(),
        "retry_count": state["retry_count"] + 1,
    }


# ── Format Response ───────────────────────────────────────────────────────────
FORMAT_SYSTEM = """You are a helpful business analyst assistant.

Given a business question and the raw SQL query results (as JSON), 
write a clear, concise natural-language answer.

Rules:
- Lead with the direct answer to the question
- Include key numbers and names from the results
- Keep it under 5 sentences unless the data requires more detail
- If results are empty, say so and suggest why
- Do not mention SQL, JSON, or technical details
"""

def format_response(state: AgentState) -> dict:
    """Node: LLM converts raw JSON results into a human-readable answer."""
    # handle total failure after all retries
    if state.get("error_message") and state["retry_count"] >= MAX_RETRIES:
        return {
            "final_answer": (
                f"I was unable to answer your question after {MAX_RETRIES} attempts. "
                f"Last error: {state['error_message']}"
            )
        }

    prompt = ChatPromptTemplate.from_messages([
        ("system", FORMAT_SYSTEM),
        ("human",
         "Question: {question}\n\n"
         "SQL used:\n{sql}\n\n"
         "Results (JSON):\n{results}\n\n"
         "Answer:"),
    ])
    chain    = prompt | llm
    response = chain.invoke({
        "question": state["question"],
        "sql":      state["sql_query"],
        "results":  state["query_result"] or "[]",
    })
    return {"final_answer": response.content.strip()}


# ── Routing ───────────────────────────────────────────────────────────────────

def route_question(state: AgentState) -> dict:
    result = llm.invoke(
        f"Is this question answerable from a B2B sales database "
        f"(tables: customers, orders, order_items, products, sales_reps)? "
        f"Answer only yes or no.\n\nQuestion: {state['question']}"
    )
    return {"needs_db": "yes" in result.content.lower()}

def out_of_scope(state: AgentState) -> dict:
    return {
        "final_answer": (
            "This question is outside the scope of the sales database. "
            "I can only answer questions about customers, orders, "
            "products, revenue, and sales reps."
        )
    }

def route_after_execution(state: AgentState) -> str:
    if state["error_message"] is None:
        return "format_response"
    if state["retry_count"] >= MAX_RETRIES:
        return "format_response"      # give up gracefully
    return "error_recovery"

def route_after_recovery(state: AgentState) -> str:
    return "sql_execution"            # always retry after a fix attempt


# ── Build Graph ───────────────────────────────────────────────────────────────
def build_graph():
    builder = StateGraph(AgentState)

    builder.add_node("route_question",   route_question)
    builder.add_node("out_of_scope",     out_of_scope)
    builder.add_node("schema_retrieval", schema_retrieval)
    builder.add_node("sql_generation",   sql_generation)
    builder.add_node("sql_execution",    sql_execution)
    builder.add_node("error_recovery",   error_recovery)
    builder.add_node("format_response",  format_response)

    builder.add_edge(START, "route_question")                        # ← fixed edge to router first
    builder.add_conditional_edges("route_question", lambda s: "schema_retrieval" if s["needs_db"] else "out_of_scope")
    builder.add_edge("schema_retrieval", "sql_generation")
    builder.add_edge("sql_generation",   "sql_execution")
    builder.add_conditional_edges("sql_execution",  route_after_execution)
    builder.add_conditional_edges("error_recovery", route_after_recovery)
    builder.add_edge("format_response",  END)
    builder.add_edge("out_of_scope",     END)                        # ← out_of_scope must exit to END

    return builder.compile()


graph = build_graph()


# ── Public Interface ──────────────────────────────────────────────────────────
def ask(question: str, verbose: bool = False) -> dict:
    """
    Ask a natural language question about the sales database.

    Returns a dict with keys:
        answer      - natural language answer
        sql         - the SQL query that was executed
        retry_count - how many error-recovery attempts were needed
        raw_results - parsed JSON results (list of dicts)
    """
    result = graph.invoke({
        "question":       question,
        "schema_context": "", 
        "sql_query":      "",
        "query_result":   None,
        "error_message":  None,
        "retry_count":    0,
        "final_answer":   "",
    })

    if verbose:
        print(f"\n{'='*60}")
        print(f"Q: {question}")
        print(f"SQL:\n{result['sql_query']}")
        if result["retry_count"] > 0:
            print(f"⚠️  Required {result['retry_count']} error-recovery attempt(s)")
        print(f"\nA: {result['final_answer']}")
        print("="*60)

    raw = []
    if result["query_result"]:
        try:
            raw = json.loads(result["query_result"])
        except Exception:
            pass

    return {
        "answer":      result["final_answer"],
        "sql":         result["sql_query"],
        "retry_count": result["retry_count"],
        "raw_results": raw,
    }


if __name__ == "__main__":
    test_questions = [
        "Who are the top 5 customers by total revenue?",
        "What is the total revenue by product category?",
        "Which sales rep closed the most orders in 2024?",
        "What is the monthly revenue trend for 2024?",
        "Which products have never been ordered?",
    ]
    for q in test_questions:
        ask(q, verbose=True)
