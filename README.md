# --------------------------Text-to-SQL-Agent------------------------

An AI-powered analytics assistant that converts natural language business questions into executable SQL queries. Built with **LangGraph**, **LangChain**, **OpenAI GPT**, and **FastAPI**.

---

## Features

- **Schema-Aware Retrieval** — automatically reads table structure and sample rows to ground SQL generation
- **LLM SQL Generation** — GPT generates accurate, alias-aware SQLite queries from plain English
- **Automated Error Recovery** — if execution fails, the LLM rewrites the query using the error message (up to 3 retries)
- **Natural Language Formatting** — raw query results are converted into clear business answers
- **FastAPI REST Endpoint** — expose the agent as an API for integration with dashboards or chat interfaces
- **Graceful Degradation** — returns a helpful failure message after exhausting all recovery attempts

---

## Pipeline Architecture

```
User Question
      │
      ▼
schema_retrieval     ← reads all tables, columns, types, sample rows
      │
      ▼
sql_generation       ← LLM generates SQL using schema context
      │
      ▼
sql_execution        ← executes against SQLite
      │
   error?
      │
  Yes └──► error_recovery   ← LLM rewrites SQL with error feedback
                 │                        (max 3 retries)
                 └──► sql_execution
      │
     No
      │
      ▼
format_response      ← LLM formats results as natural language
      │
      ▼
   Answer
```

---

## 🚀 Usage

### Python
```python
from agent import ask

result = ask("Who are the top 5 customers by total revenue?", verbose=True)
print(result["answer"])
print(result["sql"])
```

### REST API
```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the total revenue by product category?"}'
```

**Response:**
```json
{
  "question": "What is the total revenue by product category?",
  "answer": "Electronics leads with $142,300 in revenue, followed by Software at $89,400 and Services at $56,200.",
  "sql": "SELECT p.category, ROUND(SUM(oi.quantity * oi.unit_price * (1 - oi.discount)), 2) AS revenue FROM order_items oi JOIN products p ON oi.product_id = p.product_id JOIN orders o ON oi.order_id = o.order_id WHERE o.status = 'Completed' GROUP BY p.category ORDER BY revenue DESC",
  "retry_count": 0,
  "row_count": 3
}
```

---

## 🔁 Error Recovery Flow

| Scenario | Behaviour |
|----------|-----------|
| SQL executes cleanly | Routes directly to `format_response` |
| SQL fails (syntax/logic error) | `error_recovery` rewrites SQL with error context |
| Recovery succeeds | Re-executes fixed SQL |
| 3 consecutive failures | Returns graceful failure message |

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| Agent Orchestration | LangGraph (StateGraph) |
| LLM | OpenAI GPT-4o-mini |
| LLM Framework | LangChain |
| Database | SQLite (swappable to SQL Server / PostgreSQL) |
| API | FastAPI |
| Data Validation | Pydantic |

---

## 🔌 Swapping to SQL Server

Replace the `sqlite3` connections in `agent.py` with `pyodbc`:

```python
import pyodbc

conn = pyodbc.connect(
    "DRIVER={ODBC Driver 17 for SQL Server};"
    f"SERVER={os.environ['SQL_SERVER']};"
    f"DATABASE={os.environ['SQL_DB']};"
    f"UID={os.environ['SQL_USER']};"
    f"PWD={os.environ['SQL_PASSWORD']}"
)
```

Update the SQL generation system prompt to use T-SQL syntax instead of SQLite.

---

## 📄 License

MIT
