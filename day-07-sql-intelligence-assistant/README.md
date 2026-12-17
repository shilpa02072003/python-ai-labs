# Day 7: AI-Powered SQL Intelligence Assistant

A local-first, read-only SQL analysis CLI and Python library that combines deterministic SQLite `EXPLAIN QUERY PLAN` inspection and static rule checks with grounded, schema-validated advisory explanations from local Ollama (`qwen2.5-coder:7b`).

---

## Project Objective & Problem Statement

Reviewing SQL queries for performance risks often mixes guesswork with unsafe ad-hoc query execution. Running unreviewed queries against a database can mutate data or trigger expensive table scans, while asking an LLM to critique SQL without real query-plan evidence leads to hallucinated indexes, invented row counts, and unverified rewrites.

**AI-Powered SQL Intelligence Assistant** solves this with a strict separation of responsibilities:

1. **Deterministic verification first**: Validates read-only SQL safety, extracts lexical heuristics, compiles `EXPLAIN QUERY PLAN` inside a locked-down SQLite environment (without ever executing the `SELECT` against table rows), and evaluates deterministic plan rules (`SQL001`–`SQL005`).
2. **Grounded AI explanation second**: Passes only the validated SQL, optional schema DDL, `EXPLAIN QUERY PLAN` nodes, and deterministic findings to a local LLM (`qwen2.5-coder:7b`) or offline `MockLLMProvider`, validating responses against a strict JSON schema while keeping all AI-suggested SQL and indexes strictly advisory and unexecuted.

---

## Capabilities

- **Token-Aware Read-Only Safety Gate**: Lexical SQL tokenizer and validator rejecting destructive/mutating statements (`INSERT`, `UPDATE`, `DELETE`, `REPLACE`, `DROP`, `ALTER`, `ATTACH`, `PRAGMA`, transactions), stacked statements, `WITH`-based write statements, and quoted/unquoted `load_extension(...)` calls.
- **Restricted Schema Initialization & Read-Only DB Inspection**:
  - `--schema`: Validates DDL strictly (`CREATE TABLE`, `CREATE INDEX`, `CREATE UNIQUE INDEX`, `CREATE VIEW` only—rejecting triggers, virtual tables, temp objects, and DML) and initializes a fresh isolated `:memory:` database.
  - `--db`: Opens existing SQLite database files strictly via `file:...?mode=ro` URI mode with symlink/file validation.
- **Defense-in-Depth Runtime Enforcement**: Disables dynamic extension loading (`enable_load_extension(False)`), installs a `sqlite3.set_authorizer` allowlist (`SQLITE_SELECT`, `SQLITE_READ`, `SQLITE_FUNCTION` excluding `load_extension`, `SQLITE_RECURSIVE`), and runs `EXPLAIN QUERY PLAN` only.
- **Deterministic Rules Engine (`SQL001`–`SQL005`)**:
  - `SQL001` — Potential full table scan (`SCAN`, excluding internal `sqlite_*` objects and index scans)
  - `SQL002` — Temporary B-tree usage (`USE TEMP B-TREE` for `ORDER BY`, `GROUP BY`, `DISTINCT`, or set ops)
  - `SQL003` — Automatic transient index observation
  - `SQL004` — Index-assisted search (distinguishing named/covering indexes, primary key/rowid, and automatic indexes)
  - `SQL005` — Compound query plan characteristics (`COMPOUND` / `UNION` / `INTERSECT` / `EXCEPT`)
- **Graceful AI Error Isolation**: If the LLM provider or response parser fails, all deterministic findings remain intact (`ai_status="failed"`), and no fake AI explanation is ever fabricated.
- **Zero External Runtime Dependencies**: Built purely on the Python 3.14 standard library (`sqlite3`, `urllib.request`, `json`, `argparse`, `dataclasses`, `pathlib`); `pytest` is used only for testing.

---

## Architecture & Processing Flow

```text
[CLI / Python Input: SQL + optional --schema DDL or --db Path]
        │
        ▼
  safety.py + sql_tokenizer.py    ──► Rejects unsafe/stacked/WITH-write SQL; extracts SQLHeuristics
        │
        ▼
  sqlite_inspector.py             ──► mode=ro URI or isolated :memory: + enable_load_extension(False)
        │                             + set_authorizer() + EXPLAIN QUERY PLAN ONLY (SELECT never run)
        ▼
  rules.py                        ──► Deterministic tuple[PerformanceFinding, ...] (SQL001–SQL005)
        │
        ▼
  DeterministicAnalysis           ──► Preserved independently even if AI stage is skipped or fails
        │
        ├──[--no-ai]──────────────► SQLIntelligenceResult(ai_status="skipped")
        │
        └──[Mock / Ollama]────────► prompts.py ─► providers.py ─► response_parser.py
                                      │
                                      ▼
                                  SQLIntelligenceResult(ai_status="success" | "failed")
                                      │
                                      ▼
                                  reporter.py (Terminal / JSON) & app/main.py (Exit codes 0/1/2/3)
```

### Deterministic Analysis vs. Advisory AI Explanations

| Aspect | Deterministic Layer | Advisory AI Layer |
| :--- | :--- | :--- |
| **Source** | `sql_tokenizer`, `safety`, `sqlite_inspector`, `rules` | `MockLLMProvider` or local Ollama (`qwen2.5-coder:7b`) |
| **Executed on SQLite?** | `EXPLAIN QUERY PLAN` only (original `SELECT` never executed) | **Never executed** (`ai_sql_executed` is system-enforced `False`) |
| **Controls Safety Flags?** | Yes (`syntax_valid`, `is_safe_read_only`, `execution_mode`) | No; parser rejects any LLM attempt to inject/override safety fields |
| **Failure Impact** | Fails fast with exit code `1` or `3` | Preserves deterministic findings (`ai_status="failed"`, exit code `1`) |

---

## Technology Stack

- **Language**: Python 3.14 (standard library only at runtime)
- **Query Planning & Validation**: Python `sqlite3` (`EXPLAIN QUERY PLAN`, `mode=ro` URI, `set_authorizer`)
- **Local LLM**: [Ollama](https://ollama.com/) (`POST /api/chat`, `"stream": false`, `"format": "json"`, default model `qwen2.5-coder:7b`)
- **Testing**: `pytest>=8.0.0` (100% offline test suite with `MockLLMProvider` and mocked HTTP transport)

---

## Safety Model & Security Boundaries

1. **Pre-Flight Lexical Gate (`safety.py`)**: Tokenizes comments and string literals separately so dangerous keywords inside literals/comments do not cause false positives, while rejecting stacked statements, non-`SELECT` verbs, `WITH ... INSERT/UPDATE/DELETE`, and quoted/unquoted `load_extension(...)`.
2. **Restricted Schema Setup (`--schema`)**: Permits only `CREATE TABLE`, `CREATE INDEX`, `CREATE UNIQUE INDEX`, and `CREATE VIEW` inside a fresh ephemeral `:memory:` database. Triggers, virtual tables, temporary objects, DML, `DROP`, `ALTER`, `ATTACH`, and `PRAGMA` are rejected.
3. **Read-Only Existing DB Mode (`--db`)**: Validates an existing regular file, resolves symlinks safely, encodes spaces/special characters via `Path.resolve(strict=True).as_uri()`, and opens with `?mode=ro` and `uri=True`. Missing files never create a database.
4. **Runtime SQLite Lockdown**: Disables extension loading (`enable_load_extension(False)`) and installs a strict `set_authorizer` allowing only `SQLITE_SELECT`, `SQLITE_READ`, `SQLITE_FUNCTION` (denying `load_extension` across both `arg1` and `arg2`), and `SQLITE_RECURSIVE`.
5. **Non-Execution Guarantees**:
   - The original `SELECT` is never executed against table rows (only `EXPLAIN QUERY PLAN <validated_sql>` runs).
   - AI-generated `suggested_sql` and `suggested_indexes` are passive text (`advisory_only=True`, `ai_sql_executed=False`) and are never passed to SQLite.
   - Output file writes (`--output`) refuse to overwrite the SQL input file, schema file, or database file.

---

## Installation & Setup

From `day-07-sql-intelligence-assistant/`:

```powershell
# Optional: create and activate a virtual environment
py -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install test dependency (runtime uses stdlib only)
py -m pip install -r requirements.txt
```

### Ollama Model Setup (Optional for Live AI Mode)

Install [Ollama](https://ollama.com/), start the local server (`http://localhost:11434`), and pull `qwen2.5-coder:7b`:

```powershell
ollama pull qwen2.5-coder:7b
```

### Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `SQL_ASSISTANT_LLM_PROVIDER` | `mock` | Provider mode (`mock` or `ollama`) |
| `SQL_ASSISTANT_LLM_MODEL` | `qwen2.5-coder:7b` | Local Ollama model name |
| `SQL_ASSISTANT_OLLAMA_BASE_URL` | `http://localhost:11434` | Local Ollama server base URL |
| `SQL_ASSISTANT_TIMEOUT_SECONDS` | `60.0` | Positive finite timeout in seconds (increase e.g. `180` for cold model loads) |

---

## CLI Usage Examples

Exit codes: `0` = success (including `--no-ai`), `1` = operational/I/O/config/SQLite/AI failure (deterministic findings still printed), `2` = invalid/conflicting CLI arguments, `3` = unsafe or invalid SQL rejected.

### 1. Analyze Inline SQL Against the Sample Schema (Offline Mock Mode)

```powershell
py app/main.py "SELECT id, customer_id, total_cents FROM orders ORDER BY total_cents DESC" --schema samples/sample_schema.sql --mock
```

### 2. Deterministic-Only Inspection Against an Existing Database (`--no-ai`)

```powershell
py app/main.py --file my_query.sql --db path/to/database.sqlite --no-ai --json --output report.json
```

### 3. Read SQL from Standard Input with Live Ollama (`qwen2.5-coder:7b`)

```powershell
"SELECT id, placed_at, total_cents FROM orders WHERE customer_id = 42 AND placed_at >= '2026-01-01'" | py app/main.py --stdin --schema samples/sample_schema.sql --provider ollama --model qwen2.5-coder:7b --timeout 180
```

### Using the Sample Files

- [samples/sample_schema.sql](samples/sample_schema.sql) defines `customers`, `products`, `orders`, `order_items`, supporting indexes, and `recent_paid_orders` view.
- [samples/sample_queries.sql](samples/sample_queries.sql) lists five individual read-only queries demonstrating full scans (`SQL001`), index searches (`SQL004`), temporary B-tree sorting (`SQL002`), joins, and compound `UNION` queries (`SQL005`). Run any single query from the file individually.

---

## Running Tests

Run the full offline pytest suite from `day-07-sql-intelligence-assistant/`:

```powershell
py -m pytest -v
```

All unit and integration tests run offline using `MockLLMProvider`, in-memory or temporary `sqlite3` databases, and mocked HTTP transport (`urlopen_fn` / `unittest.mock.patch`). Note that on Windows environments without symlink creation privileges, the symlink test (`test_inspect_existing_database_via_symlink`) skips cleanly.

---

## Known Limitations

- **Planner metadata only**: `EXPLAIN QUERY PLAN` does not report actual table row counts, data skew, index selectivity, or execution duration. A full scan on a small table may be faster than an index lookup at runtime.
- **Heuristic scope**: `sql_tokenizer.py` provides shallow lexical heuristics rather than a full SQL AST; top-level clause flags reflect the outer `SELECT` scope, and SQLite remains authoritative for syntax and object resolution.
- **Single-statement read-only scope**: Only single read-only `SELECT` / `WITH ... SELECT` queries are accepted.
- **Local Ollama latency**: Cold-loading `qwen2.5-coder:7b` on local CPU/GPU hardware can exceed the default `60.0`s timeout; pass `--timeout 180` (or set `SQL_ASSISTANT_TIMEOUT_SECONDS=180`) when cold-starting the model.
- **No automatic execution**: Suggested SQL rewrites and `CREATE INDEX` statements from the AI layer are advisory text only and are never tested or applied automatically.
