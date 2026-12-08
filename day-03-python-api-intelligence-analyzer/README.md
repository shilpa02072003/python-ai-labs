# Python API Intelligence Analyzer

A modular Python CLI application that sends an HTTP `GET` request to an API endpoint, captures transport and HTTP metadata, detects response formats, recursively maps JSON structures, validates optional expected fields, writes structured JSON reports, and prints readable terminal summaries.

## Project Structure

```text
day-03-python-api-intelligence-analyzer/
├── src/
│   ├── __init__.py
│   ├── api_client.py   # URL/timeout validation, HTTP GET via requests, transport error handling
│   ├── analyzer.py     # Format detection, recursive JSON analysis, expected-field validation
│   ├── report.py       # Report assembly, pathlib JSON export, terminal summary formatter
│   └── main.py         # CLI argument parsing and end-to-end orchestration
├── tests/
│   ├── test_api_client.py
│   └── test_analyzer.py
├── sample/
│   └── sample_response.json
├── output/
├── README.md
└── requirements.txt
```

## Setup

Create and activate a virtual environment, then install dependencies:

```bash
cd day-03-python-api-intelligence-analyzer
py -m venv .venv
```

On Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

On macOS/Linux:

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

Run the CLI from the `day-03-python-api-intelligence-analyzer` directory using `py -m src.main`:

```bash
py -m src.main <url> [options]
```

### CLI Options

| Flag | Description | Default |
| --- | --- | --- |
| `url` | Target HTTP or HTTPS API endpoint URL | Required |
| `-t`, `--timeout` | Request timeout in seconds (must be > 0) | `10.0` |
| `-e`, `--expected-fields` | Expected JSON field names or dot-paths (space- or comma-separated) | `None` |
| `-o`, `--output` | Custom output path for the JSON report | `output/report_<host>_<timestamp>.json` |
| `--no-save` | Display the terminal summary without writing a JSON file | `False` |

### Example Commands

Basic endpoint inspection:

```bash
py -m src.main https://api.github.com
```

Custom timeout, expected-field validation, and explicit output file:

```bash
py -m src.main https://jsonplaceholder.typicode.com/users/1 \
  --timeout 5 \
  --expected-fields id name address.city company.name \
  --output output/user_report.json
```

Terminal-only output without creating a report file:

```bash
py -m src.main https://httpbin.org/json --no-save
```

### Example Expected Terminal Output

```text
====================================================================
Python API Intelligence Analyzer - Report Summary
====================================================================
Endpoint      : https://api.example.com/v1/users
Analyzed (UTC): 2026-12-08T14:25:22.419336+00:00
Overall Status: SUCCESS

HTTP Metadata
--------------------------------------------------------------------
Final URL     : https://api.example.com/v1/users
Status Code   : 200 OK
Response Time : 12.34 ms
Content-Type  : application/json; charset=utf-8
Payload Size  : 683 bytes
Header Count  : 1

Response Analysis
--------------------------------------------------------------------
Detected Format: json
Valid JSON     : True
Root Type      : object
Max Depth      : 4
Unique Paths   : 19
Field Names (17): active, deprecated, display_name, email, id, latency_budget_ms, meta, page, profile, region, request_id, roles, service, username, users, verified, version
Nested Objects (3): meta, users[], users[].profile
Arrays (2): users, users[].roles

Field Paths & Data Types
--------------------------------------------------------------------
  - active: boolean (depth=1)
  - latency_budget_ms: float (depth=1)
  - meta: object (depth=1)
  - meta.deprecated: null (depth=2)
  - meta.region: string (depth=2)
  - meta.request_id: string (depth=2)
  - page: integer (depth=1)
  - service: string (depth=1)
  - users: array (depth=1)
  - users[]: object (depth=2)
  - users[].id: integer (depth=3)
  - users[].profile: object (depth=3)
  - users[].profile.display_name: string (depth=4)
  - users[].profile.email: string (depth=4)
  - users[].roles: array (depth=3)
  - users[].roles[]: string (depth=4)
  - users[].username: string (depth=3)
  - users[].verified: boolean (depth=3)
  - version: string (depth=1)

Expected-Field Validation
--------------------------------------------------------------------
Result         : PASS
Expected       : service, meta.request_id, users[].profile.email
Present        : service, meta.request_id, users[].profile.email
Missing        : (none)

JSON Report Saved: output/report_api_example_com_20261208_142522Z.json
====================================================================
```

## Running Tests

All unit tests mock `requests.Session.get` using `unittest.mock.patch` and use [sample/sample_response.json](sample/sample_response.json), so no external network connection is required:

```bash
py -m pytest -v
```

## Error Handling & Exit Codes

- **Invalid URL** (`InvalidURLError`): Rejects empty URLs, missing schemes, unsupported schemes (only `http://` and `https://` are allowed), missing hosts, or whitespace.
- **Invalid Timeout** (`ValueError`): Rejects zero, negative, boolean, or non-finite timeout values.
- **Timeouts & Connection Failures** (`RequestTimeoutError`, `ConnectionFailureError`): Catches `requests.exceptions.Timeout`, `ConnectionError`, and `RequestException`, records the error in the report, and exits with code `1`.
- **HTTP 4xx/5xx Errors**: Captures status code, headers, timing, and any error payload via `APIResponse` (`is_http_error=True`), analyzes the body, records the HTTP error, and exits with code `1`.
- **Invalid JSON**: Catches `json.JSONDecodeError` safely without crashing, records the line/column failure reason, and exits with code `1`.
- **Missing Expected Fields**: Marks validation as `FAIL`, lists missing fields, and exits with code `1`.

## Limitations

- Supports HTTP `GET` requests only (no `POST`/`PUT`/`DELETE` or custom authentication flows; credentials are never hardcoded).
- Reads the full response body in memory, so very large multi-hundred-megabyte payloads are not streamed.
- Format detection relies primarily on the `Content-Type` response header and falls back to payload inspection only when `Content-Type` is omitted.
- Recursive JSON traversal is bounded by Python's default recursion limit (~1000 nested levels).
- Response content is treated strictly as passive data and is never executed or evaluated.
