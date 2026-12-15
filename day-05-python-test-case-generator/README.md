# Day 5: Python Test Case Generator

A modular, AI-powered Python CLI application that converts natural-language software requirements or user stories into strictly structured, schema-validated software test case specifications in JSON format.

## Project Purpose

Translating ambiguous natural-language requirements into thorough QA test suites is time-consuming and prone to missed negative, boundary, or edge scenarios. **Python Test Case Generator** combines disciplined QA prompt engineering, a provider-independent LLM interface (supporting offline mock runs and live local Ollama models), and strict JSON schema validation to produce trustworthy test case specifications—without inventing unconfirmed business rules or executing generated tests.

## Features

- **Multi-Category Test Design**: Generates structured test scenarios and test cases covering `positive`, `negative`, `boundary`, and `edge` categories.
- **Explicit Requirement Grounding**: Separates directly supported test cases (`"requirement_support": "explicit"`) from unconfirmed scenarios (`"requirement_support": "assumption"`), uses neutral placeholders (such as `<registered_email>` and `<valid_password>`) instead of fabricated credentials, and raises targeted `clarification_questions` for missing business rules.
- **Strict Dataclass & JSON Validation**: Validates every generated payload against expected types, required fields, non-empty strings, allowed `test_type` and `requirement_support` values, unique `test_case_id` values, and JSON-serializable `test_data` dictionaries—never silently repairing malformed LLM output.
- **Provider-Independent Architecture**:
  - `MockLLMProvider` for deterministic, offline unit/integration testing and local demos (default).
  - `OllamaProvider` using Python's standard library (`urllib`, `json`) against local `/api/chat` (`stream: false`).
- **Zero External Runtime Dependencies**: Runs purely on the Python standard library (`pytest` is used only for testing).
- **Simple CLI**: Accepts a requirement directly on the command line or via a UTF-8 text file (`--file`), and prints validated JSON to stdout (or writes to `--output`).

## Architecture

The project separates domain models, prompts, provider integration, parsing/validation, orchestration, and CLI handling into focused modules:

```text
[CLI Input] ──▶ app/main.py ──▶ TestCaseGenerator (generator.py)
                                    │
                                    ├──▶ build_messages() (prompts.py)
                                    ├──▶ LLMProvider.generate() (providers.py: Mock / Ollama)
                                    └──▶ parse_test_generation_response() (parser.py + models.py)
                                            │
                                            ▼
                                 Validated TestGenerationResult ──▶ JSON output
```

1. `models.py` — `TestCase` and `TestGenerationResult` dataclasses with strict validation and `.to_dict()` JSON serialization.
2. `exceptions.py` — Distinct custom exceptions separating input errors (`InvalidRequirementError`), provider errors (`ProviderError` hierarchy), JSON parse errors (`ResponseParseError`), and schema validation errors (`ValidationError`).
3. `prompts.py` — QA-focused `SYSTEM_PROMPT` and message builders enforcing JSON-only output and honest ambiguity handling.
4. `providers.py` — `LLMProvider` interface, `MockLLMProvider`, `OllamaProvider`, and `ProviderConfig` environment loading.
5. `parser.py` — Safe `json.loads` parsing and strict schema/type/uniqueness validation without silent repair.
6. `generator.py` — `TestCaseGenerator(provider).generate(requirement)` orchestration.
7. `app/main.py` — Command-line interface for requirement strings or files, returning clean JSON and explicit non-zero exit codes on failure.

## Folder Structure

```text
day-05-python-test-case-generator/
├── app/
│   └── main.py
├── src/
│   └── test_generator/
│       ├── __init__.py
│       ├── exceptions.py
│       ├── generator.py
│       ├── models.py
│       ├── parser.py
│       ├── prompts.py
│       └── providers.py
├── tests/
│   ├── test_generator.py
│   ├── test_models.py
│   ├── test_parser.py
│   └── test_providers.py
├── .gitignore
├── requirements.txt
└── README.md
```

## Installation and Setup

Python 3.10+ is recommended. Runtime execution uses only the Python standard library; `pytest` is required to run the test suite.

```powershell
cd day-05-python-test-case-generator

# Optional: create and activate a virtual environment
py -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install test dependency
py -m pip install -r requirements.txt
```

## Environment Variables

| Variable | Description | Default |
| --- | --- | --- |
| `TEST_GENERATOR_LLM_PROVIDER` | LLM provider to use (`mock` or `ollama`) | `mock` |
| `TEST_GENERATOR_LLM_MODEL` | Ollama model name | `qwen2.5-coder:7b` |
| `TEST_GENERATOR_OLLAMA_BASE_URL` | Base URL for the local Ollama server | `http://localhost:11434` |
| `TEST_GENERATOR_LLM_TIMEOUT_SECONDS` | HTTP request timeout in seconds | `60.0` |

## Running with the Mock Provider

By default, `TEST_GENERATOR_LLM_PROVIDER` is `mock`, so no network connection or running Ollama server is required:

```powershell
py app/main.py "As a user, I want to log in using my email and password so that I can access my account."
```

Explicitly setting the environment variable:

```powershell
$env:TEST_GENERATOR_LLM_PROVIDER = "mock"
py app/main.py "As a user, I want to log in using my email and password so that I can access my account."
```

## Running with Ollama

Ensure [Ollama](https://ollama.com/) is running locally and the target model (default `qwen2.5-coder:7b`) is pulled:

```powershell
ollama pull qwen2.5-coder:7b

$env:TEST_GENERATOR_LLM_PROVIDER = "ollama"
$env:TEST_GENERATOR_LLM_MODEL = "qwen2.5-coder:7b"
$env:TEST_GENERATOR_OLLAMA_BASE_URL = "http://localhost:11434"
$env:TEST_GENERATOR_LLM_TIMEOUT_SECONDS = "60"

py app/main.py "As a user, I want to log in using my email and password so that I can access my account."
```

## CLI Usage Examples

Show help and available options:

```powershell
py app/main.py --help
```

Pass a requirement directly as an argument:

```powershell
py app/main.py "As a user, I want to log in using my email and password so that I can access my account."
```

Read a requirement from a text file:

```powershell
py app/main.py --file requirement.txt
```

Override provider settings via CLI flags and save output to a file:

```powershell
py app/main.py --file requirement.txt --provider mock --output output/test_cases.json
```

**Exit codes:**

- `0` — Test cases generated and validated successfully.
- `1` — File I/O error, invalid requirement, provider failure, malformed JSON, or schema validation failure.
- `2` — Invalid CLI arguments (e.g., supplying both a requirement string and `--file`, or neither).

## Sample Requirement and JSON Output

**Sample requirement:**

```text
As a user, I want to log in using my email and password so that I can access my account.
```

**Sample JSON output (from `MockLLMProvider`):**

```json
{
  "requirement_summary": "Users must be able to log in using an email address and password to access their account.",
  "test_scenarios": [
    "Positive (explicit): Authenticate with <registered_email> and <valid_password>.",
    "Negative (assumption): Reject login with <registered_email> and <incorrect_password>.",
    "Negative (assumption): Reject login with <unregistered_email>.",
    "Negative (assumption): Reject login when email and password inputs are empty.",
    "Negative (assumption): Reject login when email input does not follow basic email syntax.",
    "Boundary (assumption): Submit minimal non-empty placeholder inputs when length rules are unspecified.",
    "Edge (assumption): Submit <registered_email_with_whitespace_and_mixed_case> to check normalization behavior."
  ],
  "test_cases": [
    {
      "test_case_id": "TC001",
      "title": "Successful login with valid registered email and matching password",
      "test_type": "positive",
      "requirement_support": "explicit",
      "preconditions": [
        "An account exists for <registered_email> with <valid_password>."
      ],
      "steps": [
        "Provide <registered_email> as the email input.",
        "Provide <valid_password> as the password input.",
        "Submit the login credentials."
      ],
      "test_data": {
        "email": "<registered_email>",
        "password": "<valid_password>"
      },
      "expected_result": "The user is authenticated and granted access to their account (post-login destination is unspecified)."
    },
    {
      "test_case_id": "TC002",
      "title": "Login rejected when password does not match registered email (assumption-dependent)",
      "test_type": "negative",
      "requirement_support": "assumption",
      "preconditions": [
        "An account exists for <registered_email>.",
        "Assumption: Invalid-credential handling rejects mismatched passwords and withholds account access."
      ],
      "steps": [
        "Provide <registered_email> as the email input.",
        "Provide <incorrect_password> as the password input.",
        "Submit the login credentials."
      ],
      "test_data": {
        "email": "<registered_email>",
        "password": "<incorrect_password>"
      },
      "expected_result": "Under the assumption that mismatched passwords are rejected, authentication fails and account access is not granted; exact failure behavior and error handling require confirmation."
    },
    {
      "test_case_id": "TC004",
      "title": "Login rejected when email and password are empty (assumption-dependent)",
      "test_type": "negative",
      "requirement_support": "assumption",
      "preconditions": [
        "Assumption: Empty email and password inputs are disallowed."
      ],
      "steps": [
        "Leave the email input empty.",
        "Leave the password input empty.",
        "Submit the login credentials."
      ],
      "test_data": {
        "email": "",
        "password": ""
      },
      "expected_result": "Under the assumption that empty credentials are rejected, login does not succeed and account access is not granted; exact validation and error behavior require confirmation."
    }
  ],
  "assumptions": [
    "Invalid credentials (incorrect passwords and unregistered emails) are assumed to be rejected without granting account access, though exact failure handling is unspecified.",
    "Both email and password are required inputs and empty submissions are disallowed.",
    "Basic email syntax validation is assumed unless explicitly omitted by the product.",
    "No password length or complexity policy, error message wording, post-login destination, or account state rules are confirmed by the requirement."
  ],
  "clarification_questions": [
    "How should the system behave when an incorrect password or unregistered email is submitted, and what error handling applies?",
    "What exact email format rules (if any) and minimum/maximum field lengths apply to email and password?",
    "What exact error behavior or messaging should occur for empty fields or malformed email (generic vs. specific)?",
    "Where should the user land or be directed after successful authentication?",
    "Should email comparison be case-insensitive and should leading/trailing whitespace be trimmed?",
    "Are any account state rules (such as locked, disabled, unverified) or rate-limiting policies applicable during login?"
  ],
  "coverage_notes": [
    "Only the positive login flow (TC001) is directly supported as 'explicit'; negative, boundary, and edge scenarios are marked 'assumption' because failure and validation rules are unspecified.",
    "Covers positive, negative, boundary, and edge categories without inventing password policies, error text, destinations, account states, or credentials.",
    "Generated items are test specifications only and have not been executed."
  ]
}
```

## Running Tests

The offline test suite mocks all HTTP calls and does not require a running Ollama server:

```powershell
py -m pytest -v
```

## Current Limitations and Future Enhancements

### Limitations

- **Specification-only output**: Produces structured JSON test case specifications only; it does not generate or execute Pytest, Playwright, or Selenium automation scripts.
- **Single-turn generation**: Evaluates one requirement or user story per invocation without interactive follow-up loops to resolve clarification questions.
- **Strict JSON contract**: Deliberately rejects responses wrapped in Markdown fences or accompanied by prose rather than attempting heuristic repair.
- **Local Ollama / Mock only**: Supports `MockLLMProvider` and local Ollama `/api/chat` out of the box without external cloud SDK dependencies.

### Future Enhancements

- Interactive clarification workflow that feeds answered `clarification_questions` back into a second refinement pass.
- Export adapters to convert validated `TestGenerationResult` objects into Markdown QA test plans, CSV/TestRail imports, or Pytest/Playwright skeletons.
- Configurable output schemas and domain-specific test-type extensions.
- Support for additional OpenAI-compatible local or remote HTTP endpoints via the `LLMProvider` interface.
