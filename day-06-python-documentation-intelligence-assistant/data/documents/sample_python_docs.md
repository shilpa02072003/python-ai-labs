# Python Exception Handling Guide

Python uses exceptions to signal errors and unexpected conditions during execution. Instead of silently returning error codes, Python raises an exception object that unwinds the call stack until a matching handler catches it.

## `try` and `except` Blocks

The `try` and `except` statement lets a program intercept runtime errors and recover cleanly. Code that might fail runs inside the `try` block, and one or more `except` clauses handle specific exception types.

```python
def parse_port(raw_value: str) -> int:
    try:
        return int(raw_value)
    except ValueError as exc:
        raise ValueError(f"Invalid port number: {raw_value!r}") from exc
```

Catching specific exception classes (such as `ValueError`, `KeyError`, or `FileNotFoundError`) is strongly preferred over a bare `except:` clause, because bare handlers can accidentally hide `KeyboardInterrupt` or programming bugs.

A single `except` clause can catch multiple exception types using a tuple:

```python
try:
    result = int(user_input)
    ratio = 100 / result
except (ValueError, ZeroDivisionError) as exc:
    print(f"Cannot compute ratio: {exc}")
```

An optional `else` block runs only when the `try` block completes without raising any exception. Keeping follow-up code in `else` avoids catching errors from unrelated operations.

## The `finally` Clause

A `finally` block defines cleanup actions that execute whether or not an exception was raised inside `try`. Even if an exception is unhandled, or if `try` or `except` executes a `return`, `break`, or `continue`, Python runs the `finally` block before leaving the statement.

```python
resource = open_connection()
try:
    process(resource)
finally:
    resource.close()
```

Common uses for `finally` include closing files, releasing locks, and cleaning up temporary state. Context managers (`with` statements) often encapsulate this `try ... finally` cleanup pattern automatically.

## Raising Exceptions

Use the `raise` statement to trigger an exception explicitly when an invariant or precondition is violated.

```python
def withdraw(balance: float, amount: float) -> float:
    if amount <= 0:
        raise ValueError("Withdrawal amount must be positive.")
    if amount > balance:
        raise RuntimeError("Insufficient funds.")
    return balance - amount
```

Inside an `except` block, writing `raise` with no arguments re-raises the active exception while preserving the original traceback. When translating one error into another, use `raise NewError("context") from original_exc` to preserve the exception chain (`__cause__`).

Custom application exceptions should inherit from `Exception` (or a more specific built-in subclass like `ValueError`), never from `BaseException` directly, so standard `except Exception:` handlers can catch them safely.
