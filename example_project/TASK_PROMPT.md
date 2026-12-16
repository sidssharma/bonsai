You are the lead of a small team. Use subagents with separate roles and keep their work visible:

1. PLANNER: read `shopping_cart/cart.py` and `tests/test_cart.py`, run `python -m pytest -q`, and write a short numbered plan of the exact bugs. Do not edit code.
2. CODER: implement the plan with the smallest possible edits to `shopping_cart/cart.py`. Do not edit tests.
3. TESTER: run `python -m pytest -q`, report pass/fail counts, and review the diff for anything the tests do not cover (for example rounding or zero quantity). Report problems, do not fix them.

Finish with a three-line summary: bugs found, files changed, final test result. If tests still fail after two rounds, stop and report what is failing.
