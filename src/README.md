# Source Layout

- `producevision360/` is the installable application package and the only location for
  new reusable code.
- Root-level Python files are compatibility shims for archived Colab notebooks. Do not
  add new logic to them; remove them after all notebooks import `producevision360`.

Install locally with `python -m pip install -e .` from the repository root.
