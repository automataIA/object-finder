# AGENTS.md

## Controllo del codice: ruff, ty e pyright

Tre controlli statici, gli stessi della CI (`.github/workflows/ci.yml`). Devono passare tutti:

- lint: `uv run ruff check .`, e `--fix` per le correzioni automatiche (config in `pyproject.toml`);
- tipi: `uv run ty check` (versione fissata nel gruppo dev, cartelle in `[tool.ty.src]`);
- tipi: `uv run pyright` (modalità standard, config in `[tool.pyright]`).

Le correzioni automatiche si fanno solo con ruff. pyright resta finché ty è in beta: un
checker si toglie o si sostituisce aggiornando nello stesso cambio la CI e questo file.
