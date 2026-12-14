# How to contribute

1. **Install the development environment** with [uv](https://docs.astral.sh/uv/) (Python ≥ 3.11):

   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   uv sync --python 3.12 --group dev
   ```

2. **Install the pre-commit hooks.** They run `ruff` (lint + format) and strip notebook outputs before each commit. If a hook changes files, commit again.

   ```bash
   uv run pre-commit install
   ```

3. **Create a branch from `master`**, one branch per change (one PR per branch), named `<type>/<short-kebab-description>`:

   | Type | Use for | Example |
   |---|---|---|
   | `feature/` | new functionality | `feature/oom-guard` |
   | `fix/` | bug fixes | `fix/tiling-overlap` |
   | `refactor/` | restructuring without changing behaviour | `refactor/tiler` |
   | `chore/` | environment, dependencies, CI, cleanup | `chore/torch-upgrade` |
   | `docs/` | documentation only | `docs/contributing` |
   | `test/` | tests and benchmarks only | `test/benchmark-datasets` |

   ```bash
   git checkout master && git pull
   git checkout -b feature/<short-description>
   ```

4. **Make your changes, then lint, format and test.** Add short tests for new functionality in `tests/`.

   ```bash
   uv run ruff check --fix && uv run ruff format
   uv run pytest
   ```

5. **Push and open a pull request to `master`.** CI (Ubuntu and Windows) must pass. List user-facing changes (new or removed options) in the PR description.

   ```bash
   git push -u origin <branch-name>
   ```

## Releasing a new version

The version is defined only in `pyproject.toml` (`deep_image_matching.__version__` reads it from the installed package). To bump it:

```bash
uv version --bump patch   # or minor, major
git commit -am "bump version to $(uv version --short)"
git tag "$(uv version --short)"
```

`uv version --bump` also updates `uv.lock`. Run `uv version --bump patch --dry-run` to see the result without writing it.
