# Installing & distributing Tracer as a package

Tracer is a standard `src`-layout Python package (PEP 621 `pyproject.toml`,
hatchling backend). Any project — a LangGraph agent, a FastAPI service, a script
— can install it and `import tracer` without living in this repo.

**Verified:** the built wheel installs into a clean venv and works from an
unrelated directory, with `pricing.yaml` bundled (a `claude-opus-4-8` call prices
correctly from the installed package, not the source tree).

---

## Install it in another project — pick one

### 1. Editable (you're developing Tracer alongside your app)
```bash
pip install -e "/Users/kaustavmukherjee/PROJECTS/tracer[langgraph,prometheus]"
```
Changes to Tracer's source take effect immediately in your app.

### 2. From a built wheel (share a file, no PyPI)
```bash
# in the tracer repo
python -m build                       # -> dist/tracer-0.3.0-py3-none-any.whl

# in / for your other project
pip install "/path/to/tracer-0.3.0-py3-none-any.whl[langgraph,prometheus]"
```

### 3. Straight from git (a repo, still no PyPI)
```bash
pip install "tracer[langgraph,prometheus] @ git+https://github.com/you/tracer.git"
# or a branch/tag:  ...git+https://github.com/you/tracer.git@v0.3.0
```

### 4. From PyPI or a private index (the `pip install tracer` experience)
```bash
pip install "tracer[langgraph,prometheus]"
```
Requires publishing first — see below.

> The `[langgraph,prometheus]` part are **extras**. Install only what you use:
> `[anthropic]`, `[openai]`, `[gemini]`, `[langchain]`, `[langgraph]`, `[crewai]`,
> `[otel]`, `[prometheus]`, or `[all]`. The core install pulls only pydantic,
> pyyaml and wrapt — Tracer instruments whatever SDK is already in your app.

---

## Using it once installed (any directory)

```python
import tracer
from tracer.exporters import PrometheusExporter
from tracer.integrations import TracerCallbackHandler

tracer.init(exporters=[PrometheusExporter(port=9464)])
tracer.instrument_all()
handler = TracerCallbackHandler()
# ... your LangGraph agent, unchanged; pass config={"callbacks":[handler]} to invoke()
```

Nothing needs to be in Tracer's folder — it's an ordinary import.

---

## Building the distribution

```bash
pip install build            # one-time
python -m build              # writes dist/*.whl and dist/*.tar.gz
```

The wheel bundles the two non-code files the runtime needs (guaranteed by
`[tool.hatch.build.targets.wheel].artifacts` in `pyproject.toml`):

- `tracer/data/pricing.yaml` — the cost engine loads it via `__file__`; without it
  every call would price `None`.
- `tracer/py.typed` — PEP 561 marker so downstream type checkers see Tracer's types.

Verify any wheel actually contains them:
```bash
python -c "import zipfile; print('pricing' in ''.join(zipfile.ZipFile('dist/tracer-0.3.0-py3-none-any.whl').namelist()))"
```

---

## Publishing (optional)

### To a private index / artifact repo (common for internal tools)
```bash
pip install twine
twine upload --repository-url https://your-index/simple dist/*
# consumers: pip install --index-url https://your-index/simple "tracer[langgraph]"
```

### To public PyPI
```bash
twine upload dist/*
```

**⚠ The distribution name `tracer` is generic and almost certainly taken on
public PyPI.** For a public release, rename the *distribution* while keeping the
*import* name:

```toml
# pyproject.toml
[project]
name = "your-llm-tracer"     # the pip name: pip install your-llm-tracer
# ...
[tool.hatch.build.targets.wheel]
packages = ["src/tracer"]    # the import name stays: import tracer
```

Users then `pip install your-llm-tracer` but still `import tracer`. (For a private
index, `tracer` is fine — no global collision.)

Before publishing, also fill in the placeholders in `pyproject.toml`: `authors`,
`[project.urls]`, and bump `version` on each release.

---

## Housekeeping

Add build artifacts to `.gitignore` so they're never committed:
```
dist/
build/
*.egg-info/
```
