# Sarvam Knowledge Fabric memory for Hermes Agent

What it does, how to install and configure it, and what it does with your data: [`src/README.md`](src/README.md).
It sits in `src/` so the Hermes plugin catalog shows it.

## Layout

`src/` is the folder Hermes installs: `src/client` talks to KF, `src/plugin` is the provider and calls it.

## Development

```bash
uv run --python 3.12 --with pytest==9.2.0 --with ruff==0.17.8 --no-project -- sh -c 'ruff check . && pytest -q'
```

Tests use a fake KF server and stand-ins for the Hermes modules, so they need neither. With Hermes on
`PYTHONPATH` they run against the real modules instead.
