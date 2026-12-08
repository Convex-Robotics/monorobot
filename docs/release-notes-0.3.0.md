# monorobot 0.3.0

monorobot 0.3.0 adds API keys: an app that calls an online service, like
Anthropic or OpenRouter, can use the key of the person who runs it. What
changed since 0.2.0 is below; everything else is as in
[release-notes-0.2.0.md](release-notes-0.2.0.md).

Apps built with 0.3.0 need an engine of 0.3.0 or newer. Python 3.12 or newer.

## API keys

An app says which keys it needs in `pyproject.toml`:

```toml
[tool.monorobot]
network = true                 # an app that uses a key calls a service online
api_keys = ["openrouter"]      # one required key, from OpenRouter
```

Or one table per key, when a key may come from more than one service, or is
optional:

```toml
[[tool.monorobot.api_keys]]
name = "model"
providers = ["anthropic", "openrouter"]    # any one of them
description = "Plans each move from what you type."

[[tool.monorobot.api_keys]]
name = "speech"
providers = ["openai"]
required = false
```

Known services: `anthropic`, `openrouter`, `openai`, `gemini`, `huggingface`.
Any other name works too, and its key goes in `<NAME>_API_KEY` (or the
variable a slot names with `env`).

When a slot lists more than one service, `monorobot start` in a terminal uses
the first one whose variable is set, in the order you wrote. In Robot App
Store the person picks: a key of any listed service fills the slot, and with
several to choose from, Robot App Store asks which one and remembers it.

- **The keys stay on the person's computer.** Robot App Store keeps them in
  the Mac's Keychain, or the keyring on Linux, never on a Convex server. The
  install sheet says which keys an app uses, and that the cost goes to the
  person's own account. An update that asks for a new kind of key asks before
  it installs.
- **An app gets only the key picked for it**, while it runs, in the service's
  usual variable (`ANTHROPIC_API_KEY`, `OPENROUTER_API_KEY`, `OPENAI_API_KEY`,
  `GEMINI_API_KEY`, `HF_TOKEN`). Robot drivers and devices never get one.
  Every log blanks the key out.
- **In the app:**

```python
from monorobot.sdk import api_key, api_key_provider

key = api_key("model")                  # MissingApiKey when there is none
which = api_key_provider("model")       # "anthropic" or "openrouter"
speech = api_key("speech", required=False)   # None when there is none
```

- **From a terminal**, `monorobot start` reads the variable you exported
  (`export OPENROUTER_API_KEY=...`) and says which one each key came from.

## For the engine service

| Change | What it is |
|---|---|
| `POST /v0/runs` `keys` | The key for each slot, sent by the desktop app's shell |
| `409 needs_api_key` | A run that misses a required key; `info.slots` says which |
| `api_keys` | In `GET /v0/apps`, the catalog's versions, the install sheet and a run |
| `GET /v0/health` | Lists the word `api_keys` |

The full rules are in [monorobot/serve/README.md](../monorobot/serve/README.md),
section "API keys".
