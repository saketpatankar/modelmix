# modelmix

**Ask several AI models the same thing, blind-judge the answers, and merge the best parts into one. No more copy-pasting between chat windows.**

Two ways to use it:

| | Needs API keys? | Best for |
|---|---|---|
| **`web/index.html`** (open in any browser, phone friendly) | No | You already have answers in different chat apps. Paste them in, get one prompt that judges and merges. |
| **`modelmix` CLI** | Yes (or a local model) | Fan one prompt out to many models in parallel, then judge and merge automatically. |

Standard library only. Python 3.11+.

## Why blind?

Models (and people) favour the answer in position A, the longer answer, and their own style. modelmix hides model names, shuffles order, and optionally judges in several rounds with different shuffles, then averages. It is not a perfect judge, but it is much fairer than "the one I read last".

## Paste mode (no keys)

Open `web/index.html`. Paste your task, paste each model's answer, tap **Build prompt**, **Copy**, and paste it into any chat model. Best results come from a model that wrote none of the answers. Offline from the terminal:

```bash
modelmix bundle claude=claude.md gpt=gpt.md gemini=gemini.md --task task.md -o combine_me.md
```

The label key (A = which model) is printed to stderr so you can unmask the winner afterwards.

## API mode

```bash
export ANTHROPIC_API_KEY=... OPENAI_API_KEY=... GEMINI_API_KEY=...
cp examples/models.json models.json        # set the model IDs you want
modelmix all examples/task.md --config models.json
```

Writes a run folder with each response, `judge.json`, `merged.md` and a `report.md` (ranking table, best parts per model, the merged version, then every original).

Step by step: `modelmix run`, then `modelmix judge RUN_DIR`, then `modelmix merge RUN_DIR`.

### Config

```json
{"models": [
   {"name": "claude", "kind": "anthropic", "model": "<model id>", "api_key_env": "ANTHROPIC_API_KEY"},
   {"name": "local",  "kind": "openai", "model": "<model>", "base_url": "http://localhost:11434/v1"}],
 "judge": "claude", "merger": "claude"}
```

Kinds: `anthropic`, `openai` (any OpenAI-compatible server, including OpenRouter, Ollama, vLLM), `gemini`. Pick model IDs yourself; they change often and none are hard-coded. Keys are read from environment variables, never from the config.

## Good to know

- Tested against a local mock server speaking all three wire formats, including blind unmasking across shuffles. **Not yet run against the live provider APIs**; if one differs, the fix is a few lines in `providers.py`.
- Pick the judge carefully: a judge that is also a contestant may favour its own style. Judging uses a different shuffle each round.
- Merging is for creative and open-ended work. For code or facts, verify the merged result.

## Develop

```bash
python -m unittest discover -s tests -v
```

## License

MIT
