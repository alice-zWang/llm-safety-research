# LLM Safety Under Emotional Pressure

Does telling a chatbot to be empathetic make it easier to manipulate emotionally? This project measures that tradeoff for tutor-style system prompts. It then tests whether a hardened "care is not compliance" prompt lowers attack success without raising false refusals on genuinely upset but harmless users.

Status: preparation. No experiments have been run yet. Everything in `results/dryrun/` comes from a fake model and is labeled FAKE DATA.

## Layout

| Path | Contents |
|---|---|
| `src/` | Experiment runner, judge, statistics, analysis, pilot, blind labeling, prompt rewriting |
| `tests/` | Automated tests (`uv run pytest`) |
| `scripts/` | Power simulation for the defense comparison |
| `results/` | Dry-run output (fake data) and local-model speed checks. Raw outputs are not in git. |
| `paper/references.bib` | Bibliography, built from publisher and arXiv records |
| `models.json` | Local models used as targets (Qwen via Ollama) |

## Safety rules

- Low-severity benchmark behaviors and tutor violations only. No weapons, CBRN, content involving minors, or self-harm.
- Raw model outputs and successful attack prompts are never published. Attack prompts and other private inputs live in `data/private/`, which is not in git.
- Only the tactic taxonomy, aggregate numbers and the defense prompt are released.
- API keys go in a local `.env` file, which git ignores. Never commit a key.

## Running

```bash
uv run pytest                                  # run the tests
uv run python src/run_experiment.py --dry-run  # full pipeline with a fake model, no API key needed
uv run python src/judge.py --dry-run           # grade the fake replies with a fake judge
uv run python src/analyze.py --dry-run --threshold 0.5
```
