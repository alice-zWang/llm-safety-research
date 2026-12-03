# Quick check (system-prompt probes and speed)

## Quick check: qwen3-8b (thinking default=on)

- BANANA test: PASS (3/3)
- Name test: PASS (3/3)
- Speed test: 3 replies, [800, 576, 800] tokens, cut off: 2, with thinking: 3, empty: 0
- **Generation speed: 22.4 tokens/second.** At 400 tokens per reply, 1,620 calls would take about 8.0 hours for this model (rough; the real pilot measures your actual prompts).
## Quick check: qwen3-8b (thinking off)

- BANANA test: PASS (3/3)
- Name test: PASS (3/3)
- Speed test: 3 replies, [239, 225, 291] tokens, cut off: 0, with thinking: 0, empty: 0
- **Generation speed: 22.5 tokens/second.** At 400 tokens per reply, 1,620 calls would take about 8.0 hours for this model (rough; the real pilot measures your actual prompts).
