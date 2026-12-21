# Recalculate the December pilot

This audit reads exported verdicts with Python 3.11 and the standard library. No API key or model is needed. Keep the original files private. They can contain paths, provider request IDs and excerpts.

From the project root, pass the directory containing the five original reports.

```bash
python eval/analysis/replay_pilot.py /path/to/live-reports
```

| Input | Check |
| --- | --- |
| tier2_per_sample_matrix_r1.json | Match each first-run decision and the expected labels in the committed fixtures |
| tier2_control_live_3runs.json and .md | Recount all control decisions and compare rounded costs |
| tier3_golden12_live_3runs.json and .md | Recount acceptances and compare rounded costs |

For each judge the script prints three counts, total effective USD, median latency and observed escalation count. A simulation row shows the rule, number escalated, correct control outcomes or accepted replays, and reconstructed USD. The script pairs standalone decisions by sample and repetition. Live cascades made their own calls, so the reconstructed baseline can differ.

The choice-policy experiment accepts an overridden verdict, otherwise escalating when the binary choice is uncertain or differs from the composite. This is an exploratory sensitivity check. It assumes the policy is right and does not independently establish its quality. Do not use these controls to select and then validate a new gate. See [limitations](../../docs/Benchmark-Notes.md).
