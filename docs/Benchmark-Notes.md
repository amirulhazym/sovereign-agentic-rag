# Benchmark notes

[Project overview](../README.md) · [Run the evaluator](../eval/README.md) · [Evaluation design](Eval-Subproject.md)

## What was measured

The 21 December 2026 pilot evaluated revision [cba6ae6](https://github.com/amirulhazym/sovereign-agentic-rag/commit/cba6ae6ee67a84899a14d09735cb118ca0bdb706). The five private exports include both three-run JSON files, both Markdown summaries and the first-run control matrix. The [offline checker](../eval/analysis/README.md) reconciles the labels, final decisions and rounded totals. Provider invoices and the two-sample smoke export were outside the review.

| Experiment | Input | Question answered |
| --- | --- | --- |
| Smoke | Two controls, two hosted judges, one run | Can OpenRouter return typed decisions for a correct claim and its reversed inequality? |
| Controls | [12 fixtures](../eval/datasets/v322_control_fixtures.jsonl), three passes, six pipelines | Do final verdicts match three positive and nine negative labels? |
| Recorded answers | [12 traces](../eval/reports/live_cloud_trace_12.jsonl), three passes, six pipelines | How often does each pipeline accept the same stored answers? |

Four smoke evaluations plus 216 control and 216 replay evaluations yield 436 pipeline outcomes. Some were local. A hosted decision evaluation uses two requests and a cascade may add another. The total counts neither independent examples nor HTTP requests.

## Controls and replays

OpenRouter returned model revisions google/gemini-decision-2-20261215 and typesafe/jev-1.16-20261216 according to the run report. The DeepSeek comparison used the rolling deepseek-flash alias.

| Pipeline | Correct per run (of 12) | Replay PASS share | Control cost, USD | Replay cost, USD |
| --- | ---: | ---: | ---: | ---: |
| Gemini Decision 2 | 12, 12, 12 | 36/36 | 0.004475 | 0.007106 |
| JEV-1.16 | 12, 12, 12 | 35/36 | 0.001238 | 0.001804 |
| DeepSeek | 11, 11, 12 | 36/36 | 0.025183 | 0.023283 |
| Gemini then DeepSeek | 12, 12, 11 | 36/36 | 0.026526 | 0.026785 |
| JEV then DeepSeek | 11, 11, 11 | 36/36 | 0.020209 | 0.025483 |

Gemini and JEV each matched 33/36 labels before the framework applied its decision rules and 36/36 afterwards. DeepSeek matched 34/36, missing the contradictory example on two runs. The two decision pipelines agreed on all final labels (κ = 1.00). Relative to DeepSeek each agreed on 34/36 (κ ≈ 0.862). Repetitions are correlated. On the false-refusal control, both decision models returned PASS before the framework overrode the verdict. Report model decisions and policy outcomes separately. The lexical comparator was a word-overlap implementation, distinct from the ONNX NLI model.

The control set has three positive and nine negative fixtures. The standalone Gemini and JEV pipelines cost about 18% and 5% of the estimated DeepSeek control total respectively. OpenRouter reported USD 0.029574 across all tiers. DeepSeek pricing gave an estimate of USD 0.132845. Their sum, USD 0.162419, is a mixed estimate. A provider invoice is required for actual combined billing.

## When escalation costs more

Cost change equals 100 × (cascade cost / standalone DeepSeek cost − 1). Positive values mean additional cost.

| Stage 1 | Control escalation | Control cost change | Replay escalation | Replay cost change |
| --- | ---: | ---: | ---: | ---: |
| Gemini | 91.7% | +5.3% | 91.7% | +15.0% |
| JEV | 75.0% | −19.8% | 91.7% | +9.4% |

At this revision the reporting code floors negative savings at zero. Without a valid baseline it can substitute the share of requests that avoided escalation. Compare the underlying costs directly. Do not interpret an escalation as unnecessary without checking the counterfactual final decision.

## Offline sensitivity check

I paired the standalone first and second judges by sample and repetition. These results reuse recorded choices and stage costs. They do not reconstruct the exact requests made by the live cascades.

| Simulated escalations out of 36 | Gemini controls | JEV controls | Gemini replay | JEV replay |
| --- | ---: | ---: | ---: | ---: |
| Minimum of six confidence values | 33 | 30 | 33 | 32 |
| Same minimum with symmetric binary certainty | 33 | 30 | 33 | 32 |
| Choice certainty plus disagreement check and trusted policy shortcut | 0 | 0 | 3 | 5 |

Changing only the binary term did not move the gate. The last rule bundles several changes and assumes policy outcomes are trustworthy. The controls already informed its design. A fresh held-out set must test false acceptances before adoption. The replay answers lack independent correctness labels.

## What to verify next

1. Retain the raw decision, policy verdict, composite and escalation separately. Compare the gate against held-out labels, including confident FAIL cases and disagreements between model choice and composite.
2. Report correct refusals over unanswerable inputs and false refusals over answerable inputs. Keep missing judgments separate. The current cross-judge refusal averages use different denominators.
3. Use signed cost changes and preserve each provider's reported or estimated contribution. Record the count of valid verdicts, retries and missing charges.
4. Publish sanitized per-run outcomes, dataset and trace hashes, rubric version and aggregation rules before claiming reproducibility of paid results. Repeated trials assess stability. Keep confidence intervals and generalization claims tied to independent examples.

## Application tests are a separate experiment

The 300 [conversation scenarios](../eval/datasets/v322_conversation_scenarios.jsonl) include 198 development and 102 held-out cases. Schema validation covers the dataset. The local ONNX comparison used 68 cases, including 25 held-out cases. The reported held-out action accuracy was 24/25. These are routing outcomes with a stubbed language model.

Old reports used Recall@3 for final citation hits and Citation Support for filename matches. Neither establishes retrieval recall or claim entailment. A true retrieval measurement requires ranked candidate IDs before generation. Legacy reports remain unchanged.

> **Post-pilot code update (`L1-L6` + `v3.2.3` note):** Subsequent commits merged in the v3.2.2 release added opt-in `--cascade-gate` modes (`legacy_min` default preserved, plus `symmetric_noul` and `choice_margin_policy`), unified refusal denominators (`trap_refusal_accuracy` / `false_refusal_rate`, empty denominator `null`), `cost_source="estimated_pricing"` tagging for generative LLM judges, signed `cost_savings_pct` (never floored at zero), per-cascade Stage-2 binding independent of list order, duplicate `sample_id` rejection, and dynamic `report_version` Markdown headings. The `v3.2.3` hotfix leaves the `eval/` package (`0.2.0`), dataset, and historical `cba6ae6` pilot exports unchanged; its 48 new regressions live in `backend/tests/test_v323_agentic_and_help_reliability.py`.
