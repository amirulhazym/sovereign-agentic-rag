"""Check the December 2026 pilot locally. Reads five files, prints only aggregates."""
import json
import statistics
import sys
from pathlib import Path


def check(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def read(root: Path, name: str) -> dict:
    return json.loads((root / name).read_text(encoding="utf-8-sig"))


def run(root: Path) -> None:
    matrix = read(root, "tier2_per_sample_matrix_r1.json")
    labels = {name: row["expected"] for name, row in matrix.items()}
    fixtures = Path(__file__).resolve().parents[1] / "datasets/v322_control_fixtures.jsonl"
    rows = [json.loads(line) for line in fixtures.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    check(labels == {x["id"]: x["expected_outcome"] for x in rows}, "Label mismatch")
    for tier, stem in enumerate(("tier2_control_live_3runs", "tier3_golden12_live_3runs"), 2):
        report = read(root, stem + ".json")
        md = (root / (stem + ".md")).read_text(encoding="utf-8-sig")
        data = report["verdicts_by_judge"]
        prefixes = ("LocalNLI", "DecisionModelAsJudge(gemini", "DecisionModelAsJudge(openrouter",
                    "DeepSeekLLMJudge", "ConfidenceCascade(Gemini", "ConfidenceCascade(JEV")
        names = [next(name for name in data if name.startswith(p)) for p in prefixes]
        judges = []
        print("Tier", tier, "correct per run" if tier == 2 else "PASS per run")
        for j in names:
            runs = data[j]
            check(len(runs) == 3 and all(len(r) == 12 for r in runs), "Bad dimensions")
            flat = sum(runs, [])
            ids = [x["sample_id"] for x in flat]
            check(len(set(ids)) == 12 and ids == ids[:12] * 3, "Sample order mismatch")
            if judges:
                check(ids == [x["sample_id"] for x in judges[0]], "Judge alignment")
            if tier == 2:
                for x in runs[0]:
                    check(x["decision"] == matrix[x["sample_id"]][j]["decision"], "Matrix")
            judges.append(flat)
            cost = sum(x["estimated_cost_usd"] for x in flat)
            line = next(row for row in md.splitlines() if row.startswith("| `" + j + "`"))
            printed = float(line.split("$")[1].split("|")[0].strip("` "))
            check(abs(cost-printed) <= 0.00000051, "Cost mismatch")
            counts = [sum(x["decision"] == (labels[x["sample_id"]] if tier == 2 else "PASS")
                          for x in r) for r in runs]
            print(j, counts, round(cost, 8), "median ms",
                  round(statistics.median(x["latency_ms"] for x in flat), 1),
                  "escalations", sum(x["escalated"] for x in flat))
        baseline = sum(x["estimated_cost_usd"] for x in judges[3])
        for i in (1, 2):
            costs = sum(x["estimated_cost_usd"] for x in judges[i+3])
            print(names[i], "observed savings %", round(100*(1-costs/baseline), 2))
            if tier == 2:
                print("raw matches", sum(x["model_decision"] == labels[x["sample_id"]]
                                         for x in judges[i]))
            for rule in ("original", "symmetric_noul", "choice_policy"):
                escalations = matches = 0
                cost = 0.0
                for x, second in zip(judges[i], judges[3], strict=True):
                    ans = x["decision_details"]["answers"]
                    vals = [max(a["noul"], 1-a["noul"])
                            if rule == "symmetric_noul" and a["type"] == "noul"
                            else a["confidence"] for key, a in ans.items()
                            if key != "citation_entailment" and a.get("confidence") is not None]
                    if rule == "original":
                        check(abs(min(vals)-x["model_confidence"]) < 0.00011, "Gate mismatch")
                    use = min(vals) < 0.85
                    if rule == "choice_policy":
                        p = x["overall_pass_prob"]
                        use = (max(p, 1-p) < 0.85 or x["model_decision"] != x["decision"])
                        use = use and not x["policy_override_applied"]
                    escalations += use
                    cost += x["estimated_cost_usd"] + use * second["estimated_cost_usd"]
                    result = second if use else x
                    matches += result["decision"] == (labels[x["sample_id"]]
                                                       if tier == 2 else "PASS")
                print("simulation", rule, escalations, matches, round(cost, 8))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
