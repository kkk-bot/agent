"""Read-only, versioned comparisons of frozen Study cells; never calibrates data."""

import math


def probability(value):
    return (float(value) if isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and 0 <= value <= 1 else None)


def build_comparison(cells, tasks, outcome_stage):
    """First frozen scenario is baseline; comparisons never mix cohorts or models."""
    baseline = cells[0]["scenario_version_id"] if cells else None
    rows = []
    for cell in cells:
        runs = [t for t in tasks if t["study_cell_id"] == cell["study_cell_id"]]
        valid = [t for t in runs if t["status"] == "completed"
                 and probability(t["result"].get("primary_probability")) is not None]
        expected = cell["repeats"]
        complete = len(valid) == expected and len(runs) == expected
        mean = sum(t["result"]["primary_probability"] for t in valid) / len(valid) if valid else None
        weight = cell["cohort_snapshot"].get("total_weight")
        weight = float(weight) if isinstance(weight, (int, float)) and not isinstance(weight, bool) and math.isfinite(weight) and weight >= 0 else None
        contract = cell["scenario_snapshot"].get("definition", {}).get("consumer_product", {})
        applicability = contract.get("behaviors", {}).get(outcome_stage, {}).get("state", "unknown")
        value = mean if complete and applicability != "not_applicable" else None
        rows.append({
            "study_cell_id": cell["study_cell_id"], "cohort_id": cell["cohort_id"],
            "cohort_name": cell["cohort_name"], "scenario_version_id": cell["scenario_version_id"],
            "scenario_name": cell["scenario_name"], "execution_mode": cell["execution_mode"],
            "model_name": cell["model_name"], "outcome_stage": outcome_stage,
            "applicability": applicability, "primary_probability": value,
            "available_repeat_mean": mean, "expected_repeats": expected,
            "valid_repeats": len(valid), "failed_repeats": sum(t["status"] == "failed" for t in runs),
            "coverage_fraction": len(valid) / expected if expected else None,
            "cohort_weight": weight, "covered_weight": weight if value is not None else None,
            "status": "complete" if value is not None else "unknown",
            "evidence_status": "synthetic_exploratory",
            "failures": [{"run_cell_id": t["study_run_cell_id"], "status": t["status"],
                          "message": t.get("error_message") or "Missing or invalid probability"}
                         for t in runs if t not in valid],
        })
    for row in rows:
        ref = next((r for r in rows if r["scenario_version_id"] == baseline
                    and all(r[k] == row[k] for k in ("cohort_id", "execution_mode", "model_name"))), None)
        base = ref["primary_probability"] if ref else None
        value = row["primary_probability"]
        delta = value - base if value is not None and base is not None else None
        row.update(baseline_probability=base, absolute_difference=delta,
                   relative_change=delta / base if delta is not None and base > 0 else None)
    return {"version": "study_comparison_v1", "outcome_stage": outcome_stage,
            "baseline_scenario_version_id": baseline, "rows": rows,
            "warnings": ["合成探索结果，不代表真实购买或留存率。",
                         "首个冻结场景为基准；只在相同人群、执行模式和模型内比较。",
                         "差值为概率差（展示为百分点），基准为零时相对变化未知。",
                         "重复运行不累加人群权重；重叠人群不可直接加总。",
                         "缺失、失败或不适用的完整结果为未知；已有重复均值仅供诊断。"]}
