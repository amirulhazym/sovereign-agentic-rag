"""Deterministic read-only tabular aggregation executor over persisted .xlsx/.csv datasets."""

import re
from collections import defaultdict
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class TabularQuerySpec(BaseModel):
    """Structured read-only query specification for deterministic numeric/grouping analysis."""

    model_config = ConfigDict(frozen=True)

    table_name: str | None = None
    filters: dict[str, Any] = Field(default_factory=dict)
    group_by: str | None = None
    metric_column: str | None = None
    aggregation: Literal["sum", "avg", "min", "max", "count", "rows"] = "rows"
    limit: int = Field(default=50, ge=1, le=500)


class TabularQueryResult(BaseModel):
    """Exact deterministic result returned by execute_tabular_query (zero LLM arithmetic)."""

    model_config = ConfigDict(frozen=True)

    table_name: str
    matched_row_count: int
    columns: list[str]
    aggregation: str
    metric_column: str | None = None
    group_by: str | None = None
    scalar_value: float | int | None = None
    rows: list[dict[str, Any]] = Field(default_factory=list)


def _to_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return float(val)
    text = str(val).strip()
    if not text:
        return None
    cleaned = re.sub(r"^(?:RM|MYR|USD|\$|EUR)\s*", "", text, flags=re.IGNORECASE)
    cleaned = cleaned.replace(",", "").rstrip("%").strip()
    try:
        return float(cleaned)
    except ValueError:
        return None


def _matches_filters(row: dict[str, Any], filters: dict[str, Any]) -> bool:
    if not filters:
        return True
    lowered_row = {str(k).strip().lower(): v for k, v in row.items()}
    for col, expected in filters.items():
        actual = lowered_row.get(str(col).strip().lower())
        if actual is None:
            return False
        if isinstance(expected, (int, float)) and not isinstance(expected, bool):
            actual_num = _to_float(actual)
            if actual_num is None or abs(actual_num - float(expected)) > 1e-9:
                return False
        else:
            if str(actual).strip().lower() != str(expected).strip().lower():
                return False
    return True


def _resolve_column_name(columns: list[str], requested: str | None) -> str | None:
    if not requested:
        return None
    target = requested.strip().lower()
    for col in columns:
        if col.strip().lower() == target:
            return col
    raise ValueError(f"Column '{requested}' not found. Available columns: {columns}")


def _aggregate_values(
    values: list[float], agg: Literal["sum", "avg", "min", "max", "count"]
) -> float | int:
    if agg == "count":
        return len(values)
    if not values:
        return 0.0
    if agg == "sum":
        return round(sum(values), 6)
    if agg == "avg":
        return round(sum(values) / len(values), 6)
    if agg == "min":
        return round(min(values), 6)
    if agg == "max":
        return round(max(values), 6)
    return 0.0


def execute_tabular_query(dataset: Any, spec: TabularQuerySpec) -> TabularQueryResult:
    """Execute deterministic filter/group/aggregate queries over a TabularDatasetRecord."""
    columns: list[str] = list(dataset.columns)
    all_rows: list[dict[str, Any]] = list(dataset.rows)
    matched = [r for r in all_rows if _matches_filters(r, spec.filters)]

    resolved_group = _resolve_column_name(columns, spec.group_by)
    resolved_metric = _resolve_column_name(columns, spec.metric_column)

    if spec.aggregation == "rows":
        return TabularQueryResult(
            table_name=dataset.table_name,
            matched_row_count=len(matched),
            columns=columns,
            aggregation="rows",
            rows=matched[: spec.limit],
        )

    if resolved_group is not None:
        buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in matched:
            key = str(row.get(resolved_group, "")).strip() or "(empty)"
            buckets[key].append(row)

        grouped_rows: list[dict[str, Any]] = []
        for group_val, group_items in sorted(buckets.items()):
            if spec.aggregation == "count":
                agg_val: float | int = len(group_items)
            else:
                if resolved_metric is None:
                    raise ValueError(
                        f"metric_column is required for aggregation '{spec.aggregation}'."
                    )
                nums = [
                    num
                    for item in group_items
                    if (num := _to_float(item.get(resolved_metric))) is not None
                ]
                agg_val = _aggregate_values(nums, spec.aggregation)
            grouped_rows.append(
                {
                    "group": group_val,
                    "count": len(group_items),
                    "value": agg_val,
                }
            )
        return TabularQueryResult(
            table_name=dataset.table_name,
            matched_row_count=len(matched),
            columns=["group", "count", "value"],
            aggregation=spec.aggregation,
            metric_column=resolved_metric,
            group_by=resolved_group,
            rows=grouped_rows[: spec.limit],
        )

    if spec.aggregation == "count":
        scalar: float | int = len(matched)
    else:
        if resolved_metric is None:
            raise ValueError(f"metric_column is required for aggregation '{spec.aggregation}'.")
        nums = [
            num
            for item in matched
            if (num := _to_float(item.get(resolved_metric))) is not None
        ]
        scalar = _aggregate_values(nums, spec.aggregation)

    return TabularQueryResult(
        table_name=dataset.table_name,
        matched_row_count=len(matched),
        columns=columns,
        aggregation=spec.aggregation,
        metric_column=resolved_metric,
        scalar_value=scalar,
        rows=matched[: min(spec.limit, 10)],
    )
