"""Load screened policy texts from the Excel screening workbook.

Expected workbook columns:
- 筛选结论: only rows equal to ``保留`` are included by default
- 原文全文_截断: policy text used by the scoring engine
- 政策方向: curated industry tags; every tag except ``其他`` becomes ``PolicyDocument.industry``
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

from policy_poc.industry_resolver import parse_policy_direction
from policy_poc.schemas import PolicyDocument

DEFAULT_SHEET_NAME = "截图筛选结果_含原文"
DEFAULT_KEEP_VALUE = "保留"

COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "title": ("标题", "列表标题", "政策标题"),
    "text": ("原文全文_截断", "原文全文", "原文片段", "详情页正文摘要"),
    "decision": ("筛选结论", "结论", "筛选结果"),
    "direction": ("政策方向", "行业方向", "产业方向"),
    "date": ("发布日期", "成文日期", "列表日期"),
    "agency": ("发布机构", "发文机构"),
    "url": ("原文链接", "详情页链接", "链接"),
    "relatedness": ("相关度",),
    "text_path": ("原文文本路径", "原文本地路径"),
}


def load_policy_documents_from_excel(
    excel_path: str | Path,
    sheet_name: str = DEFAULT_SHEET_NAME,
    keep_value: str = DEFAULT_KEEP_VALUE,
    rules: dict[str, Any] | None = None,
    text_column: str | None = None,
    direction_column: str | None = None,
    decision_column: str | None = None,
    prefer_text_file: bool = False,
) -> list[PolicyDocument]:
    """Load valid policy documents from a screening result workbook.

    Args:
        excel_path: xlsx path.
        sheet_name: source sheet. The crawler workbook uses ``截图筛选结果_含原文``.
        keep_value: rows with ``筛选结论 == keep_value`` are retained.
        rules: optional rules.yaml dict used for industry tag -> code mapping.
        text_column: override for policy text column.
        direction_column: override for policy direction column.
        decision_column: override for screening decision column.
        prefer_text_file: if true, read full text from ``原文文本路径`` when the file exists;
            otherwise use ``原文全文_截断`` exactly as requested.
    """
    excel_path = Path(excel_path)
    df = pd.read_excel(excel_path, sheet_name=sheet_name, dtype=str).fillna("")

    columns = _resolve_columns(
        df,
        overrides={
            "text": text_column,
            "direction": direction_column,
            "decision": decision_column,
        },
    )

    docs: list[PolicyDocument] = []
    for zero_based_idx, row in df.iterrows():
        decision = _clean_cell(row.get(columns["decision"], ""))
        if decision != keep_value:
            continue

        text = _clean_cell(row.get(columns["text"], ""))
        if prefer_text_file and columns.get("text_path"):
            text = _read_text_file_if_available(excel_path.parent, row.get(columns["text_path"], "")) or text
        if not text:
            continue

        direction_value = row.get(columns["direction"], "") if columns.get("direction") else ""
        industry_terms = parse_policy_direction(direction_value, rules=rules)

        title = _first_non_empty(row, columns, ["title"])
        if not title:
            title = _title_from_text(text)

        source_url = _first_non_empty(row, columns, ["url"])
        effective_date = _first_non_empty(row, columns, ["date"])
        agency = _first_non_empty(row, columns, ["agency"])
        relatedness = _first_non_empty(row, columns, ["relatedness"])
        source_text_path = _first_non_empty(row, columns, ["text_path"])

        policy_id = _make_policy_id(title=title, source_url=source_url, row_number=int(zero_based_idx) + 2)

        docs.append(
            PolicyDocument(
                policy_id=policy_id,
                title=title,
                text=text,
                effective_date=effective_date,
                industry=industry_terms,
                target_industries=list(industry_terms),
                source_url=source_url,
                source_file=str(excel_path),
                metadata={
                    "excel_sheet": sheet_name,
                    "excel_row_number": int(zero_based_idx) + 2,
                    "screening_decision": decision,
                    "relatedness": relatedness,
                    "policy_direction_raw": _clean_cell(direction_value),
                    "agency": agency,
                    "source_text_path": source_text_path,
                },
            )
        )

    return docs


def policy_documents_to_dataframe(docs: list[PolicyDocument], include_text: bool = True) -> pd.DataFrame:
    """Convert loaded policy documents into a flat DataFrame for inspection/export."""
    records: list[dict[str, Any]] = []
    for doc in docs:
        record = {
            "policy_id": doc.policy_id,
            "title": doc.title,
            "effective_date": doc.effective_date,
            "industry": "、".join(doc.industry),
            "target_industries": "、".join(doc.target_industries),
            "source_url": doc.source_url,
            "screening_decision": doc.metadata.get("screening_decision", ""),
            "relatedness": doc.metadata.get("relatedness", ""),
            "policy_direction_raw": doc.metadata.get("policy_direction_raw", ""),
            "agency": doc.metadata.get("agency", ""),
            "excel_row_number": doc.metadata.get("excel_row_number", ""),
        }
        if include_text:
            record["text"] = doc.text
        records.append(record)
    return pd.DataFrame(records)


def save_policy_documents(
    docs: list[PolicyDocument],
    output_dir: str | Path,
    csv_name: str = "valid_policies.csv",
    jsonl_name: str = "valid_policies.jsonl",
) -> dict[str, str]:
    """Save loaded policy documents as CSV and JSONL."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / csv_name
    jsonl_path = output_dir / jsonl_name

    policy_documents_to_dataframe(docs).to_csv(csv_path, index=False, encoding="utf-8-sig")
    with jsonl_path.open("w", encoding="utf-8") as f:
        for doc in docs:
            f.write(json.dumps(doc.model_dump(), ensure_ascii=False, default=str) + "\n")

    return {"csv": str(csv_path), "jsonl": str(jsonl_path)}


def _resolve_columns(df: pd.DataFrame, overrides: dict[str, str | None]) -> dict[str, str]:
    resolved: dict[str, str] = {}
    for key, aliases in COLUMN_ALIASES.items():
        override = overrides.get(key)
        if override:
            if override not in df.columns:
                raise ValueError(f"指定列不存在：{override}")
            resolved[key] = override
            continue

        matched = next((column for column in aliases if column in df.columns), None)
        if matched:
            resolved[key] = matched

    required = ["decision", "text", "direction"]
    missing = [key for key in required if key not in resolved]
    if missing:
        available = "、".join(map(str, df.columns))
        raise ValueError(f"缺少必要列：{missing}；当前可用列：{available}")

    return resolved


def _clean_cell(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    if text.lower() in {"nan", "none", "null"}:
        return ""
    return text


def _first_non_empty(row: pd.Series, columns: dict[str, str], keys: list[str]) -> str:
    for key in keys:
        column = columns.get(key)
        if not column:
            continue
        value = _clean_cell(row.get(column, ""))
        if value:
            return value
    return ""


def _title_from_text(text: str, max_len: int = 80) -> str:
    compact = " ".join((text or "").split())
    return compact[:max_len] or "未命名政策"


def _make_policy_id(title: str, source_url: str, row_number: int) -> str:
    seed = f"{title}|{source_url}|{row_number}"
    digest = hashlib.sha1(seed.encode("utf-8")).hexdigest()[:10].upper()
    return f"POL-{row_number:04d}-{digest}"


def _read_text_file_if_available(base_dir: Path, maybe_path: Any) -> str:
    raw_path = _clean_cell(maybe_path)
    if not raw_path:
        return ""

    path = Path(raw_path)
    if not path.is_absolute():
        path = base_dir / path
    if not path.exists() or not path.is_file():
        return ""

    for encoding in ("utf-8", "utf-8-sig", "gb18030", "gbk"):
        try:
            return path.read_text(encoding=encoding).strip()
        except UnicodeDecodeError:
            continue
    return ""
