from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator

from src.graph_builder import RelationGraph
from src.html_validator import HtmlValidationReport, validate_hierarchical_table
from src.prompts import JUDGE_SYSTEM_PROMPT
from src.table_builder import BuiltHierarchicalTable, build_hierarchical_table


class CriteriaScores(BaseModel):
    hierarchy_logic: float
    no_tech_noise: float
    grouping_quality: float
    readability_compactness: float
    semantic_fidelity: float

    @field_validator(
        "hierarchy_logic",
        "no_tech_noise",
        "grouping_quality",
        "readability_compactness",
        "semantic_fidelity",
    )
    @classmethod
    def _snap_to_allowed_step(cls, v: float) -> float:
        # Приводим к ближайшему допустимому значению из {0.0, 0.1, 0.2}
        clamped = max(0.0, min(0.2, float(v)))
        return round(clamped * 10) / 10


class JudgeEvaluation(BaseModel):
    criteria_scores: CriteriaScores
    final_score: float
    critique: str
    suggested_fix: str | None = None


class IterationAttempt(BaseModel):
    attempt: int
    variant_index: int
    variant_name: str
    deterministic_passed: bool
    evaluation: JudgeEvaluation | None = None


class JudgePipelineOutput(BaseModel):
    best_variant_index: int
    best_variant_name: str
    best_score: float
    best_evaluation: JudgeEvaluation
    attempts: list[IterationAttempt] = Field(default_factory=list)


def _extract_json_block(raw_text: str) -> dict[str, Any]:
    """Аккуратно извлекает JSON из ответа LLM (включая очистку <think> и ```json)."""
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError(f"Не удалось найти JSON-объект в ответе судьи:\n{raw_text[:500]}")

    return json.loads(cleaned[start : end + 1])


def format_source_tables_context(
    db_path: str | Path,
    tables: list[str],
    sample_rows: int = 2,
    used_cols: list[str] | None = None,
    max_val_len: int = 60,
) -> str:
    """Формирует компактное описание исходных таблиц (только релевантные столбцы) для судьи."""
    used_by_table: dict[str, list[str]] = {}
    if used_cols:
        for fc in used_cols:
            if "." in fc:
                t, c = fc.split(".", 1)
                used_by_table.setdefault(t, []).append(c)

    def _short(v: Any) -> Any:
        s = str(v)
        return s[:max_val_len] + "..." if len(s) > max_val_len else v

    conn = sqlite3.connect(str(db_path))
    try:
        blocks: list[str] = []
        for tbl in tables:
            cur = conn.cursor()
            cur.execute(f'PRAGMA table_info("{tbl}");')
            cols_info = cur.fetchall()
            if used_by_table.get(tbl):
                keep = set(used_by_table[tbl])
                shown_info = [r for r in cols_info if r[1] in keep]
            else:
                shown_info = cols_info[:12]

            col_names = [r[1] for r in shown_info]
            col_desc = ", ".join(f"{r[1]} ({r[2]})" for r in shown_info)
            if len(shown_info) < len(cols_info):
                col_desc += f" ... (+{len(cols_info) - len(shown_info)} omitted)"

            if col_names:
                sel = ", ".join(f'"{c}"' for c in col_names)
                cur.execute(f'SELECT {sel} FROM "{tbl}" LIMIT {sample_rows};')
                rows = cur.fetchall()
                rows_lines = [
                    "  " + str({k: _short(v) for k, v in zip(col_names, row)})
                    for row in rows
                ]
            else:
                rows_lines = []

            blocks.append(
                f"TABLE {tbl}: [{col_desc}]\n"
                f"Sample rows:\n" + ("\n".join(rows_lines) if rows_lines else "  (empty)")
            )
        return "\n\n".join(blocks)
    finally:
        conn.close()


def evaluate_hierarchical_table(
    built_table: BuiltHierarchicalTable,
    db_path: str | Path,
    llm: Any,
    system_prompt: str = JUDGE_SYSTEM_PROMPT,
    temperature: float = 0.1,
) -> JudgeEvaluation:
    """
    Запускает LLM-as-a-Judge на паре (схема исходных таблиц + срез данных + итоговый HTML)
    и возвращает структурированную оценку по шкале 0.0..1.0 с шагом 0.1.
    """
    used_cols = built_table.plan.row_hierarchy + built_table.plan.value_columns
    source_context = format_source_tables_context(
        db_path=db_path,
        tables=built_table.joined_tables,
        sample_rows=2,
        used_cols=used_cols,
    )

    slice_preview = built_table.expected_df.head(3).to_dict(orient="records")
    slice_lines = "\n".join(
        "  " + str({k: (v[:60] + "..." if isinstance(v, str) and len(v) > 60 else v) for k, v in row.items()})
        for row in slice_preview
    )

    user_prompt = (
        f"=== SOURCE RELATIONAL SCHEMA (illustrating table structures) ===\n{source_context}\n\n"
        f"=== JOINED DATA SLICE USED FOR THIS TABLE ({len(built_table.expected_df)} rows out of {built_table.total_joined_rows}, first 5 rows shown) ===\n"
        f"{slice_lines}\n\n"
        f"IMPORTANT: 100% data preservation and exact match with the database have ALREADY been verified programmatically. "
        f"Do NOT penalize the table because the sorted slice starts with different rows (e.g., 'Alternative' instead of 'Rock') than the first 2 rows of the raw SQLite tables.\n\n"
        f"=== APPLIED LAYOUT PLAN ===\n"
        f"Variant: {built_table.plan.variant_name}\n"
        f"Left row hierarchy: {built_table.plan.row_hierarchy}\n"
        f"Value columns: {built_table.plan.value_columns}\n\n"
        f"=== RESULTING HIERARCHICAL HTML TABLE ===\n{built_table.html}\n\n"
        f"Evaluate this hierarchical HTML table according to the 5 criteria and return ONLY JSON."
    )

    raw_response = llm.generate(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        temperature=temperature,
    )
    parsed = _extract_json_block(raw_response)

    criteria = CriteriaScores(**parsed["criteria_scores"])
    exact_sum = round(
        criteria.hierarchy_logic
        + criteria.no_tech_noise
        + criteria.grouping_quality
        + criteria.readability_compactness
        + criteria.semantic_fidelity,
        1,
    )

    return JudgeEvaluation(
        criteria_scores=criteria,
        final_score=exact_sum,
        critique=str(parsed.get("critique", "")).strip(),
        suggested_fix=parsed.get("suggested_fix"),
    )


def run_judge_and_refine(
    db_path: str | Path,
    valid_graph: RelationGraph,
    llm: Any,
    score_threshold: float = 0.8,
    max_attempts: int = 3,
    max_rows: int = 20,
    drop_tech_ids: bool = True,
    merge_value_runs: bool = True,
    system_prompt: str = JUDGE_SYSTEM_PROMPT,
) -> tuple[BuiltHierarchicalTable, HtmlValidationReport, JudgePipelineOutput]:
    """
    Этап 6: полный цикл оценки и итеративной доработки иерархии.
    1) Строит таблицу (Этап 4) и проверяет её детерминированно (Этап 5).
    2) Оценивает через судью (0.0..1.0 с шагом 0.1).
    3) Если score < score_threshold, перебирает альтернативные варианты дерева заголовков
       (до max_attempts) и возвращает лучший прошедший проверку вариант.
    """
    attempts_log: list[IterationAttempt] = []
    best_bundle: tuple[BuiltHierarchicalTable, HtmlValidationReport, JudgeEvaluation, int] | None = None

    # Сначала узнаём, сколько всего вариантов раскладки доступно для данного графа
    first_table, all_plans = build_hierarchical_table(
        db_path=db_path,
        valid_graph=valid_graph,
        variant_index=0,
        max_rows=max_rows,
        drop_tech_ids=drop_tech_ids,
        merge_value_runs=merge_value_runs,
    )
    n_candidates = min(max_attempts, len(all_plans))

    for idx in range(n_candidates):
        candidate_table = (
            first_table
            if idx == 0
            else build_hierarchical_table(
                db_path=db_path,
                valid_graph=valid_graph,
                variant_index=idx,
                max_rows=max_rows,
                drop_tech_ids=drop_tech_ids,
                merge_value_runs=merge_value_runs,
            )[0]
        )

        det_report = validate_hierarchical_table(candidate_table, db_path=db_path)
        if not det_report.passed:
            attempts_log.append(
                IterationAttempt(
                    attempt=idx + 1,
                    variant_index=idx,
                    variant_name=candidate_table.plan.variant_name,
                    deterministic_passed=False,
                    evaluation=None,
                )
            )
            continue

        evaluation = evaluate_hierarchical_table(
            built_table=candidate_table,
            db_path=db_path,
            llm=llm,
            system_prompt=system_prompt,
        )

        attempts_log.append(
            IterationAttempt(
                attempt=idx + 1,
                variant_index=idx,
                variant_name=candidate_table.plan.variant_name,
                deterministic_passed=True,
                evaluation=evaluation,
            )
        )

        if best_bundle is None or evaluation.final_score > best_bundle[2].final_score:
            best_bundle = (candidate_table, det_report, evaluation, idx)

        # Если порог качества достигнут, дальше перебирать варианты не нужно
        if evaluation.final_score >= score_threshold:
            break

    if best_bundle is None:
        raise RuntimeError("Ни один из вариантов таблицы не прошёл детерминированную проверку Этапа 5.")

    best_table, best_det_report, best_eval, best_idx = best_bundle
    summary = JudgePipelineOutput(
        best_variant_index=best_idx,
        best_variant_name=best_table.plan.variant_name,
        best_score=best_eval.final_score,
        best_evaluation=best_eval,
        attempts=attempts_log,
    )
    return best_table, best_det_report, summary


def print_judge_report(summary: JudgePipelineOutput) -> None:
    """Красиво печатает итоги работы судьи и цикла перегенерации."""
    print("=== ИТОГИ ОЦЕНКИ СУДЬИ (Этап 6) ===")
    print(f"Выбран вариант: [{summary.best_variant_index}] {summary.best_variant_name}")
    print(f"Итоговый балл:  {summary.best_score:.1f} / 1.0\n")

    cs = summary.best_evaluation.criteria_scores
    print("Разбивка по критериям (по 0.2 макс.):")
    print(f"  • Логичность вложенности (hierarchy_logic):       {cs.hierarchy_logic:.1f}")
    print(f"  • Отсутствие тех. шума (no_tech_noise):           {cs.no_tech_noise:.1f}")
    print(f"  • Качество группировки (grouping_quality):        {cs.grouping_quality:.1f}")
    print(f"  • Компактность (readability_compactness):         {cs.readability_compactness:.1f}")
    print(f"  • Смысл заголовков (semantic_fidelity):           {cs.semantic_fidelity:.1f}")

    print(f"\nКомментарий судьи: {summary.best_evaluation.critique}")
    if summary.best_evaluation.suggested_fix:
        print(f"Рекомендация:      {summary.best_evaluation.suggested_fix}")

    if len(summary.attempts) > 1:
        print("\nИстория попыток перегенерации:")
        for att in summary.attempts:
            sc = f"{att.evaluation.final_score:.1f}" if att.evaluation else "FAIL (Этап 5)"
            print(f"  Попытка {att.attempt} [{att.variant_name}] -> {sc}")