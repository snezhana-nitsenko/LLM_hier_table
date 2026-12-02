from __future__ import annotations

import sqlite3
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from src.table_builder import BuiltHierarchicalTable, HeaderNode

ALLOWED_TAGS = {"table", "thead", "tbody", "tr", "th", "td"}
ALLOWED_ATTRS = {"rowspan", "colspan"}


class CheckItem(BaseModel):
    name: str
    passed: bool
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class HtmlValidationReport(BaseModel):
    passed: bool
    checks: list[CheckItem] = Field(default_factory=list)
    unpacked_thead: list[list[str]] = Field(default_factory=list)
    unpacked_tbody: list[list[str]] = Field(default_factory=list)


class _StrictTableHTMLParser(HTMLParser):
    """
    Строгий парсер минималистичного HTML таблицы.
    Ловит незакрытые/перепутанные теги, запрещённые теги и атрибуты (style, class и т.п.),
    а также собирает сырые строки thead и tbody для проверки геометрии.
    """

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tag_stack: list[str] = []
        self.errors: list[str] = []

        self.in_section: str | None = None  # "thead" | "tbody"
        self.thead_rows: list[list[dict[str, Any]]] = []
        self.tbody_rows: list[list[dict[str, Any]]] = []

        self._current_row: list[dict[str, Any]] | None = None
        self._current_cell: dict[str, Any] | None = None
        self._cell_chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag_l = tag.lower()
        if tag_l not in ALLOWED_TAGS:
            self.errors.append(f"Запрещённый тег <{tag_l}>")

        attr_dict: dict[str, str] = {}
        for k, v in attrs:
            k_l = k.lower()
            if k_l not in ALLOWED_ATTRS:
                self.errors.append(f"Запрещённый атрибут '{k_l}' в теге <{tag_l}>")
            elif tag_l not in {"th", "td"}:
                self.errors.append(f"Атрибут '{k_l}' допустим только в <th>/<td>, но найден в <{tag_l}>")
            else:
                attr_dict[k_l] = "" if v is None else v

        self.tag_stack.append(tag_l)

        if tag_l in {"thead", "tbody"}:
            self.in_section = tag_l
        elif tag_l == "tr":
            if self.in_section is None:
                self.errors.append("Тег <tr> находится вне <thead> или <tbody>")
            self._current_row = []
        elif tag_l in {"th", "td"}:
            if self._current_row is None:
                self.errors.append(f"Тег <{tag_l}> находится вне <tr>")
            self._current_cell = {
                "tag": tag_l,
                "rowspan_raw": attr_dict.get("rowspan", "1"),
                "colspan_raw": attr_dict.get("colspan", "1"),
                "text": "",
            }
            self._cell_chunks = []

    def handle_data(self, data: str) -> None:
        if self._current_cell is not None:
            self._cell_chunks.append(data)

    def handle_endtag(self, tag: str) -> None:
        tag_l = tag.lower()
        if not self.tag_stack or self.tag_stack[-1] != tag_l:
            expected = self.tag_stack[-1] if self.tag_stack else "ничего"
            self.errors.append(f"Нарушена вложенность тегов: закрыт </{tag_l}>, ожидался </{expected}>")
        else:
            self.tag_stack.pop()

        if tag_l in {"th", "td"} and self._current_cell is not None:
            self._current_cell["text"] = "".join(self._cell_chunks)
            if self._current_row is not None:
                self._current_row.append(self._current_cell)
            self._current_cell = None
            self._cell_chunks = []
        elif tag_l == "tr" and self._current_row is not None:
            if self.in_section == "thead":
                self.thead_rows.append(self._current_row)
            elif self.in_section == "tbody":
                self.tbody_rows.append(self._current_row)
            self._current_row = None
        elif tag_l in {"thead", "tbody"}:
            self.in_section = None

    def finalize(self) -> None:
        if self.tag_stack:
            self.errors.append(f"Остались незакрытые теги: {self.tag_stack}")


def _unpack_section_grid(
    rows: list[list[dict[str, Any]]],
    section_name: str,
) -> tuple[list[list[str]], list[str]]:
    """
    Распаковывает секцию (thead или tbody) с учётом rowspan и colspan в плоскую 2D-матрицу.
    Возвращает (матрица, список_геометрических_ошибок).
    """
    errors: list[str] = []
    n_rows = len(rows)
    if n_rows == 0:
        return [], [f"Секция <{section_name}> пуста (нет строк <tr>)"]

    occupied: dict[tuple[int, int], str] = {}
    max_col_per_row: list[int] = [0] * n_rows

    for r_idx, row in enumerate(rows):
        c_idx = 0
        for cell_idx, cell in enumerate(row):
            # Пропускаем клетки, уже занятые rowspan сверху
            while (r_idx, c_idx) in occupied:
                c_idx += 1

            try:
                rspan = int(cell["rowspan_raw"])
                cspan = int(cell["colspan_raw"])
            except ValueError:
                errors.append(
                    f"<{section_name}> строка {r_idx}, ячейка {cell_idx}: "
                    f"нечисловой rowspan/colspan ({cell['rowspan_raw']}/{cell['colspan_raw']})"
                )
                rspan, cspan = 1, 1

            if rspan < 1 or cspan < 1:
                errors.append(
                    f"<{section_name}> строка {r_idx}, ячейка {cell_idx}: "
                    f"rowspan={rspan}, colspan={cspan} должны быть >= 1"
                )
                rspan = max(1, rspan)
                cspan = max(1, cspan)

            if r_idx + rspan > n_rows:
                errors.append(
                    f"<{section_name}> строка {r_idx}, колонка {c_idx}: "
                    f"rowspan={rspan} выходит за пределы секции (всего строк: {n_rows})"
                )
                rspan = n_rows - r_idx

            for dr in range(rspan):
                for dc in range(cspan):
                    pos = (r_idx + dr, c_idx + dc)
                    if pos in occupied:
                        errors.append(
                            f"<{section_name}> наложение ячеек в координате {pos}"
                        )
                    occupied[pos] = cell["text"]
                    max_col_per_row[r_idx + dr] = max(
                        max_col_per_row[r_idx + dr], c_idx + dc + 1
                    )

            c_idx += cspan

    if len(set(max_col_per_row)) > 1:
        errors.append(
            f"<{section_name}> разная ширина строк после распаковки: {max_col_per_row}"
        )

    width = max(max_col_per_row) if max_col_per_row else 0
    grid: list[list[str]] = []
    for r in range(n_rows):
        row_vals: list[str] = []
        for c in range(width):
            if (r, c) not in occupied:
                errors.append(f"<{section_name}> пустая «дыра» в сетке по координате ({r}, {c})")
                row_vals.append("")
            else:
                row_vals.append(occupied[(r, c)])
        grid.append(row_vals)

    return grid, errors


def _collect_expected_leaf_labels(nodes: list[HeaderNode]) -> list[str]:
    labels: list[str] = []
    for node in nodes:
        if node.is_leaf:
            labels.append(node.label)
        else:
            labels.extend(_collect_expected_leaf_labels(node.children))
    return labels


def validate_hierarchical_table(
    built_table: BuiltHierarchicalTable,
    db_path: str | Path,
) -> HtmlValidationReport:
    """
    Этап 5: детерминированная проверка итоговой HTML-таблицы до передачи судье.
    """
    checks: list[CheckItem] = []

    # --- Проверка 1: синтаксис и минимализм HTML ---
    parser = _StrictTableHTMLParser()
    parser.feed(built_table.html)
    parser.close()
    parser.finalize()

    syntax_ok = len(parser.errors) == 0 and len(parser.thead_rows) > 0 and len(parser.tbody_rows) > 0
    checks.append(
        CheckItem(
            name="html_syntax_and_minimalism",
            passed=syntax_ok,
            message="OK (чистый валидный HTML без лишних тегов и стилей)"
            if syntax_ok
            else f"Найдены ошибки HTML-разметки ({len(parser.errors)})",
            details={
                "errors": parser.errors[:10],
                "thead_tr_count": len(parser.thead_rows),
                "tbody_tr_count": len(parser.tbody_rows),
            },
        )
    )

    # --- Проверка 2: геометрия rowspan/colspan ---
    thead_grid, thead_errors = _unpack_section_grid(parser.thead_rows, "thead")
    tbody_grid, tbody_errors = _unpack_section_grid(parser.tbody_rows, "tbody")
    geom_errors = thead_errors + tbody_errors

    thead_width = len(thead_grid[0]) if thead_grid else 0
    tbody_width = len(tbody_grid[0]) if tbody_grid else 0
    if thead_width != tbody_width:
        geom_errors.append(
            f"Ширина <thead> ({thead_width}) не совпадает с шириной <tbody> ({tbody_width})"
        )

    geom_ok = len(geom_errors) == 0
    checks.append(
        CheckItem(
            name="geometry_rowspan_colspan",
            passed=geom_ok,
            message=f"OK (сетка ровная: thead {len(thead_grid)}x{thead_width}, tbody {len(tbody_grid)}x{tbody_width})"
            if geom_ok
            else f"Нарушена геометрия таблицы ({len(geom_errors)} ошибок)",
            details={"errors": geom_errors[:10]},
        )
    )

    # --- Проверка 3: соответствие шапки дереву заголовков ---
    expected_leaf_labels = _collect_expected_leaf_labels(built_table.plan.top_tree)
    actual_leaf_labels = thead_grid[-1] if thead_grid else []
    header_ok = actual_leaf_labels == expected_leaf_labels
    checks.append(
        CheckItem(
            name="header_tree_alignment",
            passed=header_ok,
            message="OK (заголовки <thead> точно совпадают с листьями дерева HeaderNode)"
            if header_ok
            else "Листья <thead> не совпадают с планом заголовков",
            details={
                "expected_leaves": expected_leaf_labels,
                "actual_leaves": actual_leaf_labels,
            },
        )
    )

    # --- Проверка 4: контроль числа строк после JOIN (отсутствие M:N взрыва) ---
    base_table = built_table.joined_tables[0]
    conn = sqlite3.connect(str(db_path))
    try:
        base_row_count = conn.execute(f'SELECT COUNT(*) FROM "{base_table}";').fetchone()[0]
    finally:
        conn.close()

    join_ok = built_table.total_joined_rows == base_row_count
    checks.append(
        CheckItem(
            name="join_no_row_explosion",
            passed=join_ok,
            message=f"OK (базовая таблица '{base_table}': {base_row_count} строк, после JOIN: {built_table.total_joined_rows})"
            if join_ok
            else f"Раздувание/потеря строк при JOIN: в '{base_table}' было {base_row_count}, после JOIN стало {built_table.total_joined_rows}",
            details={
                "base_table": base_table,
                "base_row_count": base_row_count,
                "total_joined_rows": built_table.total_joined_rows,
            },
        )
    )

    # --- Проверка 5: сохранность данных и отсутствие выдуманных значений ---
    expected_df = built_table.expected_df
    expected_rows = [
        [str(val) for val in row]
        for row in expected_df.itertuples(index=False, name=None)
    ]

    expected_counter = Counter(tuple(r) for r in expected_rows)
    actual_counter = Counter(tuple(r) for r in tbody_grid)

    missing_rows = list((expected_counter - actual_counter).elements())
    hallucinated_rows = list((actual_counter - expected_counter).elements())

    # Поячеечная сверка (проверяет точный порядок и отсутствие сдвига при rowspan)
    cell_mismatches: list[dict[str, Any]] = []
    if len(tbody_grid) == len(expected_rows) and tbody_width == len(expected_df.columns):
        for r in range(len(expected_rows)):
            for c in range(tbody_width):
                if tbody_grid[r][c] != expected_rows[r][c]:
                    cell_mismatches.append(
                        {
                            "row": r,
                            "col": expected_df.columns[c],
                            "expected": expected_rows[r][c],
                            "actual": tbody_grid[r][c],
                        }
                    )

    data_ok = (
        len(missing_rows) == 0
        and len(hallucinated_rows) == 0
        and len(cell_mismatches) == 0
        and len(tbody_grid) == len(expected_rows)
    )
    checks.append(
        CheckItem(
            name="data_preservation_no_hallucinations",
            passed=data_ok,
            message=f"OK (100% совпадение: {len(expected_rows)} строк x {len(expected_df.columns)} столбцов, 0 потерь, 0 выдуманных значений)"
            if data_ok
            else (
                f"Расхождение данных: потеряно строк={len(missing_rows)}, "
                f"лишних/выдуманных={len(hallucinated_rows)}, "
                f"несовпадений ячеек={len(cell_mismatches)}"
            ),
            details={
                "expected_shape": [len(expected_rows), len(expected_df.columns)],
                "actual_shape": [len(tbody_grid), tbody_width],
                "missing_sample": missing_rows[:3],
                "hallucinated_sample": hallucinated_rows[:3],
                "cell_mismatches_sample": cell_mismatches[:5],
            },
        )
    )

    all_passed = all(c.passed for c in checks)
    return HtmlValidationReport(
        passed=all_passed,
        checks=checks,
        unpacked_thead=thead_grid,
        unpacked_tbody=tbody_grid,
    )


def print_html_validation_report(report: HtmlValidationReport) -> None:
    """Красиво печатает отчёт Этапа 5 для ноутбука."""
    verdict = "PASS ✅" if report.passed else "FAIL ❌"
    print(f"=== ИТОГИ ДЕТЕРМИНИРОВАННОЙ ПРОВЕРКИ HTML: {verdict} ===\n")
    for ch in report.checks:
        icon = "✅" if ch.passed else "❌"
        print(f"  {icon} [{ch.name}] {ch.message}")
        if not ch.passed and ch.details:
            print(f"       Детали: {ch.details}")