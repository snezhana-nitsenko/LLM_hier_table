from __future__ import annotations

import html
import sqlite3
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import networkx as nx
import pandas as pd

from src.graph_builder import RelationGraph


@dataclass
class HeaderNode:
    """Узел промежуточного дерева заголовков (Top Tree)."""

    label: str
    source_col: str | None = None  # Полное имя вида "Table.Col" для листовых узлов
    children: list[HeaderNode] = field(default_factory=list)

    @property
    def is_leaf(self) -> bool:
        return len(self.children) == 0

    def leaf_count(self) -> int:
        if self.is_leaf:
            return 1
        return sum(child.leaf_count() for child in self.children)

    def max_depth(self) -> int:
        if self.is_leaf:
            return 1
        return 1 + max(child.max_depth() for child in self.children)

    def leaf_columns(self) -> list[str]:
        if self.is_leaf:
            return [self.source_col] if self.source_col else []
        cols: list[str] = []
        for child in self.children:
            cols.extend(child.leaf_columns())
        return cols


@dataclass
class TableLayoutPlan:
    """План раскладки иерархической таблицы (промежуточное представление)."""

    variant_name: str
    row_hierarchy: list[str]  # Столбцы слева (группируются через rowspan)
    top_tree: list[HeaderNode]  # Верхнее дерево заголовков (colspan / rowspan в thead)
    value_columns: list[str]  # Остальные столбцы данных в порядке листьев top_tree


@dataclass
class BuiltHierarchicalTable:
    """Итоговый результат Этапа 4, готовый для Этапа 5 (проверка) и Этапа 6 (судья)."""

    plan: TableLayoutPlan
    html: str  # Чистый минималистичный HTML без CSS
    expected_df: pd.DataFrame  # Эталонная плоская таблица ровно тех данных, что в HTML
    joined_tables: list[str]  # Список объединённых таблиц БД
    total_joined_rows: int  # Сколько всего строк было после JOIN (до обрезки max_rows)


def _get_table_columns(conn: sqlite3.Connection, table: str) -> list[str]:
    cur = conn.cursor()
    cur.execute(f'PRAGMA table_info("{table}");')
    return [row[1] for row in cur.fetchall()]


def _pick_base_table(
    component: set[str],
    join_edges: list[Any],
    conn: sqlite3.Connection,
) -> str:
    """
    Выбирает базовую (самую детальную) таблицу для старта LEFT JOIN:
    таблицу с наибольшим числом входящих 1:N связей (N-сторона),
    при равенстве — с наибольшим числом строк.
    """
    in_degree = {tbl: 0 for tbl in component}
    out_degree = {tbl: 0 for tbl in component}
    for e in join_edges:
        if e.source_table in component and e.target_table in component:
            out_degree[e.source_table] += 1
            in_degree[e.target_table] += 1

    def row_count(tbl: str) -> int:
        return conn.execute(f'SELECT COUNT(*) FROM "{tbl}";').fetchone()[0]

    return max(
        component,
        key=lambda tbl: (in_degree[tbl] - out_degree[tbl], in_degree[tbl], row_count(tbl)),
    )


def join_tables_from_graph(
    db_path: str | Path,
    valid_graph: RelationGraph,
) -> tuple[pd.DataFrame, list[str]]:
    """
    Шаг 4.1: объединяет таблицы из SQLite по проверенным join_key.
    Все столбцы именуются как "Table.Column", чтобы исключить коллизии имён.
    """
    join_edges = [e for e in valid_graph.edges if e.relation == "join_key"]
    parent_edges = [e for e in valid_graph.edges if e.relation == "parent_of"]

    conn = sqlite3.connect(str(db_path))
    try:
        # Если нет join_key, берём таблицу из parent_of (случай одной таблицы)
        if not join_edges:
            if not parent_edges:
                raise ValueError("В valid_graph нет ни join_key, ни parent_of связей.")
            base_table = parent_edges[0].source_table
            cols = _get_table_columns(conn, base_table)
            select_parts = [f't0."{c}" AS "{base_table}.{c}"' for c in cols]
            query = f'SELECT {", ".join(select_parts)} FROM "{base_table}" AS t0;'
            return pd.read_sql_query(query, conn), [base_table]

        # Строим неориентированный граф таблиц по join_key
        g = nx.Graph()
        for e in join_edges:
            g.add_edge(
                e.source_table,
                e.target_table,
                t1=e.source_table,
                c1=e.source_col,
                t2=e.target_table,
                c2=e.target_col,
            )

        # Берём самую крупную компоненту связности (с приоритетом по числу parent_of)
        parent_tables = {e.source_table for e in parent_edges} | {
            e.target_table for e in parent_edges
        }
        components = list(nx.connected_components(g))
        best_comp = max(
            components,
            key=lambda comp: (len(comp & parent_tables), len(comp)),
        )

        base_table = _pick_base_table(best_comp, join_edges, conn)

        # Обходим компоненту в ширину (BFS) и собираем LEFT JOIN цепочку
        ordered_tables = [base_table]
        table_alias = {base_table: "t0"}
        join_clauses: list[str] = []
        queue: deque[str] = deque([base_table])

        while queue:
            u = queue.popleft()
            for v in g.neighbors(u):
                if v in table_alias:
                    continue
                alias_v = f"t{len(ordered_tables)}"
                table_alias[v] = alias_v
                ordered_tables.append(v)

                edge_data = g.get_edge_data(u, v)
                if edge_data["t1"] == u:
                    u_col, v_col = edge_data["c1"], edge_data["c2"]
                else:
                    u_col, v_col = edge_data["c2"], edge_data["c1"]

                join_clauses.append(
                    f'LEFT JOIN "{v}" AS {alias_v} '
                    f'ON CAST({table_alias[u]}."{u_col}" AS TEXT) = CAST({alias_v}."{v_col}" AS TEXT)'
                )
                queue.append(v)

        select_parts: list[str] = []
        for tbl in ordered_tables:
            alias = table_alias[tbl]
            for col in _get_table_columns(conn, tbl):
                select_parts.append(f'{alias}."{col}" AS "{tbl}.{col}"')

        query = (
            f'SELECT {", ".join(select_parts)} '
            f'FROM "{base_table}" AS t0 '
            + " ".join(join_clauses)
            + ";"
        )
        df = pd.read_sql_query(query, conn)
        return df, ordered_tables
    finally:
        conn.close()


def _is_technical_id_col(
    full_col: str,
    join_cols: set[str],
    parent_cols: set[str],
) -> bool:
    """Определяет, является ли столбец техническим ID (который лучше скрыть из визуальной таблицы)."""
    if full_col in parent_cols:
        return False
    if full_col in join_cols:
        return True
    _, col_name = full_col.split(".", 1)
    lower = col_name.lower()
    return lower == "id" or lower.endswith("id") or lower.endswith("_id")


def _extract_hierarchy_chains(
    valid_graph: RelationGraph,
    available_cols: set[str],
) -> list[list[str]]:
    """Находит все максимальные цепочки parent_of (от корней к листьям), отсортированные по длине."""
    dag = nx.DiGraph()
    for e in valid_graph.edges:
        if e.relation != "parent_of":
            continue
        u = f"{e.source_table}.{e.source_col}"
        v = f"{e.target_table}.{e.target_col}"
        if u in available_cols and v in available_cols:
            dag.add_edge(u, v)

    if dag.number_of_nodes() == 0:
        return []

    roots = [n for n in dag.nodes() if dag.in_degree(n) == 0]
    leaves = [n for n in dag.nodes() if dag.out_degree(n) == 0]

    chains: list[list[str]] = []
    for r in roots:
        for lf in leaves:
            for path in nx.all_simple_paths(dag, r, lf):
                chains.append(path)

    # Сортируем от самой длинной цепочки к более коротким
    chains.sort(key=lambda p: (-len(p), p))
    return chains


def _standalone_label(full_col: str, all_standalone: list[str]) -> str:
    """Делает читаемый заголовок для одиночного столбца (например, Artist.Name -> Artist)."""
    tbl, col = full_col.split(".", 1)
    same_table_count = sum(1 for c in all_standalone if c.split(".", 1)[0] == tbl)
    generic_names = {"name", "title", "label", "caption"}
    if same_table_count == 1 and col.lower() in generic_names:
        return tbl
    if same_table_count == 1:
        return f"{tbl} ({col})" if col.lower() != tbl.lower() else tbl
    return col


def _build_top_tree(
    row_hierarchy: list[str],
    value_columns: list[str],
) -> list[HeaderNode]:
    """
    Строит верхнее дерево заголовков (Top Tree):
    - столбцы из row_hierarchy идут одиночными заголовками слева;
    - остальные столбцы группируются по имени исходной таблицы (если у таблицы >= 2 столбцов,
      создаётся двухуровневая шапка с colspan).
    """
    top_nodes: list[HeaderNode] = []

    # 1. Заголовки для левых иерархических столбцов
    for col in row_hierarchy:
        label = _standalone_label(col, row_hierarchy)
        top_nodes.append(HeaderNode(label=label, source_col=col))

    # 2. Группируем оставшиеся столбцы по исходной таблице в порядке их появления
    table_groups: dict[str, list[str]] = {}
    for col in value_columns:
        tbl = col.split(".", 1)[0]
        table_groups.setdefault(tbl, []).append(col)

    for tbl, cols in table_groups.items():
        if len(cols) == 1:
            single_col = cols[0]
            label = _standalone_label(single_col, [single_col])
            top_nodes.append(HeaderNode(label=label, source_col=single_col))
        else:
            children = [
                HeaderNode(label=c.split(".", 1)[1], source_col=c)
                for c in cols
            ]
            top_nodes.append(HeaderNode(label=tbl, children=children))

    return top_nodes


def generate_layout_plans(
    df: pd.DataFrame,
    valid_graph: RelationGraph,
    drop_tech_ids: bool = True,
    max_cols: int = 15,
) -> list[TableLayoutPlan]:
    """
    Шаг 4.2: генерирует варианты раскладки иерархической таблицы:
    - скрывает технические ID, не вошедшие в row_hierarchy конкретного варианта;
    - отбрасывает полностью пустые столбцы;
    - ограничивает ширину таблицы до max_cols самых заполненных столбцов.
    """
    available_cols = [c for c in df.columns if not df[c].isna().all()]
    if not available_cols:
        available_cols = list(df.columns)

    join_cols: set[str] = set()
    parent_cols: set[str] = set()
    for e in valid_graph.edges:
        u = f"{e.source_table}.{e.source_col}"
        v = f"{e.target_table}.{e.target_col}"
        if e.relation == "join_key":
            join_cols.update([u, v])
        elif e.relation == "parent_of":
            parent_cols.update([u, v])

    chains = _extract_hierarchy_chains(valid_graph, set(available_cols))

    candidate_hierarchies: list[tuple[str, list[str]]] = []
    seen: set[tuple[str, ...]] = set()

    def _add_candidate(name: str, hier: list[str]) -> None:
        key = tuple(hier)
        if key not in seen:
            seen.add(key)
            candidate_hierarchies.append((name, hier))

    if chains:
        primary = chains[0]
        if len(primary) >= 3:
            _add_candidate(f"compact_left ({' -> '.join(primary[:-1])})", primary[:-1])
            _add_candidate(f"full_left ({' -> '.join(primary)})", primary)
        else:
            _add_candidate(f"primary ({' -> '.join(primary)})", primary)

        for idx, ch in enumerate(chains[1:], start=1):
            _add_candidate(f"alt_branch_{idx} ({' -> '.join(ch)})", ch)
            combined = [ch[0]] + [c for c in primary[:-1] if c != ch[0]]
            if len(combined) >= 2:
                _add_candidate(f"combined_{idx} ({' -> '.join(combined)})", combined)
    else:
        _add_candidate("flat_grouped_header", [])

    plans: list[TableLayoutPlan] = []
    for name, row_hier in candidate_hierarchies:
        # Прячем технические ID, если они НЕ попали в левую иерархию ЭТОГО варианта
        hier_set = set(row_hier)
        val_cols = [
            c
            for c in available_cols
            if c not in hier_set
            and not (drop_tech_ids and _is_technical_id_col(c, join_cols, hier_set))
        ]
        if not val_cols:
            val_cols = [c for c in available_cols if c not in hier_set]

        # Ограничиваем ширину таблицы (приоритет столбцам с минимумом пропусков)
        if max_cols is not None and len(row_hier) + len(val_cols) > max_cols:
            allowed_vals = max(1, max_cols - len(row_hier))
            ranked = sorted(
                enumerate(val_cols),
                key=lambda item: (-float(df[item[1]].notna().mean()), item[0]),
            )
            keep_indices = sorted(idx for idx, _ in ranked[:allowed_vals])
            val_cols = [val_cols[i] for i in keep_indices]

        top_tree = _build_top_tree(row_hier, val_cols)
        ordered_val_cols = [
            c for c in sum((n.leaf_columns() for n in top_tree), []) if c not in hier_set
        ]
        plans.append(
            TableLayoutPlan(
                variant_name=name,
                row_hierarchy=row_hier,
                top_tree=top_tree,
                value_columns=ordered_val_cols,
            )
        )

    return plans


def _format_cell_value(val: Any) -> str:
    if pd.isna(val):
        return ""
    if isinstance(val, float) and val.is_integer():
        return str(int(val))
    return str(val)


def render_hierarchical_html(
    df: pd.DataFrame,
    plan: TableLayoutPlan,
    merge_value_runs: bool = True,
) -> str:
    """
    Шаг 4.3: детерминированный рендеринг промежуточного дерева в минималистичный HTML.
    Только чистые теги table, thead, tbody, tr, th, td, rowspan, colspan (без CSS/style).
    """
    # --- 1. Рендеринг <thead> по верхнему дереву ---
    max_depth = max((node.max_depth() for node in plan.top_tree), default=1)
    header_rows: list[list[str]] = [[] for _ in range(max_depth)]

    def _visit(node: HeaderNode, depth: int) -> None:
        text = html.escape(node.label)
        if node.is_leaf:
            rspan = max_depth - depth
            attrs = f' rowspan="{rspan}"' if rspan > 1 else ""
            header_rows[depth].append(f"<th{attrs}>{text}</th>")
        else:
            cspan = node.leaf_count()
            attrs = f' colspan="{cspan}"' if cspan > 1 else ""
            header_rows[depth].append(f"<th{attrs}>{text}</th>")
            for child in node.children:
                _visit(child, depth + 1)

    for root_node in plan.top_tree:
        _visit(root_node, 0)

    thead_lines = ["  <thead>"]
    for row_cells in header_rows:
        thead_lines.append("    <tr>" + "".join(row_cells) + "</tr>")
    thead_lines.append("  </thead>")

    # --- 2. Рендеринг <tbody> с вычислением rowspan для row_hierarchy ---
    all_leaf_cols = plan.row_hierarchy + plan.value_columns
    n_rows = len(df)
    n_hier = len(plan.row_hierarchy)

    # Матрица значений в строковом представлении
    str_matrix: list[list[str]] = [
        [_format_cell_value(df.iloc[r][col]) for col in all_leaf_cols]
        for r in range(n_rows)
    ]

    # Предвычисляем rowspan:
    # rowspan_map[(r, c)] = k (>0 — рендерить ячейку с rowspan=k; 0 — ячейка поглощена сверху)
    rowspan_map: dict[tuple[int, int], int] = {}

    # 1. Левая иерархия (row_hierarchy): склеиваем по совпадающему префиксу [: c + 1]
    for c in range(n_hier):
        r = 0
        while r < n_rows:
            prefix = tuple(str_matrix[r][: c + 1])
            span = 1
            while r + span < n_rows and tuple(str_matrix[r + span][: c + 1]) == prefix:
                span += 1
            rowspan_map[(r, c)] = span
            for k in range(1, span):
                rowspan_map[(r + k, c)] = 0
            r += span

    # 2. Остальные столбцы (Composer, UnitPrice, Genre и т.д.):
    #    склеиваем подряд идущие повторы СТРОГО внутри одной родительской группы (row_hierarchy)
    for c in range(n_hier, len(all_leaf_cols)):
        if not merge_value_runs:
            for r in range(n_rows):
                rowspan_map[(r, c)] = 1
            continue

        r = 0
        while r < n_rows:
            val = str_matrix[r][c]
            parent_group = tuple(str_matrix[r][:n_hier]) if n_hier > 0 else ()
            span = 1
            while (
                    r + span < n_rows
                    and str_matrix[r + span][c] == val
                    and (tuple(str_matrix[r + span][:n_hier]) if n_hier > 0 else ()) == parent_group
            ):
                span += 1
            rowspan_map[(r, c)] = span
            for k in range(1, span):
                rowspan_map[(r + k, c)] = 0
            r += span

    tbody_lines = ["  <tbody>"]
    for r in range(n_rows):
        cells: list[str] = []
        for c in range(len(all_leaf_cols)):
            span = rowspan_map[(r, c)]
            if span == 0:
                continue
            val_escaped = html.escape(str_matrix[r][c])
            attrs = f' rowspan="{span}"' if span > 1 else ""
            cells.append(f"<td{attrs}>{val_escaped}</td>")
        tbody_lines.append("    <tr>" + "".join(cells) + "</tr>")
    tbody_lines.append("  </tbody>")

    return "<table>\n" + "\n".join(thead_lines) + "\n" + "\n".join(tbody_lines) + "\n</table>"


def build_hierarchical_table(
    db_path: str | Path,
    valid_graph: RelationGraph,
    variant_index: int = 0,
    max_rows: int | None = 25,
    max_cols: int = 15,
    drop_tech_ids: bool = True,
    merge_value_runs: bool = True,
) -> tuple[BuiltHierarchicalTable, list[TableLayoutPlan]]:
    """
    Главная точка входа Этапа 4:
    1) Объединяет таблицы по валидированным join_key.
    2) Генерирует варианты дерева заголовков и выбирает variant_index.
    3) Сортирует данные по левой иерархии (чтобы группы шли подряд) и берёт срез max_rows.
    4) Рендерит чистый минималистичный HTML.

    Возвращает (BuiltHierarchicalTable, все_доступные_планы).
    """
    joined_df, joined_tables = join_tables_from_graph(db_path, valid_graph)
    total_joined_rows = len(joined_df)

    plans = generate_layout_plans(
        joined_df, valid_graph, drop_tech_ids=drop_tech_ids, max_cols=max_cols
    )
    if not plans:
        raise ValueError("Не удалось построить ни одного плана иерархической таблицы.")

    selected_plan = plans[variant_index % len(plans)]
    ordered_cols = selected_plan.row_hierarchy + selected_plan.value_columns

    # Нормализуем значения и сортируем по уровням иерархии, чтобы rowspan склеивал группы
    work_df = joined_df[ordered_cols].copy()
    for col in ordered_cols:
        work_df[col] = work_df[col].map(_format_cell_value)

    if selected_plan.row_hierarchy:
        work_df = work_df.sort_values(
            by=selected_plan.row_hierarchy,
            kind="mergesort",
            key=lambda s: s.map(lambda x: "\uffff" if x == "" else "0" + x),
        )

    if max_rows is not None and len(work_df) > max_rows:
        work_df = work_df.iloc[:max_rows]

    work_df = work_df.reset_index(drop=True)

    # Убираем столбцы, которые оказались на 100% пустыми в итоговом срезе, и синхронизируем дерево
    clean_hier = [c for c in selected_plan.row_hierarchy if not (work_df[c] == "").all()]
    clean_vals = [c for c in selected_plan.value_columns if not (work_df[c] == "").all()]
    if not clean_vals and selected_plan.value_columns:
        clean_vals = selected_plan.value_columns[:1]
    if clean_hier != selected_plan.row_hierarchy or clean_vals != selected_plan.value_columns:
        clean_tree = _build_top_tree(clean_hier, clean_vals)
        ordered_clean_vals = [
            c for c in sum((n.leaf_columns() for n in clean_tree), []) if c not in set(clean_hier)
        ]
        selected_plan = TableLayoutPlan(
            variant_name=selected_plan.variant_name,
            row_hierarchy=clean_hier,
            top_tree=clean_tree,
            value_columns=ordered_clean_vals,
        )
        work_df = work_df[clean_hier + ordered_clean_vals].copy()

    raw_html = render_hierarchical_html(
        work_df,
        selected_plan,
        merge_value_runs=merge_value_runs,
    )

    result = BuiltHierarchicalTable(
        plan=selected_plan,
        html=raw_html,
        expected_df=work_df,
        joined_tables=joined_tables,
        total_joined_rows=total_joined_rows,
    )
    return result, plans


def wrap_html_for_display(raw_html: str) -> str:
    """
    Добавляет минимальные рамки ТОЛЬКО для визуального просмотра в Jupyter/Kaggle.
    Сам result.html остаётся чистым минималистичным HTML.
    """
    style = (
        "<style>"
        ".hier-preview table { border-collapse: collapse; font-family: sans-serif; font-size: 13px; }"
        ".hier-preview th, .hier-preview td { border: 1px solid #999; padding: 5px 8px; text-align: left; vertical-align: top; }"
        ".hier-preview thead th { background-color: #f0f2f5; text-align: center; font-weight: 600; }"
        "</style>"
    )
    return f'{style}<div class="hier-preview">{raw_html}</div>'