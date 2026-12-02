from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Literal

import networkx as nx
import pandas as pd
from pydantic import BaseModel, Field

from src.graph_builder import RelationEdge, RelationGraph


class EdgeCheckResult(BaseModel):
    edge: RelationEdge
    status: Literal["valid", "rejected", "transitive_removed"]
    reason: str
    metrics: dict[str, Any] = Field(default_factory=dict)


class ValidationReport(BaseModel):
    valid_graph: RelationGraph
    valid_edges: list[EdgeCheckResult] = Field(default_factory=list)
    rejected_edges: list[EdgeCheckResult] = Field(default_factory=list)
    is_dag: bool = True


def _get_db_schema(conn: sqlite3.Connection) -> dict[str, set[str]]:
    """Возвращает словарь {имя_таблицы: {множество_столбцов}} для проверки существования."""
    cur = conn.cursor()
    cur.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';"
    )
    tables = [row[0] for row in cur.fetchall()]
    schema: dict[str, set[str]] = {}
    for tbl in tables:
        cur.execute(f'PRAGMA table_info("{tbl}");')
        schema[tbl] = {row[1] for row in cur.fetchall()}
    return schema


def _fetch_non_null_values(
    conn: sqlite3.Connection, table: str, col: str
) -> list[Any]:
    cur = conn.cursor()
    cur.execute(f'SELECT "{col}" FROM "{table}" WHERE "{col}" IS NOT NULL;')
    return [row[0] for row in cur.fetchall()]


def _norm_key(val: Any) -> str:
    """Приводит ключ к единой строке, чтобы 1, 1.0 и '1' считались равными."""
    if isinstance(val, float) and val.is_integer():
        return str(int(val))
    return str(val).strip()


def _validate_join_key(
    conn: sqlite3.Connection,
    edge: RelationEdge,
    min_overlap: float,
) -> EdgeCheckResult:
    if edge.source_table == edge.target_table:
        return EdgeCheckResult(
            edge=edge,
            status="rejected",
            reason="join_key должен соединять две разные таблицы",
        )

    src_vals = _fetch_non_null_values(conn, edge.source_table, edge.source_col)
    tgt_vals = _fetch_non_null_values(conn, edge.target_table, edge.target_col)

    if not src_vals or not tgt_vals:
        return EdgeCheckResult(
            edge=edge,
            status="rejected",
            reason="Один из столбцов пуст (нет непустых значений)",
            metrics={"src_rows": len(src_vals), "tgt_rows": len(tgt_vals)},
        )

    src_set = {_norm_key(v) for v in src_vals}
    tgt_set = {_norm_key(v) for v in tgt_vals}
    min_unique = min(len(src_set), len(tgt_set))
    overlap = len(src_set & tgt_set) / min_unique if min_unique > 0 else 0.0

    src_unique_ratio = len(src_set) / len(src_vals)
    tgt_unique_ratio = len(tgt_set) / len(tgt_vals)
    src_is_unique = src_unique_ratio >= 0.999
    tgt_is_unique = tgt_unique_ratio >= 0.999

    if src_is_unique and tgt_is_unique:
        cardinality = "1:1"
    elif src_is_unique and not tgt_is_unique:
        cardinality = "1:N"
    elif not src_is_unique and tgt_is_unique:
        cardinality = "N:1"
    else:
        cardinality = "M:N"

    tgt_coverage = len(src_set & tgt_set) / len(tgt_set) if tgt_set else 0.0

    metrics = {
        "overlap": round(overlap, 4),
        "tgt_coverage": round(tgt_coverage, 4),
        "cardinality": cardinality,
        "src_unique": len(src_set),
        "tgt_unique": len(tgt_set),
    }

    if overlap < min_overlap:
        return EdgeCheckResult(
            edge=edge,
            status="rejected",
            reason=f"Слишком малое пересечение значений ({overlap:.2%} < {min_overlap:.0%})",
            metrics=metrics,
        )

    if cardinality == "1:1" and tgt_coverage < 0.25:
        return EdgeCheckResult(
            edge=edge,
            status="rejected",
            reason=f"Ложный 1:1 join: покрыто только {tgt_coverage:.1%} ключей целевой таблицы",
            metrics=metrics,
        )
        return EdgeCheckResult(
            edge=edge,
            status="rejected",
            reason=f"Слишком малое пересечение значений ({overlap:.2%} < {min_overlap:.0%})",
            metrics=metrics,
        )

    if cardinality == "M:N":
        return EdgeCheckResult(
            edge=edge,
            status="rejected",
            reason="Отношение M:N (ни один ключ не уникален) — риск взрыва строк при JOIN",
            metrics=metrics,
        )

    return EdgeCheckResult(
        edge=edge,
        status="valid",
        reason=f"OK (пересечение {overlap:.1%}, тип {cardinality})",
        metrics=metrics,
    )


def _fetch_parent_child_df(
    conn: sqlite3.Connection,
    edge: RelationEdge,
    table_join_graph: nx.Graph,
) -> tuple[pd.DataFrame | None, str | None]:
    """
    Достаёт пары (parent_val, child_val) из одной таблицы или через цепочку проверенных JOIN.
    Возвращает (DataFrame, error_message).
    """
    if edge.source_table == edge.target_table:
        query = (
            f'SELECT "{edge.source_col}" AS parent_val, "{edge.target_col}" AS child_val '
            f'FROM "{edge.source_table}" '
            f'WHERE "{edge.source_col}" IS NOT NULL AND "{edge.target_col}" IS NOT NULL;'
        )
        return pd.read_sql_query(query, conn), None

    if (
        edge.source_table not in table_join_graph
        or edge.target_table not in table_join_graph
        or not nx.has_path(table_join_graph, edge.source_table, edge.target_table)
    ):
        return None, "Нет проверенного пути JOIN между таблицами"

    path = nx.shortest_path(table_join_graph, edge.source_table, edge.target_table)

    # Собираем SQL JOIN по кратчайшему пути между таблицами
    from_clause = f'"{path[0]}" AS t0'
    join_clauses = []
    for i in range(len(path) - 1):
        u, v = path[i], path[i + 1]
        edge_data = table_join_graph.get_edge_data(u, v)
        # Определяем, какой столбец относится к u, а какой к v
        if edge_data["t1"] == u:
            u_col, v_col = edge_data["c1"], edge_data["c2"]
        else:
            u_col, v_col = edge_data["c2"], edge_data["c1"]
        join_clauses.append(
            f'JOIN "{v}" AS t{i + 1} ON CAST(t{i}."{u_col}" AS TEXT) = CAST(t{i + 1}."{v_col}" AS TEXT)'
        )

    last_idx = len(path) - 1
    query = (
        f'SELECT t0."{edge.source_col}" AS parent_val, '
        f't{last_idx}."{edge.target_col}" AS child_val '
        f"FROM {from_clause} "
        + " ".join(join_clauses)
        + f' WHERE t0."{edge.source_col}" IS NOT NULL '
        f'AND t{last_idx}."{edge.target_col}" IS NOT NULL;'
    )
    return pd.read_sql_query(query, conn), None


def _validate_parent_of(
    conn: sqlite3.Connection,
    edge: RelationEdge,
    table_join_graph: nx.Graph,
    min_fd_ratio: float,
) -> EdgeCheckResult:
    df, err = _fetch_parent_child_df(conn, edge, table_join_graph)
    if err is not None or df is None:
        return EdgeCheckResult(edge=edge, status="rejected", reason=err or "Ошибка JOIN")

    if df.empty:
        return EdgeCheckResult(
            edge=edge,
            status="rejected",
            reason="После соединения нет непустых пар значений",
        )

    # Функциональная зависимость child -> parent:
    # для каждого уникального значения child считаем число разных значений parent
    parents_per_child = df.groupby("child_val")["parent_val"].nunique()
    total_unique_children = len(parents_per_child)
    strict_children = int((parents_per_child == 1).sum())
    fd_ratio = strict_children / total_unique_children if total_unique_children > 0 else 0.0

    parent_unique = int(df["parent_val"].nunique())
    metrics = {
        "fd_ratio": round(fd_ratio, 4),
        "unique_parents": parent_unique,
        "unique_children": total_unique_children,
        "violations": total_unique_children - strict_children,
    }

    # Настоящая иерархия 1:N обязана сужать множество значений (родителей меньше, чем потомков).
    # Если их поровну (например, 53 -> 53 как City -> BillingCity), это 1:1 эквивалентность, а не parent_of.
    if parent_unique >= total_unique_children:
        return EdgeCheckResult(
            edge=edge,
            status="rejected",
            reason=(
                f"Нет иерархического сужения 1:N: уникальных родителей ({parent_unique}) "
                f">= уникальных потомков ({total_unique_children}) — похоже на 1:1 / equivalent"
            ),
            metrics=metrics,
        )

    if fd_ratio < min_fd_ratio:
        return EdgeCheckResult(
            edge=edge,
            status="rejected",
            reason=(
                f"Нарушена функциональная зависимость: только {fd_ratio:.1%} дочерних значений "
                f"имеют ровно 1 родителя (порог {min_fd_ratio:.0%})"
            ),
            metrics=metrics,
        )

    return EdgeCheckResult(
        edge=edge,
        status="valid",
        reason=f"OK (ФЗ выполняется на {fd_ratio:.1%})",
        metrics=metrics,
    )


def _validate_equivalent(
    conn: sqlite3.Connection,
    edge: RelationEdge,
    min_overlap: float,
) -> EdgeCheckResult:
    src_vals = _fetch_non_null_values(conn, edge.source_table, edge.source_col)
    tgt_vals = _fetch_non_null_values(conn, edge.target_table, edge.target_col)

    if not src_vals or not tgt_vals:
        return EdgeCheckResult(
            edge=edge,
            status="rejected",
            reason="Один из столбцов пуст",
        )

    src_set, tgt_set = set(src_vals), set(tgt_vals)
    min_unique = min(len(src_set), len(tgt_set))
    overlap = len(src_set & tgt_set) / min_unique if min_unique > 0 else 0.0
    metrics = {"overlap": round(overlap, 4)}

    if overlap < min_overlap:
        return EdgeCheckResult(
            edge=edge,
            status="rejected",
            reason=f"Малое пересечение для equivalent ({overlap:.1%} < {min_overlap:.0%})",
            metrics=metrics,
        )

    return EdgeCheckResult(
        edge=edge,
        status="valid",
        reason=f"OK (пересечение {overlap:.1%})",
        metrics=metrics,
    )


def validate_relation_graph(
    graph: RelationGraph,
    db_path: str | Path,
    min_join_overlap: float = 0.5,
    min_fd_ratio: float = 0.90,
    min_equiv_overlap: float = 0.5,
    remove_transitive: bool = True,
) -> ValidationReport:
    """
    Этап 3: проверяет граф связей из Этапа 2 по реальным данным SQLite.
    1) Проверяет существование таблиц/столбцов и убирает дубли/самоциклы.
    2) Валидирует join_key (пересечение + отсутствие M:N взрыва).
    3) Валидирует parent_of по функциональной зависимости (через проверенные JOIN).
    4) Проверяет граф parent_of на отсутствие циклов (DAG) и убирает транзитивные рёбра.
    """
    conn = sqlite3.connect(str(db_path))
    try:
        schema = _get_db_schema(conn)

        valid_results: list[EdgeCheckResult] = []
        rejected_results: list[EdgeCheckResult] = []

        # 0. Убираем дубликаты рёбер (оставляем с максимальным confidence)
        deduped: dict[tuple[str, str, str, str, str], RelationEdge] = {}
        for e in graph.edges:
            key = (e.source_table, e.source_col, e.target_table, e.target_col, e.relation)
            if key not in deduped or e.confidence > deduped[key].confidence:
                deduped[key] = e

        # Базовая фильтрация (схема + самоциклы)
        join_candidates: list[RelationEdge] = []
        parent_candidates: list[RelationEdge] = []
        equiv_candidates: list[RelationEdge] = []

        for e in deduped.values():
            if e.source_table not in schema or e.source_col not in schema[e.source_table]:
                rejected_results.append(
                    EdgeCheckResult(
                        edge=e,
                        status="rejected",
                        reason=f"Столбец {e.source_table}.{e.source_col} не найден в БД",
                    )
                )
                continue
            if e.target_table not in schema or e.target_col not in schema[e.target_table]:
                rejected_results.append(
                    EdgeCheckResult(
                        edge=e,
                        status="rejected",
                        reason=f"Столбец {e.target_table}.{e.target_col} не найден в БД",
                    )
                )
                continue
            if (e.source_table, e.source_col) == (e.target_table, e.target_col):
                rejected_results.append(
                    EdgeCheckResult(
                        edge=e,
                        status="rejected",
                        reason="Самоцикл (столбец ссылается сам на себя)",
                    )
                )
                continue

            if e.relation == "join_key":
                join_candidates.append(e)
            elif e.relation == "parent_of":
                parent_candidates.append(e)
            elif e.relation == "equivalent":
                equiv_candidates.append(e)

        # 1. Сначала валидируем join_key и строим граф соединений между таблицами
        table_join_graph = nx.Graph()
        for e in join_candidates:
            res = _validate_join_key(conn, e, min_overlap=min_join_overlap)
            if res.status == "valid":
                valid_results.append(res)
                table_join_graph.add_edge(
                    e.source_table,
                    e.target_table,
                    t1=e.source_table,
                    c1=e.source_col,
                    t2=e.target_table,
                    c2=e.target_col,
                )
            else:
                rejected_results.append(res)

        # 2. Валидируем parent_of по данным (ФЗ)
        valid_parent_results: dict[tuple[str, str], EdgeCheckResult] = {}
        dag = nx.DiGraph()

        for e in parent_candidates:
            res = _validate_parent_of(conn, e, table_join_graph, min_fd_ratio=min_fd_ratio)
            if res.status == "valid":
                u = f"{e.source_table}.{e.source_col}"
                v = f"{e.target_table}.{e.target_col}"
                valid_parent_results[(u, v)] = res
                dag.add_edge(
                    u,
                    v,
                    fd_ratio=res.metrics.get("fd_ratio", 0.0),
                    confidence=e.confidence,
                )
            else:
                rejected_results.append(res)

        # 3. Убираем циклы в графе parent_of (если есть) — удаляем ребро с мин. (fd_ratio, confidence)
        while not nx.is_directed_acyclic_graph(dag):
            cycle = nx.find_cycle(dag)
            weakest = min(
                cycle,
                key=lambda uv: (
                    dag.edges[uv]["fd_ratio"],
                    dag.edges[uv]["confidence"],
                ),
            )
            dag.remove_edge(*weakest)
            dropped = valid_parent_results.pop(weakest)
            rejected_results.append(
                EdgeCheckResult(
                    edge=dropped.edge,
                    status="rejected",
                    reason="Удалено для разрыва цикла в графе иерархии",
                    metrics=dropped.metrics,
                )
            )

        # 4. Транзитивная редукция (убираем A -> C, если уже есть A -> B -> C)
        if remove_transitive and dag.number_of_edges() > 0:
            reduced_dag = nx.transitive_reduction(dag)
            for uv in list(dag.edges()):
                if not reduced_dag.has_edge(*uv):
                    dropped = valid_parent_results.pop(uv)
                    rejected_results.append(
                        EdgeCheckResult(
                            edge=dropped.edge,
                            status="transitive_removed",
                            reason="Избыточное транзитивное ребро (покрывается более длинной цепочкой)",
                            metrics=dropped.metrics,
                        )
                    )
            dag = reduced_dag

        valid_results.extend(valid_parent_results.values())

        # 5. Валидируем equivalent
        for e in equiv_candidates:
            res = _validate_equivalent(conn, e, min_overlap=min_equiv_overlap)
            if res.status == "valid":
                valid_results.append(res)
            else:
                rejected_results.append(res)

        valid_graph = RelationGraph(edges=[r.edge for r in valid_results])
        return ValidationReport(
            valid_graph=valid_graph,
            valid_edges=valid_results,
            rejected_edges=rejected_results,
            is_dag=nx.is_directed_acyclic_graph(dag),
        )
    finally:
        conn.close()


def print_validation_report(report: ValidationReport) -> None:
    """Красиво печатает итоги проверки графа для ноутбука."""
    print(f"=== ИТОГИ ВАЛИДАЦИИ ГРАФА (DAG: {report.is_dag}) ===")
    print(f"Принято связей: {len(report.valid_edges)} | Отклонено/убрано: {len(report.rejected_edges)}\n")

    print("✅ ПРИНЯТЫЕ СВЯЗИ:")
    for r in report.valid_edges:
        e = r.edge
        print(
            f"  [{e.relation:10}] {e.source_table}.{e.source_col} -> {e.target_table}.{e.target_col} "
            f"| {r.reason} | {r.metrics}"
        )

    if report.rejected_edges:
        print("\n❌ ОТКЛОНЁННЫЕ / УБРАННЫЕ СВЯЗИ:")
        for r in report.rejected_edges:
            e = r.edge
            tag = "TRANSITIVE" if r.status == "transitive_removed" else "REJECTED  "
            print(
                f"  [{tag}] [{e.relation:10}] {e.source_table}.{e.source_col} -> "
                f"{e.target_table}.{e.target_col} | {r.reason} | {r.metrics}"
            )