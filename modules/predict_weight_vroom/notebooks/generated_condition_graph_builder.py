from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import networkx as nx
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class GeneratedBenchmarkPaths:
    instance_txt: Path                 # step3/.../instance.txt
    node_table_csv: Path               # step3/.../node_table.csv
    distances_m_npy: Path              # step2b_fixed/distances_m_fixed.npy
    durations_s_npy: Path              # step3/.../durations_s.npy


class PrecomputedMatrixDistanceMatrix:
    """
    Универсальный адаптер матрицы под интерфейс distance_matrix,
    который ожидает PDPLiLimRoutingManagerBuilder / RoutingManager.
    """
    def __init__(self, matrix: np.ndarray):
        self._matrix = matrix

    def get_distance(self, from_id: int, to_id: int) -> float:
        return float(self._matrix[int(from_id), int(to_id)])


def _graph_to_real_node_ids(graph: nx.DiGraph, routing_manager) -> nx.DiGraph:
    """
    Полный аналог graph_to_real_node из ноутбука.
    Делаем максимально совместимо: если rm.get_node существует — используем его,
    иначе предполагаем что node ids уже "реальные".
    """
    if hasattr(routing_manager, "get_node"):
        res = nx.DiGraph()
        for u, v, d in graph.edges(data=True):
            a = routing_manager.get_node(u).routing_node.id
            b = routing_manager.get_node(v).routing_node.id
            res.add_edge(a, b, **d)
        return res

    # fallback: считаем, что u,v уже реальные
    return graph


def _ensure_parent_dir(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def build_condition_graph_for_generated_benchmark(
    *,
    benchmark_paths: GeneratedBenchmarkPaths,
    out_graph_pkl: Path,
    parse_data_fn,
    pdp_routing_manager_builder_cls,
    pdptw_solution_builder_cls,
) -> Path:
    """
    Делает то же, что в ноутбуке:
      cg = PDPTWSolutionBuilder.generate_full_graph(routing_manager)
      save pickle(graph_to_real_node(cg, routing_manager))

    ВАЖНО:
    - routing_manager строим на durations_s (в секундах), чтобы корректно
      обрабатывались time windows.
    - это condition graph (без weight/p_hat/w_pos_hat).
    """

    if out_graph_pkl.exists():
        return out_graph_pkl

    # 1) parse instance.txt (тот же формат Li&Lim-like)
    depo, cargos, tariff = parse_data_fn(str(benchmark_paths.instance_txt))

    # 2) load duration matrix (для TW)
    durations_s = np.load(benchmark_paths.durations_s_npy)
    duration_matrix = PrecomputedMatrixDistanceMatrix(durations_s)

    # 3) build routing manager (аналогично твоему коду, только distance_matrix = durations)
    routing_manager = (
        pdp_routing_manager_builder_cls(distance_matrix=duration_matrix)
        .with_tariffs(tariff)
        .with_cargos(cargos)
        .with_depo(depo)
        .build()
    )

    # 4) generate full condition graph
    cg_internal = pdptw_solution_builder_cls.generate_full_graph(routing_manager)

    # 5) convert internal -> real node ids (как в ноутбуке)
    cg_real = _graph_to_real_node_ids(cg_internal, routing_manager)

    # 6) save
    _ensure_parent_dir(out_graph_pkl)
    with open(out_graph_pkl, "wb") as f:
        pickle.dump(cg_real, f)

    return out_graph_pkl