import dataclasses
import logging
import math
from typing import List, Generic, TypeVar

import igraph as ig
import leidenalg as la
import networkx as nx
import numpy as np
from tqdm import tqdm  # прогресс-бар
from ride_vrp.common_model import SolverFactory, Solver, ModelFactory
from ride_vrp.initial_solution_builder import InitialSolutionBuilder
from ride_vrp.routing_manager import RoutingManager, InnerNode
import numpy as np

from ride_vrp.or_tools.configs import ModelConfig
from ride_vrp.data_model import *
#from ride_vrp.initial_solution.pdptw_solution_builder import PDPTWSolutionBuilder
from ride_vrp.managers.pdptw_routing_manager_builder import PDPLiLimRoutingManagerBuilder
from ride_vrp.or_tools.callback import LoggingCallback
from ride_vrp.or_tools.model import VRPModelFactory
from ride_vrp.or_tools.model import VRPSolver
from ride_vrp.distances.distances import CoordinateDistanceMatrix

M = TypeVar('M')

log = logging.getLogger(__name__)

import json
import subprocess
import uuid
from pathlib import Path
from typing import Dict, Tuple, List

@dataclasses.dataclass
class VroomDockerSolver:
    project_root: Path                 # путь, который монтируется в docker как /work
    docker_image: str                  # например "ghcr.io/vroom-project/vroom-docker:v1.15.0-rc.1"
    tmp_dir: Path                      # куда писать временные json (должно быть внутри project_root)

    threads: int = 4
    exploration: int = 5
    profile: str = "car"
    scale: int = 1
    def solve_routing_manager(self, routing_manager: "RoutingManager") -> List[List["InnerNode"]]:
        self.tmp_dir.mkdir(parents=True, exist_ok=True)

        # --- 1) shipment_id -> (pickup_inner, delivery_inner)
        ship2pd: Dict[int, Tuple["InnerNode", "InnerNode"]] = {}
        for p_idx, d_idx in routing_manager.get_pick_up_and_delivery_nodes():
            p = routing_manager.nodes()[p_idx]
            d = routing_manager.nodes()[d_idx]
            sid = int(getattr(p, "cargo_id", p.id))
            ship2pd[sid] = (p, d)

        # --- 2) depot (в Li&Lim обычно id=0)
        depot = None
        for n in routing_manager.nodes():
            if int(getattr(n, "id", -1)) == 0:
                depot = n
                break
        if depot is None:
            depot = routing_manager.nodes()[-1]  # fallback

        # --- 3) список локаций для матрицы
        loc_nodes: List["InnerNode"] = [depot]
        seen = {int(depot.id)}
        for sid, (p, d) in ship2pd.items():
            if int(p.id) not in seen:
                loc_nodes.append(p); seen.add(int(p.id))
            if int(d.id) not in seen:
                loc_nodes.append(d); seen.add(int(d.id))

        id2idx = {int(n.id): i for i, n in enumerate(loc_nodes)}
        nloc = len(loc_nodes)

        # --- 4) матрицы distances/durations (VROOM ждёт int)
        durations = [[0] * nloc for _ in range(nloc)]
        distances = [[0] * nloc for _ in range(nloc)]
        for i, a in enumerate(loc_nodes):
            for j, b in enumerate(loc_nodes):
                if i == j:
                    continue
                # ВАЖНО: для консистентности с li_lim_to_vroom_standalone, durations = distances
                dist_val = int(round(routing_manager.get_distance(a, b) * self.scale))
                distances[i][j] = dist_val
                durations[i][j] = dist_val

        # --- 5) vehicles
        vehicles = []
        depot_tw = [int(getattr(depot, "start_time", 0)), int(getattr(depot, "end_time", 10**9))]
        depot_idx = id2idx[int(depot.id)]

        cars = list(routing_manager.cars())
        for car in cars:
            # достаём capacity максимально “безопасно”
            cap = None
            if hasattr(car, "capacity"):
                cap = int(car.capacity[0]) if hasattr(car.capacity, "__len__") else int(car.capacity)
            elif hasattr(car, "tariff") and hasattr(car.tariff, "capacity"):
                cap = int(car.tariff.capacity[0])
            else:
                cap = 10**9

            vehicles.append({
                "id": int(car.id),
                "profile": self.profile,
                "start_index": depot_idx,
                "end_index": depot_idx,
                "capacity": [cap],
                "time_window": depot_tw,
            })

        # --- 6) shipments
        shipments = []
        for sid, (p, d) in ship2pd.items():
            amount = int(p.demand[0]) if hasattr(p, "demand") else 1
            shipments.append({
                "id": int(sid),
                "amount": [amount],
                "pickup": {
                    "id": int(sid),
                    "location_index": id2idx[int(p.id)],
                    "service": int(getattr(p, "service_time", 0)),
                    "time_windows": [[int(getattr(p, "start_time", 0)), int(getattr(p, "end_time", 10**9))]],
                },
                "delivery": {
                    "id": int(sid),
                    "location_index": id2idx[int(d.id)],
                    "service": int(getattr(d, "service_time", 0)),
                    "time_windows": [[int(getattr(d, "start_time", 0)), int(getattr(d, "end_time", 10**9))]],
                },
            })

        payload = {
            "vehicles": vehicles,
            "shipments": shipments,
            "matrices": {
                self.profile: {
                    "durations": durations,
                    "distances": distances,
                }
            }
        }

        tag = uuid.uuid4().hex[:10]
        in_path = self.tmp_dir / f"vroom_part_{tag}.in.json"
        out_path = self.tmp_dir / f"vroom_part_{tag}.out.json"
        in_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        
        # --- 7) docker run
        pr = self.project_root.resolve()
        ip = in_path.resolve()
        op = out_path.resolve()
        if pr not in ip.parents or pr not in op.parents:
            raise RuntimeError(f"tmp_dir должен быть внутри project_root. project_root={pr}, tmp_dir={self.tmp_dir.resolve()}")

        in_docker = Path("\\work") / ip.relative_to(pr)
        out_docker = Path("\\work") / op.relative_to(pr)

        mount = f"{self.project_root.as_posix()}:/work"  # ВАЖНО: /work

        in_container  = "/work/" + in_path.resolve().relative_to(self.project_root).as_posix()
        out_container = "/work/" + out_path.resolve().relative_to(self.project_root).as_posix()

        cmd = [
            "docker", "run", "--rm",
            "-v", mount,
            "--entrypoint", "vroom",
            self.docker_image,
            "-i", in_container,
            "-o", out_container,
            "-t", str(self.threads),
            "-x", str(self.exploration),
        ]
        # cmd = [
        #     "docker", "run", "--rm",
        #     "-v", f"{str(pr)}:/work",
        #     "--entrypoint", "vroom",
        #     self.docker_image,
        #     "-i", str(in_docker),
        #     "-o", str(out_docker),
        #     "-t", str(self.threads),
        #     "-x", str(self.exploration),
        # ]
        subprocess.run(cmd, check=True)

        # --- 8) parse solution -> List[List[InnerNode]] aligned with cars order
        sol = json.loads(out_path.read_text(encoding="utf-8"))
        vehicle2path: Dict[int, List["InnerNode"]] = {}

        for r in sol.get("routes", []):
            vid = int(r.get("vehicle"))
            path: List["InnerNode"] = []
            for step in r.get("steps", []):
                t = step.get("type")
                if t not in ("pickup", "delivery"):
                    continue
                sid = int(step.get("id"))
                p, d = ship2pd[sid]
                path.append(p if t == "pickup" else d)
            vehicle2path[vid] = path

        res: List[List["InnerNode"]] = []
        for car in cars:
            res.append(vehicle2path.get(int(car.id), []))
        return res

@dataclasses.dataclass
class PDPTWSolutionBuilder(InitialSolutionBuilder, Generic[M]):
    solver: Solver  [M] | SolverFactory[M]
    model_factory: ModelFactory[M]

    max_problem_size: int = 25
    inverse_weight: bool = False

    # def solve_partition(self, routing_manager: RoutingManager) -> list[list[InnerNode]]:
    #     model = self.model_factory.build_model(routing_manager)
    #     solver = self.solver
    #     if isinstance(solver, SolverFactory):
    #         solver = solver.build_solver(model)
    #     return solver.solve(model)
    def solve_partition(self, routing_manager: RoutingManager) -> list[list[InnerNode]]:
        solver = self.solver
        if isinstance(solver, SolverFactory):
            solver = solver.build_solver(None)

        # Если solver умеет решать напрямую по routing_manager (VROOM) — используем это
        if hasattr(solver, "solve_routing_manager"):
            return solver.solve_routing_manager(routing_manager)

        # Иначе — старый путь (OR-Tools)
        model = self.model_factory.build_model(routing_manager)
        return solver.solve(model)


    def get_initial_solution(self, routing_manager: RoutingManager) -> List[List[InnerNode]]:
        cg = PDPTWSolutionBuilder.generate_full_graph(routing_manager)

        start2end: dict[int, list[InnerNode]] = {}
        for pd in routing_manager.get_pick_up_and_delivery_nodes():
            a: InnerNode = routing_manager.nodes()[pd[0]]
            b: InnerNode = routing_manager.nodes()[pd[1]]
            cg.add_node(a.id)
            start2end[a.id] = [a, b]

        cg = cg.to_undirected()

        for u, v, d in cg.edges(data=True):
            d['length'] = 1 / (0.0001 + d['length'])

        ucg = cg.to_undirected()
        if nx.is_connected(ucg):
            graphs = [cg]
        else:
            res = []
            for i, c in enumerate(nx.connected_components(cg)):
                res.append(cg.subgraph(c))
            graphs = res

        car2path = {}
        NUM_SOl = 0
        for cg in graphs:
            G: ig.Graph = ig.Graph.from_networkx(cg)
            l, r = 0.1, 128.0
            iterations = 0
            if len(cg.edges) == 0:
                cms = [{u} for u in cg.nodes()]
            else:
                cms = find_cms_classic(G, resolution=(l + r) / 2)
                # cms = nx.community.louvain_communities(cg, weight='length', resolution=(l + r) / 2)
                max_len_cms = max(len(c) for c in cms)
                while max_len_cms > self.max_problem_size or max_len_cms < 20:
                    if max_len_cms > self.max_problem_size:
                        l = (r + l) / 2
                    else:
                        r = (l + r) / 2
                    # cms = nx.community.louvain_communities(cg, weight='length', resolution=(l + r) / 2)
                    cms = find_cms_classic(G, resolution=(l + r) / 2)
                    max_len_cms = max(len(c) for c in cms)
                    log.debug(f"clustering: {max_len_cms, (l + r) / 2}")
                    iterations += 1
                    if iterations == 10:
                        break
            #print(len(cms))
            #print(len(routing_manager.cars()))
            for ii, c in enumerate(cms):
                nodes = [ccc for cc in c for ccc in start2end[cc]]
                cars = [car for car in routing_manager.cars() if car.id not in car2path]
                if not cars:
                    print(f"[DEBUG] Нет свободных машин на кластер {ii}, всего кластеров={len(cms)}, машин={len(list(routing_manager.cars()))}")
                    continue
                part = routing_manager.sub_problem(
                    nodes,
                    cars
                )

                solution = self.solve_partition(part)

                for i, s in enumerate(solution):
                    if len(s) > 0:
                        car2path[part.cars()[i].id] = s

        solution = []
        for i, car in enumerate(routing_manager.cars()):
            if car.id in car2path:
                solution.append(car2path[car.id])
            else:
                solution.append([])
        return solution

    @classmethod
    def generate_full_graph(cls, routing_manager: RoutingManager) -> nx.DiGraph:
        cg = nx.DiGraph()

        for pd_indices1 in routing_manager.get_pick_up_and_delivery_nodes():
            pd1: list[InnerNode] = [routing_manager.nodes()[i] for i in pd_indices1]
            for pd_indices2 in routing_manager.get_pick_up_and_delivery_nodes():
                pd2: list[InnerNode] = [routing_manager.nodes()[i] for i in pd_indices2]

                a, b = pd1[0], pd1[1]
                c, d = pd2[0], pd2[1]

                if a.id == c.id:
                    continue

                l0 = routing_manager.get_distance(a, b) + routing_manager.get_distance(c, d) + 0.01
                t0 = routing_manager.get_time(a, b) + routing_manager.get_time(c, d) + 0.01

                l1, t1, remainders = min(
                    get_len([a, b, c, d], routing_manager),

                    get_len([a, c, d, b], routing_manager),
                    get_len([a, c, b, d], routing_manager),

                    key=lambda x: x[0],
                )

                if l1 > 0 and math.isinf(l1):
                    continue
                cost = min((l1 - l0) / l0, 2)
                cost = np.exp(cost)

                if (a.id, c.id) not in cg.edges() or cost < cg.edges()[a.id, c.id]['length']:
                    if (a.id, c.id) in cg.edges():
                        cg.edges()[a.id, c.id]['length'] = min(cost, cg.edges()[a.id, c.id]['length'])
                    else:
                        cg.add_edge(a.id, c.id, length=cost)

                    cg.edges()[a.id, c.id]['l_ab'] = routing_manager.get_distance(a, b)
                    cg.edges()[a.id, c.id]['l_cd'] = routing_manager.get_distance(c, d)
                    cg.edges()[a.id, c.id]['l0'] = l0
                    cg.edges()[a.id, c.id]['l1'] = l1

                    cg.edges()[a.id, c.id]['t_ab'] = routing_manager.get_time(a, b)
                    cg.edges()[a.id, c.id]['t_cd'] = routing_manager.get_time(c, d)
                    cg.edges()[a.id, c.id]['t0'] = t0
                    cg.edges()[a.id, c.id]['t1'] = t1

                    cg.edges()[a.id, c.id]['remainders'] = remainders

        return cg
 
# # class PDPTWSolutionBuilderWithGraph(PDPTWSolutionBuilder):
#     def __init__(self, solver, model_factory, graph_path: str, max_problem_size: int = 100, inverse_weight: bool = False):
#         super().__init__(solver=solver, model_factory=model_factory, 
#                          max_problem_size=max_problem_size, inverse_weight=inverse_weight)
#         self.graph_path = graph_path
#     def get_initial_solution(self, routing_manager):
#         # Загрузить предвычисленный граф с весами
#         cg = self.graph_path # !!!
#         start2end: dict[int, list[InnerNode]] = {}
#         for pd in routing_manager.get_pick_up_and_delivery_nodes():
#             a: InnerNode = routing_manager.nodes()[pd[0]]
#             b: InnerNode = routing_manager.nodes()[pd[1]]
#             cg.add_node(a.id)
#             start2end[a.id] = [a, b]
#             # print(a)
#             # print(b)
#             # print(a.id)
#             # print(b.id)
#         cg_1 = nx.DiGraph()
#         inner_nodes = []
#         for (a, b) in start2end.values():
#             inner_nodes.append(a)
#             inner_nodes.append(b)
#         for node in inner_nodes:
#             cg_1.add_node(node.id, inner_node=node, routing_node=node.routing_node)
#         nodes = list(cg_1.nodes)
#         for i in range(len(nodes)):
#             for j in range(i+1, len(nodes)):
#                 u = nodes[i]
#                 v = nodes[j]
#                 ru = cg_1.nodes[u]['routing_node']
#                 rv = cg_1.nodes[v]['routing_node']
#                 # Если в исходном cg есть ребро между ru и rv, копируем его
#                 if cg.has_edge(ru, rv):
#                     edge_data = cg.get_edge_data(ru, rv) or {}
#                     # Создаём ребро между объектами u, v с теми же атрибутами
#                     cg_1.add_edge(u, v, **edge_data)   
#         cg = cg_1
#            #cg_1.add_node(a.id)
#             #start2end[a.id] = [a, b]
#         # if isinstance(cg, nx.DiGraph):
#         #     cg = cg.to_undirected()
#         # else:
#         #     cg = cg
#         # cg_1 = nx.DiGraph()
        
#         # start2end: dict[int, list[InnerNode]] = {}
#         # id2inner: dict[int, InnerNode] = {}
#         # # for pd in routing_manager.get_pick_up_and_delivery_nodes():
#         # #     a: InnerNode = routing_manager.nodes()[pd[0]]
#         # #     b: InnerNode = routing_manager.nodes()[pd[1]]
#         # #     cg_1.add_node(a.id)
#         # #     start2end[a.id] = [a, b]
#         # for pd in routing_manager.get_pick_up_and_delivery_nodes():
#         #     a: InnerNode = routing_manager.nodes()[pd[0]]
#         #     b: InnerNode = routing_manager.nodes()[pd[1]]
#         #     # вместо cg_1.add_node(a.id) — добавляем сам объект InnerNode как узел
#         #     if a not in cg_1:
#         #         cg_1.add_node(a.id, inner=a)
#         #     if b not in cg_1:
#         #         cg_1.add_node(b.id, inner=b)
#         #     start2end[a.id] = [a, b]
#         #     id2inner[a.id] = a
#         #     id2inner[b.id] = b

#         # --- Теперь скопируем ребра из исходного cg (в котором узлы — id) в cg_1,
#         #     но между объектами InnerNode ---
#         # Предполагается, что у вас есть переменная `cg` (оригинальный graph с node id)
#         # for u_id, v_id, attrs in cg.edges(data=True):
#         #     if u_id in id2inner and v_id in id2inner: 
#         #         # добавляем ребро между объектами InnerNode, копируя все атрибуты
#         #         cg_1.add_edge(u_id, v_id, **dict(attrs))
        

#         # cg = cg_1
#         ucg = cg.to_undirected()
#         if nx.is_connected(ucg):
#             graphs = [cg]
#         else:
#             res = []
#             for i, c in enumerate(nx.connected_components(cg)):
#                 res.append(cg.subgraph(c))
#             graphs = res
#         car2path = {}
#         for cg in graphs:
#             G: ig.Graph = ig.Graph.from_networkx(cg)
#             l, r = 0.1, 128.0
#             iterations = 0
#             if len(cg.edges) == 0:
#                 cms = [{u} for u in cg.nodes()]
#             else:
#                 cms = find_cms(G, resolution=(l + r) / 2)
#                 # cms = nx.community.louvain_communities(cg, weight='length', resolution=(l + r) / 2)
#                 max_len_cms = max(len(c) for c in cms)
#                 while max_len_cms > self.max_problem_size or max_len_cms < 20:
#                     if max_len_cms > self.max_problem_size:
#                         l = (r + l) / 2
#                     else:
#                         r = (l + r) / 2
#                     # cms = nx.community.louvain_communities(cg, weight='length', resolution=(l + r) / 2)
#                     cms = find_cms(G, resolution=(l + r) / 2)
#                     max_len_cms = max(len(c) for c in cms)
#                     log.debug(f"clustering: {max_len_cms, (l + r) / 2}")
#                     iterations += 1
#                     if iterations == 10:
#                         break

#             for ii, c in enumerate(cms):
#                 nodes = [ccc for cc in c for ccc in start2end[cc]]
#                 cars = [car for car in routing_manager.cars() if car.id not in car2path]
#                 part = routing_manager.sub_problem(
#                     nodes,
#                     cars
#                 )
#                 solution = self.solve_partition(part)
#                 for i, s in enumerate(solution):
#                     if len(s) > 0:
#                         car2path[part.cars()[i].id] = s
#         solution = []
#         for i, car in enumerate(routing_manager.cars()):
#             if car.id in car2path:
#                 solution.append(car2path[car.id])
#             else:
#                 solution.append([])
#         return solution
    
#     @classmethod
#     def generate_full_graph(cls, routing_manager: RoutingManager) -> nx.DiGraph:
#         cg = nx.DiGraph()

#         for pd_indices1 in routing_manager.get_pick_up_and_delivery_nodes():
#             pd1: list[InnerNode] = [routing_manager.nodes()[i] for i in pd_indices1]
#             for pd_indices2 in routing_manager.get_pick_up_and_delivery_nodes():
#                 pd2: list[InnerNode] = [routing_manager.nodes()[i] for i in pd_indices2]

#                 a, b = pd1[0], pd1[1]
#                 c, d = pd2[0], pd2[1]

#                 if a.id == c.id:
#                     continue

#                 l0 = routing_manager.get_distance(a, b) + routing_manager.get_distance(c, d) + 0.01
#                 t0 = routing_manager.get_time(a, b) + routing_manager.get_time(c, d) + 0.01

#                 l1, t1, remainders = min(
#                     get_len([a, b, c, d], routing_manager),

#                     get_len([a, c, d, b], routing_manager),
#                     get_len([a, c, b, d], routing_manager),

#                     key=lambda x: x[0],
#                 )

#                 if l1 > 0 and math.isinf(l1):
#                     continue
#                 cost = min((l1 - l0) / l0, 2)
#                 cost = np.exp(cost)

#                 if (a.id, c.id) not in cg.edges() or cost < cg.edges()[a.id, c.id]['length']:
#                     if (a.id, c.id) in cg.edges():
#                         cg.edges()[a.id, c.id]['length'] = min(cost, cg.edges()[a.id, c.id]['length'])
#                     else:
#                         cg.add_edge(a.id, c.id, length=cost)

#                     cg.edges()[a.id, c.id]['l_ab'] = routing_manager.get_distance(a, b)
#                     cg.edges()[a.id, c.id]['l_cd'] = routing_manager.get_distance(c, d)
#                     cg.edges()[a.id, c.id]['l0'] = l0
#                     cg.edges()[a.id, c.id]['l1'] = l1

#                     cg.edges()[a.id, c.id]['t_ab'] = routing_manager.get_time(a, b)
#                     cg.edges()[a.id, c.id]['t_cd'] = routing_manager.get_time(c, d)
#                     cg.edges()[a.id, c.id]['t0'] = t0
#                     cg.edges()[a.id, c.id]['t1'] = t1

#                     cg.edges()[a.id, c.id]['remainders'] = remainders

#         return cg

@dataclasses.dataclass
class PDPTWSolutionBuilderWithGraph(PDPTWSolutionBuilder):
    def __init__(self, solver, model_factory, graph_path: str, max_problem_size: int = 100, inverse_weight: bool = False):
        super().__init__(solver=solver, model_factory=model_factory, 
                         max_problem_size=max_problem_size, inverse_weight=inverse_weight)
        self.graph_path = graph_path

    def solve_partition_with_init_solution(self, routing_manager: RoutingManager, init_sol_union: list[list[InnerNode]]) -> list[list[InnerNode]]:
        model = self.model_factory.build_model(routing_manager)
        init_builder = PDPTWSolutionBuilderWithGraph1[M](initial_solution=init_sol_union)
        solver = VRPSolver(
            initial_solution_builder=init_builder,
            model_config=ModelConfig(max_execution_time_minutes=5, max_solution_number=50),
        )
        if isinstance(solver, SolverFactory):
            solver = solver.build_solver(model)
        return solver.solve(model)
    
    def get_initial_solution(self, routing_manager: RoutingManager) -> List[List[InnerNode]]:
        cg: nx.DiGraph = self.graph_path
        #print(cg.nodes(data=True))
        #print(cg.edges(data=True))

        start2end: dict[int, list[InnerNode]] = {}
        for pd in routing_manager.get_pick_up_and_delivery_nodes():
            a: InnerNode = routing_manager.nodes()[pd[0]]
            b: InnerNode = routing_manager.nodes()[pd[1]]
            #cg.add_node(a.id)
            start2end[a.id] = [a, b]

        cg = cg.to_undirected()

        cg_1 = nx.Graph()
        for inner_node in routing_manager.nodes():  
            if inner_node.id in start2end:
                cg_1.add_node(inner_node.id)

        for inner_node_1 in routing_manager.nodes():
            for inner_node_2 in routing_manager.nodes():
                if cg.has_edge(inner_node_1.routing_node.id, inner_node_2.routing_node.id) and (inner_node_1.id in start2end) and (inner_node_2.id in start2end) :
                    edge_data = cg.get_edge_data(inner_node_1.routing_node.id, inner_node_2.routing_node.id)
                    cg_1.add_edge(inner_node_1.id, inner_node_2.id, **edge_data)

        cg = cg_1

        # weight уже содержит предсказанную частоту n/M из дообученной модели
        # (ранее: p_hat перезаписывал weight; теперь weight напрямую используется)
        # for u, v, data in cg.edges(data=True):
        #     if 'p_hat' in data:
        #         data['weight'] = data['p_hat']

        ucg = cg.to_undirected()
        if nx.is_connected(ucg):
            graphs = [cg]
        else:
            graphs = [cg.subgraph(c).copy() for c in nx.connected_components(ucg)]

        car2path = {}
        NUM_SOl = 0
        for cg in graphs:
            max_w = -1
            for u, v, data in cg.edges(data=True):
                if data['weight'] > max_w:
                    max_w = data['weight']
            if max_w > 0:
                for u, v, data in cg.edges(data=True):
                    w = data.get('weight')
                    data['weight'] = (w / max_w) * 10
            G: ig.Graph = ig.Graph.from_networkx(cg)
            #print(G.edge_attributes())
            res = 0
            #for qq in cg.edges(data='weight'):
                #if qq[2] != 0:
                    #res += qq[2]
                    #print(qq)
            #print(res)
            #print(len(cg.edges()))
            num_cars = len(list(routing_manager.cars()))
            l, r = 0.0001, 128.0
            iterations = 0
            if len(cg.edges) == 0:
                cms = [{u} for u in cg.nodes()]
            else:
                cms = find_cms(G, resolution=(l + r) / 2)
                max_len_cms = max(len(c) for c in cms)
                while max_len_cms > self.max_problem_size or max_len_cms < 20 or len(cms) > num_cars:
                    if max_len_cms > self.max_problem_size or len(cms) > num_cars:
                        # Слишком мелкие кластеры или слишком много — понижаем resolution
                        r = (l + r) / 2
                    else:
                        l = (r + l) / 2
                    cms = find_cms(G, resolution=(l + r) / 2)
                    max_len_cms = max(len(c) for c in cms)
                    log.debug(f"clustering: max_size={max_len_cms}, n_clusters={len(cms)}, resolution={(l + r) / 2}")
                    iterations += 1
                    if iterations == 20:
                        break
                print(f"[DEBUG] Кластеризация: {len(cms)} кластеров, max_size={max_len_cms}, машин={num_cars}, resolution={(l+r)/2:.6f}")
            #print('3', len(cms))
            for ii, c in tqdm(enumerate(cms), total=len(cms), leave=False):
                nodes = [ccc for cc in c for ccc in start2end[cc]]
                free_cars = [car for car in routing_manager.cars() if car.id not in car2path]

                if not free_cars:
                    # --- НОВЫЙ ПОДХОД: консолидация через sub-VROOM ---
                    # Ресолвим уже найденные маршруты с меньшим числом машин (0.8x),
                    # освобождая слоты для оставшихся кластеров.
                    all_assigned_nodes = [n for path in car2path.values() for n in path]
                    used_car_ids = set(car2path.keys())
                    used_cars = [car for car in routing_manager.cars() if car.id in used_car_ids]

                    target_n = max(1, int(len(used_cars) * 0.8))
                    consolidation_cars = used_cars[:target_n]

                    print(f"[DEBUG] Консолидация: {len(all_assigned_nodes)} нод, "
                          f"{len(used_cars)} -> {target_n} машин")

                    con_rm = routing_manager.sub_problem(all_assigned_nodes, consolidation_cars)
                    con_sol = self.solve_partition(con_rm)

                    car2path = {}
                    for i, s in enumerate(con_sol):
                        if s:
                            car2path[con_rm.cars()[i].id] = s

                    free_cars = [car for car in routing_manager.cars() if car.id not in car2path]
                    print(f"[DEBUG] После консолидации: {len(car2path)} занято, {len(free_cars)} свободно")

                    if not free_cars:
                        print(f"[WARN] Кластер {ii}: нет машин после консолидации, пропускаем")
                        continue

                    # --- СТАРЫЙ ПОДХОД (greedy insertion, закомментирован) ---
                    # # Машин нет — пробуем вставить заказы в конец существующих
                    # # маршрутов с проверкой TW + capacity
                    # if not hasattr(self, '_route_finish'):
                    #     self._route_finish = {}
                    #     self._route_load = {}
                    #     first_car = list(routing_manager.cars())[0]
                    #     if hasattr(first_car, 'capacity'):
                    #         self._car_capacity = int(first_car.capacity[0]) if hasattr(first_car.capacity, '__len__') else int(first_car.capacity)
                    #     elif hasattr(first_car, 'tariff') and hasattr(first_car.tariff, 'capacity'):
                    #         self._car_capacity = int(first_car.tariff.capacity[0])
                    #     else:
                    #         self._car_capacity = 10**9
                    #     for car_id, path in car2path.items():
                    #         if not path:
                    #             self._route_finish[car_id] = 0
                    #             self._route_load[car_id] = 0
                    #             continue
                    #         t = path[0].start_time + path[0].service_time
                    #         prev = path[0]
                    #         feasible = True
                    #         current_load = 0
                    #         max_load = 0
                    #         for nd in path:
                    #             d = int(nd.demand[0]) if hasattr(nd, 'demand') and hasattr(nd.demand, '__len__') else 0
                    #             current_load += d
                    #             max_load = max(max_load, current_load)
                    #         self._route_load[car_id] = max_load
                    #         for nd in path[1:]:
                    #             t = t + routing_manager.get_time(prev, nd)
                    #             if t > nd.end_time:
                    #                 feasible = False
                    #                 break
                    #             t = max(t, nd.start_time) + nd.service_time
                    #             prev = nd
                    #         self._route_finish[car_id] = t if feasible else float('inf')
                    # n_inserted = 0
                    # n_unassigned = 0
                    # for pickup_id in c:
                    #     p_node, d_node = start2end[pickup_id]
                    #     pickup_demand = int(p_node.demand[0]) if hasattr(p_node, 'demand') and hasattr(p_node.demand, '__len__') else 0
                    #     best_car_id = None
                    #     best_cost = float('inf')
                    #     for car_id, path in car2path.items():
                    #         if not path:
                    #             continue
                    #         finish = self._route_finish.get(car_id, float('inf'))
                    #         if finish == float('inf'):
                    #             continue
                    #         if self._route_load.get(car_id, 0) + pickup_demand > self._car_capacity:
                    #             continue
                    #         arrival_p = finish + routing_manager.get_time(path[-1], p_node)
                    #         start_p = max(arrival_p, p_node.start_time)
                    #         if start_p > p_node.end_time:
                    #             continue
                    #         arrival_d = start_p + p_node.service_time + routing_manager.get_time(p_node, d_node)
                    #         start_d = max(arrival_d, d_node.start_time)
                    #         if start_d > d_node.end_time:
                    #             continue
                    #         cost = routing_manager.get_distance(path[-1], p_node) + routing_manager.get_distance(p_node, d_node)
                    #         if cost < best_cost:
                    #             best_cost = cost
                    #             best_car_id = car_id
                    #     if best_car_id is not None:
                    #         car2path[best_car_id].extend([p_node, d_node])
                    #         arrival_p = self._route_finish[best_car_id] + routing_manager.get_time(car2path[best_car_id][-3], p_node) if len(car2path[best_car_id]) >= 3 else p_node.start_time
                    #         start_p = max(arrival_p, p_node.start_time)
                    #         arrival_d = start_p + p_node.service_time + routing_manager.get_time(p_node, d_node)
                    #         self._route_finish[best_car_id] = max(arrival_d, d_node.start_time) + d_node.service_time
                    #         self._route_load[best_car_id] = self._route_load.get(best_car_id, 0) + pickup_demand
                    #         n_inserted += 1
                    #     else:
                    #         n_unassigned += 1
                    # print(f"[DEBUG] Кластер {ii}: вставлено {n_inserted}, не влезло {n_unassigned}")
                    # continue

                part_routing_manager = routing_manager.sub_problem(nodes, free_cars)
                solution_routing_manager = self.solve_partition(part_routing_manager)
                for i, s in enumerate(solution_routing_manager):
                    if len(s) > 0:
                        car2path[part_routing_manager.cars()[i].id] = s

        # ── Повторная обработка непокрытых cargo (выпали из sub-VROOM как unassigned) ──
        covered_cargo_ids = set()
        for path in car2path.values():
            for node in path:
                if node.id in start2end:
                    covered_cargo_ids.add(node.id)
        uncovered_ids = set(start2end.keys()) - covered_cargo_ids

        if uncovered_ids:
            print(f"[WARN] После основного цикла не покрыто {len(uncovered_ids)} cargo: {sorted(uncovered_ids)[:10]}")
            uncovered_nodes = [n for uid in uncovered_ids for n in start2end[uid]]
            free_cars = [car for car in routing_manager.cars() if car.id not in car2path]

            if not free_cars:
                # Нет свободных машин — консолидируем уже решённые маршруты
                all_assigned_nodes = [n for path in car2path.values() for n in path]
                used_car_ids = set(car2path.keys())
                used_cars = [car for car in routing_manager.cars() if car.id in used_car_ids]
                target_n = max(1, int(len(used_cars) * 0.8))
                consolidation_cars = used_cars[:target_n]
                print(f"[DEBUG] Консолидация для непокрытых: {len(all_assigned_nodes)} нод, "
                      f"{len(used_cars)} -> {target_n} машин")
                con_rm = routing_manager.sub_problem(all_assigned_nodes, consolidation_cars)
                con_sol = self.solve_partition(con_rm)
                car2path = {}
                for i, s in enumerate(con_sol):
                    if s:
                        car2path[con_rm.cars()[i].id] = s
                free_cars = [car for car in routing_manager.cars() if car.id not in car2path]
                print(f"[DEBUG] После консолидации: {len(car2path)} занято, {len(free_cars)} свободно")

            if free_cars:
                uncovered_rm = routing_manager.sub_problem(uncovered_nodes, free_cars)
                uncovered_sol = self.solve_partition(uncovered_rm)
                for i, s in enumerate(uncovered_sol):
                    if s:
                        car2path[uncovered_rm.cars()[i].id] = s
            else:
                print(f"[WARN] Нет машин для непокрытых cargo после консолидации — пропускаем")
        # ────────────────────────────────────────────────────────────────────────

        # ── Верификация покрытия ────────────────────────────────────────────
        covered_cargo_ids = set()
        for path in car2path.values():
            for node in path:
                if node.id in start2end:
                    covered_cargo_ids.add(node.id)
        total_cargo = len(start2end)
        missing_ids = set(start2end.keys()) - covered_cargo_ids
        print(f"[COVERAGE] cargo в начальном решении: {len(covered_cargo_ids)}/{total_cargo}"
              + (f"  MISSING={len(missing_ids)}: {sorted(missing_ids)[:10]}..." if missing_ids else "  OK"))
        # ───────────────────────────────────────────────────────────────────

        solution = []
        for i, car in enumerate(routing_manager.cars()):
            if car.id in car2path:
                solution.append(car2path[car.id])
            else:
                solution.append([])
        return solution

@dataclasses.dataclass
class PDPTWSolutionBuilderWithGraph1(InitialSolutionBuilder, Generic [M], ):
    initial_solution: list[list[InnerNode]]

    def get_initial_solution(self, routing_manager: RoutingManager) -> list[list[InnerNode]]: 
        return self.initial_solution


def find_cms_classic(g: ig.Graph, resolution):
    partition = la.find_partition(g,
                                  partition_type=la.CPMVertexPartition,
                                  weights=g.es['length'],  # Исправлено здесь
                                  resolution_parameter=resolution)
    communities = []
    for community in partition:
        node_set = set()
        for v in community:
            node_set.add(g.vs[v]['_nx_name'])
        communities.append(node_set)
    return communities

def find_cms(g: ig.Graph, resolution):
    # Get clustering
    partition = la.find_partition(g,
                                  partition_type=la.CPMVertexPartition,
                                  weights='weight',  # Исправлено здесь
                                  resolution_parameter=resolution)
    communities = []
    for community in partition:
        node_set = set()
        for v in community:
            node_set.add(g.vs[v]['_nx_name'])
        communities.append(node_set)
    return communities



def get_len(nodes: list[InnerNode], routing_manager: RoutingManager) -> tuple[float, float, list[float]]:
    remainders = [nodes[0].end_time - nodes[0].start_time]
    time = nodes[0].start_time + nodes[0].service_time
    total_length = 0.0
    prev = nodes[0]
    for node in nodes[1:]:
        time = int(round(time + routing_manager.get_time(prev, node)))
        remainders.append(node.end_time - int(round(time)))
        total_length += routing_manager.get_distance(prev, node)
        a, b = node.start_time, node.end_time
        if time > b + 1:
            return float('inf'), float('inf'), []
        time = int(round(max(time, a) + node.service_time))
        prev = node
    return total_length, float(time), remainders
