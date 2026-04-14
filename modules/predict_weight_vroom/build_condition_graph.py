import pickle
import sys

import networkx as nx
import numpy as np

sys.path.insert(0, 'src')

from vrp_study.data_loader import parse_data
from vrp_study.pdptw_model.pdptw_routing_manager_builder import PDRoutingManagerBuilder
from vrp_study.pdptw_model.solution_builder import SolutionBuilder


def graph_to_real_node(g, rm):
    res = nx.DiGraph()
    for u, v, d in g.edges(data=True):
        a = rm.get_node(u).routing_node.id
        b = rm.get_node(v).routing_node.id
        res.add_edge(a, b, **d)
    return res


# 1. Парсим instance.txt
depo, cargos, tariff = parse_data('instance.txt')
print(f"Депо: id={depo.id}, грузов: {len(cargos)}")

# 2. Загружаем матрицу времён
durations_s = np.load('durations_s.npy')
print(f"Матрица времён: {durations_s.shape}")

# 3. Конвертируем numpy-матрицу в словарь {(id_i, id_j): seconds}
all_ids = [depo.id] + [n.id for crg in cargos for n in crg.nodes]
duration_dict = {(i, j): float(durations_s[i, j]) for i in all_ids for j in all_ids}

# 4. Строим routing manager
builder = PDRoutingManagerBuilder(
    distance_matrix=duration_dict,
    time_matrix=duration_dict
)
builder.add_tariff(tariff)
builder.add_cargos(cargos)
builder.add_depo(depo)
routing_manager = builder.build()
print("Routing manager построен")

# 5. Генерируем граф условия
sb = SolutionBuilder()
print("Генерация графа условия (может занять несколько минут)...")
cg = sb.generate_full_graph(routing_manager)
cg_real = graph_to_real_node(cg, routing_manager)
print(f"Граф: {cg_real.number_of_nodes()} узлов, {cg_real.number_of_edges()} рёбер")

# 6. Сохраняем
with open('condition_graph.pkl', 'wb') as f:
    pickle.dump(cg_real, f)
print("Граф сохранён в condition_graph.pkl")
