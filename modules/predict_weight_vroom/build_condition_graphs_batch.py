import json
import pickle
import sys
from pathlib import Path

import networkx as nx
import numpy as np

sys.path.insert(0, 'src')

from vrp_study.data_loader import parse_data
from vrp_study.pdptw_model.pdptw_routing_manager_builder import PDRoutingManagerBuilder
from vrp_study.pdptw_model.solution_builder import SolutionBuilder

BENCHMARK_DIR = Path(r'C:\Users\Андрей\Desktop\create_bench\clust_cond_1000_v_4_train')
OUT_DIR = BENCHMARK_DIR  # condition_graph.pkl сохраняется внутри каждой instance-папки

# Маппинг (n_clusters, intra_ratio) -> profile name для инстансов без профиля в имени папки
_PROFILES = {
    (5,  0.95): 'tight_clustered',
    (10, 0.85): 'standard',
    (15, 0.60): 'dispersed_loose',
    (20, 0.50): 'many_mixed',
    (7,  0.75): 'few_heavy',
}

_KNOWN_PROFILES = set(_PROFILES.values())


def _get_city_and_profile(instance_dir: Path) -> tuple[str, str]:
    """Читает город и профиль из meta.json."""
    meta = json.loads((instance_dir / 'meta.json').read_text())
    city = meta['city']

    # Если профиль есть напрямую в meta (может быть строкой или словарём)
    if 'profile' in meta:
        profile = meta['profile']
        if isinstance(profile, dict):
            profile = profile['name']
        return city, profile

    # Иначе определяем по папке: instance_XX_{city}_{profile}
    suffix = instance_dir.name.removeprefix(f"instance_{instance_dir.name.split('_')[1]}_")
    suffix = suffix.removeprefix(f"{city}_")
    if suffix in _KNOWN_PROFILES:
        return city, suffix

    # Fallback: по параметрам из meta.json
    key = (meta.get('n_clusters'), meta.get('intra_cluster_ratio'))
    profile = _PROFILES.get(key, 'unknown')
    return city, profile


def graph_to_real_node(g, rm):
    res = nx.DiGraph()
    for u, v, d in g.edges(data=True):
        a = rm.get_node(u).routing_node.id
        b = rm.get_node(v).routing_node.id
        res.add_edge(a, b, **d)
    return res


import torch as _torch

# Все 13 фичей, которые идут в модель (порядок = NUM_KEYS + remainders)
_ALL_FEAT_KEYS = ['length', 'l_ab', 'l_cd', 'l0', 'l1', 't_ab', 't_cd', 't0', 't1']
_REM_LEN = 4

# Загружаем целевые статистики (mean/std по обучающей выборке Li&Lim)
_ns = _torch.load(
    Path(__file__).resolve().parent / 'norm_stats_new.pt',
    map_location='cpu', weights_only=True,
)
_TARGET_MEAN = _ns['mean'].numpy()   # shape (13,)
_TARGET_STD = _ns['std'].numpy()


def rescale_graph_features(cg: nx.DiGraph, durations: np.ndarray) -> None:
    """Per-feature affine transform: приводит распределение каждой фичи
    к статистикам обучающей выборки Li&Lim (norm_stats_new.pt).

    Для каждой фичи:
        new = (old - old_mean) / old_std * target_std + target_mean

    После этого стандартная нормализация в predict_city_graphs.py:
        (new - target_mean) / target_std = (old - old_mean) / old_std

    даёт z-score с mean≈0, std≈1 — как на обучении.
    """
    edges = list(cg.edges(data=True))
    if not edges:
        return

    # Собираем сырые фичи в массив (n_edges, 13)
    raw = []
    for u, v, data in edges:
        row = [float(data.get(k, 0.0)) for k in _ALL_FEAT_KEYS]
        rems = data.get('remainders', [0, 0, 0, 0])
        if not isinstance(rems, (list, tuple)):
            rems = [rems]
        rems = list(rems)
        if len(rems) < _REM_LEN:
            rems += [0] * (_REM_LEN - len(rems))
        rems = rems[:_REM_LEN]
        row.extend(float(x) for x in rems)
        raw.append(row)
    raw = np.array(raw, dtype=np.float64)

    # Вычисляем per-feature mean/std
    old_mean = raw.mean(axis=0)
    old_std = raw.std(axis=0)
    old_std[old_std < 1e-9] = 1.0  # avoid division by zero

    # Affine transform: match target distribution
    new = (raw - old_mean) / old_std * _TARGET_STD + _TARGET_MEAN

    # Записываем обратно в граф
    for idx, (u, v, data) in enumerate(edges):
        for fi, key in enumerate(_ALL_FEAT_KEYS):
            data[key] = float(new[idx, fi])
        new_rems = [float(new[idx, len(_ALL_FEAT_KEYS) + ri]) for ri in range(_REM_LEN)]
        data['remainders'] = new_rems


def build_one(instance_dir: Path) -> None:
    city, profile = _get_city_and_profile(instance_dir)

    inst_pkl = instance_dir / 'condition_graph.pkl'
    if inst_pkl.exists():
        print(f'[SKIP] {instance_dir.name}  (condition_graph.pkl exists)')
        return

    print(f'[BUILD] {instance_dir.name}  ({city} / {profile}) ...')

    depo, cargos, tariff = parse_data(str(instance_dir / 'instance.txt'))

    durations_s = np.load(instance_dir / 'durations_s.npy')
    distances_m = np.load(instance_dir / 'distances_m.npy')
    all_ids = [depo.id] + [n.id for crg in cargos for n in crg.nodes]
    duration_dict  = {(i, j): float(durations_s[i, j]) for i in all_ids for j in all_ids}
    distance_dict  = {(i, j): float(distances_m[i, j]) for i in all_ids for j in all_ids}

    builder = PDRoutingManagerBuilder(
        distance_matrix=distance_dict,   # l_* = метры (геометрия маршрута)
        time_matrix=duration_dict,       # t_* = секунды (время проезда)
    )
    builder.add_tariff(tariff)
    builder.add_cargos(cargos)
    builder.add_depo(depo)
    routing_manager = builder.build()

    sb = SolutionBuilder()
    cg = sb.generate_full_graph(routing_manager)
    cg_real = graph_to_real_node(cg, routing_manager)

    # Per-feature affine transform к распределению Li&Lim
    # ЗАКОММЕНТИРОВАНО: rescaling уничтожает разницу между l_* (метры) и t_* (секунды),
    # т.к. в Li&Lim они были идентичны → target_mean/std одинаковые для обоих.
    # Теперь храним сырые значения; нормировка считается по тренировочным данным
    # в prepare_finetune_dataset.py и сохраняется в norm_stats_train.pt.
    # rescale_graph_features(cg_real, durations_s)
    print(f'  -> {cg_real.number_of_nodes()} nodes, {cg_real.number_of_edges()} edges')

    with open(inst_pkl, 'wb') as f:
        pickle.dump(cg_real, f)

    print(f'  → сохранён в {inst_pkl}')


if __name__ == '__main__':
    instance_dirs = sorted(BENCHMARK_DIR.glob('instance_*'))
    print(f'Найдено инстансов: {len(instance_dirs)}')
    for d in instance_dirs:
        build_one(d)
    print('Готово.')
