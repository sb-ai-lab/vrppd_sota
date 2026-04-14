"""
prepare_finetune_dataset.py

Для каждого обучающего инстанса:
  1. Запускает VROOM M раз в режиме cold-start (init_routes=[])
  2. Из каждого маршрута извлекает pickup-ID cargo, которые оказались вместе
  3. Для каждого ребра (u,v) в condition_graph вычисляет y = n/M — частоту совместного появления
  4. Сохраняет condition_graph_labeled.pkl с атрибутом 'weight'

После обработки всех инстансов:
  5. Вычисляет norm_stats_train.pt (mean/std по всем обучающим рёбрам)
"""

import json
import pickle
import random
import sys
import uuid
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

# vrp_study (для parse_data)
sys.path.insert(0, str(Path(__file__).parent / 'src'))
from vrp_study.data_loader import parse_data

# vroom_bridge
_FOR_SERVER = Path(r'C:\Users\Андрей\Desktop\Ride-vrp\for_server')
sys.path.insert(0, str(_FOR_SERVER))
from tools.vroom_bridge.vroom_warmstart import (
    li_lim_to_vroom_input,
    inject_steps_from_node_routes,
    run_vroom_in_docker,
    parse_vroom_solution_to_node_routes,
    write_result_txt,
)

# ─────────────────────────── НАСТРОЙКИ ───────────────────────────

TRAIN_DIR = Path(r'C:\Users\Андрей\Desktop\create_bench\clust_cond_1000_v_4_train')

PROJECT_ROOT       = _FOR_SERVER
DOCKER_IMAGE       = "ghcr.io/vroom-project/vroom-docker:v1.15.0-rc.1"
VROOM_SCRIPTS_ROOT = (_FOR_SERVER / "vroom_scripts").resolve()
TMP_BASE           = _FOR_SERVER / "state" / "tmp_finetune_dataset"

M           = 12   # число запусков VROOM на каждый инстанс
EXPLORATION = 5    # максимальный уровень исследования VROOM
THREADS     = 4    # потоки внутри одного запуска VROOM

NORM_STATS_OUT = Path(__file__).parent / 'norm_stats_train.pt'

NUM_KEYS = ["length", "l_ab", "l_cd", "l0", "l1", "t_ab", "t_cd", "t0", "t1"]
REM_LEN  = 4

# ─────────────────────────────────────────────────────────────────


def edge_attr_to_feat(attr: dict) -> list:
    feat = [float(attr.get(k, 0.0)) for k in NUM_KEYS]
    rems = attr.get("remainders", [0, 0, 0, 0])
    if not isinstance(rems, (list, tuple)):
        rems = [rems]
    rems = list(rems)
    if len(rems) < REM_LEN:
        rems += [0] * (REM_LEN - len(rems))
    feat.extend(float(x) for x in rems[:REM_LEN])
    return feat


def get_pickup_ids(instance_dir: Path) -> set:
    """Возвращает множество pickup-node-ID всех cargo в инстансе."""
    depo, cargos, tariff = parse_data(str(instance_dir / 'instance.txt'))
    return {crg.nodes[0].id for crg in cargos}


def routes_to_coroute_counts(routes, pickup_ids: set) -> dict:
    """
    Для списка маршрутов считает, сколько раз каждая пара (pickup_a, pickup_b)
    оказалась на одном маршруте.
    Граф directed — пара добавляется в обоих направлениях: (a,b) и (b,a).
    """
    counts = defaultdict(int)
    for route in routes:
        pickups = [nid for nid in route if nid in pickup_ids]
        for a in pickups:
            for b in pickups:
                if a != b:
                    counts[(a, b)] += 1
    return counts


def build_one(instance_dir: Path) -> dict:
    name = instance_dir.name
    print(f'\n=== {name} ===')

    pkl_in  = instance_dir / 'condition_graph.pkl'
    pkl_out = instance_dir / 'condition_graph_labeled.pkl'

    if pkl_out.exists():
        print(f'  [SKIP] condition_graph_labeled.pkl уже существует')
        with open(pkl_in, 'rb') as f:
            G = pickle.load(f)
        return {'name': name, 'edges': G.number_of_edges(), 'skipped': True}

    if not pkl_in.exists():
        print(f'  [ERR] condition_graph.pkl не найден')
        return {'name': name, 'edges': 0, 'error': 'no condition_graph.pkl'}

    with open(pkl_in, 'rb') as f:
        G = pickle.load(f)

    pickup_ids    = get_pickup_ids(instance_dir)
    instance_path = instance_dir / 'instance.txt'
    durations_npy = instance_dir / 'durations_s.npy'
    durations_mat = np.load(durations_npy) if durations_npy.exists() else None

    def _dist(route_ids):
        if not route_ids or len(route_ids) < 2:
            return 0.0
        if durations_mat is not None:
            return float(sum(durations_mat[int(a), int(b)]
                             for a, b in zip(route_ids, route_ids[1:])))
        return 0.0

    total_counts = defaultdict(int)
    n_ok = 0

    tmp_dir = TMP_BASE / name
    tmp_dir.mkdir(parents=True, exist_ok=True)

    for run_idx in range(M):
        run_id     = uuid.uuid4().hex[:8]
        vroom_in   = tmp_dir / f'instance.{run_id}.vroom.json'
        vroom_warm = tmp_dir / f'instance.{run_id}.vroom.warm.json'
        vroom_sol  = tmp_dir / f'instance.{run_id}.solution.json'
        out_txt    = tmp_dir / f'run_{run_idx:03d}.txt'
        try:
            # 1. Генерируем стандартный VROOM-вход
            li_lim_to_vroom_input(
                VROOM_SCRIPTS_ROOT, instance_path, vroom_in,
                scale=1,
                matrix_npy=durations_npy if durations_npy.exists() else None,
            )

            # 2. Перемешиваем shipments с seed=run_idx — ломаем детерминизм VROOM
            data = json.loads(vroom_in.read_text(encoding='utf-8'))
            random.Random(run_idx).shuffle(data['shipments'])
            vroom_in.write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')

            # 3. Cold-start (пустые маршруты)
            inject_steps_from_node_routes(vroom_in, [], vroom_warm)

            # 4. Запуск VROOM
            run_vroom_in_docker(
                PROJECT_ROOT, vroom_warm, vroom_sol, DOCKER_IMAGE,
                threads=THREADS, exploration=EXPLORATION,
            )

            # 5. Парсим маршруты
            routes, unassigned = parse_vroom_solution_to_node_routes(vroom_warm, vroom_sol)

            # 6. Пишем txt
            total = sum(_dist(r) for r in routes)
            write_result_txt(out_txt, instance_path.stem, routes, total)

            run_counts = routes_to_coroute_counts(routes, pickup_ids)
            for pair, cnt in run_counts.items():
                total_counts[pair] += cnt
            n_ok += 1
            print(f'  run {run_idx+1:2d}/{M}: {len(routes)} routes, '
                  f'unassigned={len(unassigned)}, total={total:.0f}')
        except Exception as e:
            print(f'  run {run_idx+1:2d}/{M}: FAILED — {e}')

    if n_ok == 0:
        print(f'  [ERR] все {M} запусков упали')
        return {'name': name, 'edges': G.number_of_edges(), 'error': 'all runs failed'}

    # y = (число запусков, где пара была вместе) / n_ok
    n_edges    = G.number_of_edges()
    n_positive = 0
    for u, v, data in G.edges(data=True):
        y = total_counts.get((u, v), 0) / n_ok
        data['weight'] = float(y)
        if y > 1e-9:
            n_positive += 1

    pos_ratio = n_positive / n_edges if n_edges > 0 else 0
    print(f'  edges={n_edges}, positive={n_positive} ({pos_ratio:.1%}), runs_ok={n_ok}/{M}')

    with open(pkl_out, 'wb') as f:
        pickle.dump(G, f)
    print(f'  -> сохранён {pkl_out.name}')

    return {
        'name': name,
        'edges': n_edges,
        'n_positive': n_positive,
        'pos_ratio': pos_ratio,
        'runs_ok': n_ok,
    }


def compute_norm_stats(instance_dirs: list) -> None:
    print('\n=== Вычисляем norm_stats_train.pt ===')
    all_feats = []

    for d in instance_dirs:
        pkl = d / 'condition_graph_labeled.pkl'
        if not pkl.exists():
            pkl = d / 'condition_graph.pkl'
        if not pkl.exists():
            print(f'  [WARN] нет графа в {d.name}')
            continue
        with open(pkl, 'rb') as f:
            G = pickle.load(f)
        for _, _, data in G.edges(data=True):
            all_feats.append(edge_attr_to_feat(data))

    if not all_feats:
        print('  [ERR] нет данных для нормировки')
        return

    arr  = np.array(all_feats, dtype=np.float32)
    mean = arr.mean(axis=0)
    std  = arr.std(axis=0)
    std[std < 1e-9] = 1.0

    feat_names = NUM_KEYS + [f'rem[{i}]' for i in range(REM_LEN)]
    print(f'  Всего рёбер: {len(all_feats)}')
    for i, fn in enumerate(feat_names):
        print(f'  {fn:<12}: mean={mean[i]:.4f}, std={std[i]:.4f}')

    torch.save({'mean': torch.tensor(mean), 'std': torch.tensor(std)}, NORM_STATS_OUT)
    print(f'\n  -> сохранён {NORM_STATS_OUT}')


def main():
    instance_dirs = sorted(TRAIN_DIR.glob('instance_*'))
    print(f'Инстансов: {len(instance_dirs)}  |  M={M}  |  итого={len(instance_dirs) * M} запусков VROOM')

    results = []
    for d in instance_dirs:
        res = build_one(d)
        results.append(res)

    print('\n' + '=' * 60)
    print('ИТОГО:')
    for r in results:
        if r.get('skipped'):
            print(f"  {r['name']}: SKIPPED")
        elif r.get('error'):
            print(f"  {r['name']}: ERROR — {r['error']}")
        else:
            print(f"  {r['name']}: edges={r['edges']}, "
                  f"pos={r.get('n_positive', '?')} ({r.get('pos_ratio', 0):.1%}), "
                  f"runs={r.get('runs_ok', '?')}/{M}")

    compute_norm_stats(instance_dirs)
    print('\nГотово.')


if __name__ == '__main__':
    main()
