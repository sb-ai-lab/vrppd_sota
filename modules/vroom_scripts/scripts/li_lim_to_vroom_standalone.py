import argparse
import json
import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


def _is_numeric_line(line: str) -> bool:
    line = line.strip()
    return bool(line) and bool(re.match(r"^[\s\d\.\-]+$", line))


def _parse_numbers(tokens: List[str]) -> List[float]:
    out: List[float] = []
    for t in tokens:
        t = t.strip()
        if not t:
            continue
        out.append(float(t))
    return out


def parse_li_lim_pdptw(path: Path) -> Tuple[int, int, Dict[int, dict]]:
    """
    Универсальный парсер PDPTW Li&Lim:
    - В "шапке" обычно строка: vehicles capacity [speed]
    - Далее таблица узлов: id x y demand ready due service [pickup] [delivery]
    """
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()

    numeric_rows: List[List[float]] = []
    for line in lines:
        if not _is_numeric_line(line):
            continue
        parts = re.split(r"\s+", line.strip())
        nums = _parse_numbers(parts)
        if len(nums) >= 2:
            numeric_rows.append(nums)

    # найдём первую строку, похожую на узел (>=7 чисел)
    first_node_row_idx = None
    for i, row in enumerate(numeric_rows):
        if len(row) >= 7:
            first_node_row_idx = i
            break

    header_rows = numeric_rows if first_node_row_idx is None else numeric_rows[:first_node_row_idx]
    node_rows = [] if first_node_row_idx is None else numeric_rows[first_node_row_idx:]

    # vehicles, capacity берём из header (первые 2 числа строки)
    vehicles = None
    capacity = None
    for row in header_rows:
        if len(row) >= 2:
            v, cap = int(row[0]), int(row[1])
            if v > 0 and cap > 0:
                vehicles, capacity = v, cap
                break

    if vehicles is None or capacity is None:
        # fallback: иногда "шапка" попадает в node_rows
        for row in numeric_rows:
            if len(row) in (2, 3):
                v, cap = int(row[0]), int(row[1])
                if v > 0 and cap > 0:
                    vehicles, capacity = v, cap
                    break

    if vehicles is None or capacity is None:
        raise ValueError(
            "Не удалось найти 'vehicles capacity'. "
            "Проверьте формат файла: обычно первая числовая строка = vehicles capacity [speed]."
        )

    # узлы
    nodes: Dict[int, dict] = {}
    for row in node_rows if node_rows else numeric_rows:
        if len(row) < 7:
            continue

        node_id = int(row[0])
        x = float(row[1])
        y = float(row[2])
        demand = int(row[3])
        ready = int(row[4])
        due = int(row[5])
        service = int(row[6])
        pickup = int(row[7]) if len(row) >= 8 else 0
        delivery = int(row[8]) if len(row) >= 9 else 0

        nodes[node_id] = {
            "id": node_id,
            "x": x,
            "y": y,
            "demand": demand,
            "ready": ready,
            "due": due,
            "service": service,
            "pickup": pickup,
            "delivery": delivery,
        }

    if 0 not in nodes:
        raise ValueError("В узлах не найден depot с id=0. Проверьте файл (обычно depot = 0).")

    return vehicles, capacity, nodes


def build_standalone_vroom_json(
    instance_name: str,
    vehicles: int,
    capacity: int,
    nodes: Dict[int, dict],
    scale: int,
    duration_matrix: Optional[np.ndarray] = None,
) -> dict:
    """
    Standalone-инпут для VROOM:
    - shipments (pickup+delivery)
    - vehicles
    - matrices (durations/distances), целые числа

    Важно: если scale != 1, time_windows и service тоже масштабируются на scale.
    duration_matrix: если передана — ndarray shape (N, N) индексированная по node_id,
                     используется вместо Евклидовых расстояний.
    """

    node_ids_sorted = [0] + sorted([i for i in nodes.keys() if i != 0])
    idx_of: Dict[int, int] = {nid: i for i, nid in enumerate(node_ids_sorted)}
    locations: List[List[float]] = [[nodes[nid]["x"], nodes[nid]["y"]] for nid in node_ids_sorted]

    # shipments: используем поле delivery у pickup
    shipments: List[dict] = []
    for nid in node_ids_sorted:
        if nid == 0:
            continue
        delivery_id = int(nodes[nid].get("delivery", 0))
        if delivery_id and delivery_id in nodes:
            pickup_node = nodes[nid]
            delivery_node = nodes[delivery_id]

            amount = max(0, int(pickup_node["demand"]))

            shipments.append(
                {
                    "id": nid,
                    "amount": [amount],
                    "pickup": {
                        "id": nid,
                        "location_index": idx_of[nid],
                        "location": [pickup_node["x"], pickup_node["y"]],
                        "service": int(pickup_node["service"]) * scale,
                        "time_windows": [[int(pickup_node["ready"]) * scale, int(pickup_node["due"]) * scale]],
                    },
                    "delivery": {
                        "id": delivery_id,
                        "location_index": idx_of[delivery_id],
                        "location": [delivery_node["x"], delivery_node["y"]],
                        "service": int(delivery_node["service"]) * scale,
                        "time_windows": [[int(delivery_node["ready"]) * scale, int(delivery_node["due"]) * scale]],
                    },
                }
            )

    if not shipments:
        raise ValueError(
            "Не найдено ни одной пары pickup->delivery через поле delivery. "
            "Если в вашем файле пары кодируются иначе — нужно подстроить извлечение пар."
        )

    vehicles_list: List[dict] = []
    for vid in range(1, vehicles + 1):
        vehicles_list.append(
            {
                "id": vid,
                "profile": "car",
                "capacity": [capacity],
                "start_index": 0,
                "end_index": 0,
                "start": locations[0],
                "end": locations[0],
            }
        )

    # matrices: реальная матрица (если передана) или Евклидова * scale -> int
    n = len(locations)
    dist: List[List[int]] = [[0] * n for _ in range(n)]
    if duration_matrix is not None:
        for i in range(n):
            nid_i = node_ids_sorted[i]
            for j in range(n):
                nid_j = node_ids_sorted[j]
                dist[i][j] = int(round(float(duration_matrix[nid_i, nid_j])))
    else:
        for i in range(n):
            xi, yi = locations[i]
            for j in range(n):
                xj, yj = locations[j]
                d = math.hypot(xi - xj, yi - yj)
                dist[i][j] = int(round(d * scale))

    out = {
        "_meta": {
            "instance": instance_name,
            "scale": scale,
            "note": "Standalone input with real duration matrix." if duration_matrix is not None else "Standalone input with Euclidean matrices (durations=distances).",
            "location_order": "0 then ascending node ids",
        },
        "vehicles": vehicles_list,
        "shipments": shipments,
        "matrices": {
            "car": {
                "durations": dist,
                "distances": dist,
            }
        },
    }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", required=True, help="Path to Li&Lim instance file, e.g. data/li_lim/pdp_400/lc101.txt")
    ap.add_argument("--name", required=False, help="Instance name for printing, e.g. lc101")
    ap.add_argument("--out", required=True, help="Output JSON path, e.g. out/pdp_400/lc101.vroom.json")
    ap.add_argument("--scale", type=int, default=1, help="Scale factor, default 1 (also scales TW/service)")
    ap.add_argument("--matrix", required=False, default=None, help="Path to .npy duration matrix (shape N x N, indexed by node_id)")
    args = ap.parse_args()

    in_path = Path(args.instance)
    name = args.name or in_path.stem
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    duration_matrix = np.load(args.matrix) if args.matrix else None

    vehicles, capacity, nodes = parse_li_lim_pdptw(in_path)
    payload = build_standalone_vroom_json(name, vehicles, capacity, nodes, scale=args.scale, duration_matrix=duration_matrix)

    out_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(f"OK: wrote {out_path}")
    print(f"Vehicles: {vehicles}, capacity: {capacity}, shipments: {len(payload['shipments'])}, scale: {args.scale}")


if __name__ == "__main__":
    main()
