import json
import subprocess
import sys
import uuid
from pathlib import Path
from typing import List, Tuple, Dict, Any


def run_cmd(cmd: list[str], cwd: Path | None = None) -> None:
    p = subprocess.run(cmd, cwd=str(cwd) if cwd else None, capture_output=True, text=True)
    if p.stdout:
        print(p.stdout)
    if p.stderr:
        print(p.stderr)
    p.check_returncode()


def build_init_routes_from_inner(inner_routes) -> list[list[int]]:
    """
    inner_routes: List[List[InnerNode]]
    -> list[list[int]] в node-id, с депо по краям: [0, ..., 0]
    """
    init_routes: list[list[int]] = []
    for route in inner_routes:
        if not route:
            init_routes.append([])
            continue
        ids = [0] + [int(inner.routing_node.id) for inner in route] + [0]
        init_routes.append(ids)
    return init_routes


def li_lim_to_vroom_input(
    vroom_scripts_root: Path,
    instance_path: Path,
    out_vroom_json: Path,
    scale: int = 1,
    matrix_npy: Path | None = None,
) -> None:
    conv = vroom_scripts_root / "scripts" / "li_lim_to_vroom_standalone.py"
    if not conv.exists():
        raise FileNotFoundError(f"Не найден конвертер: {conv}")

    cmd = [
        sys.executable,
        str(conv),
        "--instance", str(instance_path),
        "--name", instance_path.stem,
        "--out", str(out_vroom_json),
        "--scale", str(scale),
    ]
    if matrix_npy is not None:
        cmd += ["--matrix", str(matrix_npy)]

    run_cmd(cmd, cwd=vroom_scripts_root)


def inject_steps_from_node_routes(
    vroom_in_path: Path,
    node_routes: list[list[int]],
    vroom_out_path: Path,
) -> None:
    """
    Правильный warm start для VROOM:
    - в steps для pickup/delivery нужно указывать ID соответствующей pickup/delivery ЗАДАЧИ (job id),
      а не shipment id.

    Мы берем shipments из vroom_in и строим множества:
      pickup_job_ids = { shipment.pickup.id }
      delivery_job_ids = { shipment.delivery.id }

    Затем по вашему node_routes (0 -> ... -> 0) добавляем:
      if node_id in pickup_job_ids:   {"type":"pickup","id": node_id}
      if node_id in delivery_job_ids: {"type":"delivery","id": node_id}
    """
    data = json.loads(vroom_in_path.read_text(encoding="utf-8"))
    vehicles = data.get("vehicles", [])
    shipments = data.get("shipments", [])

    if not vehicles:
        raise ValueError("VROOM input: отсутствуют vehicles")
    if not shipments:
        raise ValueError("VROOM input: отсутствуют shipments (ожидаем PDPTW через shipments)")

    pickup_job_ids = set()
    delivery_job_ids = set()

    for sh in shipments:
        # В vroom input pickup/delivery — это job-объекты со своим "id"
        pickup_job_ids.add(int(sh["pickup"]["id"]))
        delivery_job_ids.add(int(sh["delivery"]["id"]))

    n = min(len(vehicles), len(node_routes))
    for i in range(n):
        route = node_routes[i]
        if not route or len(route) <= 2:
            vehicles[i].pop("steps", None)
            continue

        steps = []
        for node_id in route:
            node_id = int(node_id)
            if node_id == 0:
                continue

            if node_id in pickup_job_ids:
                steps.append({"type": "pickup", "id": node_id})
            elif node_id in delivery_job_ids:
                steps.append({"type": "delivery", "id": node_id})
            else:
                # Узел не является ни pickup.id, ни delivery.id в VROOM input — пропускаем
                continue

        vehicles[i]["steps"] = steps

    data["vehicles"] = vehicles
    vroom_out_path.parent.mkdir(parents=True, exist_ok=True)
    vroom_out_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def run_vroom_in_docker(
    project_root: Path,
    vroom_input: Path,
    vroom_output: Path,
    docker_image: str,
    threads: int = 4,
    exploration: int = 5,
) -> None:
    """
    Запуск VROOM через Docker. Монтируем project_root в /work,
    поэтому vroom_input и vroom_output должны лежать внутри project_root.
    """
    project_root = project_root.resolve()
    vroom_input = vroom_input.resolve()
    vroom_output = vroom_output.resolve()
    vroom_output.parent.mkdir(parents=True, exist_ok=True)

    in_rel = vroom_input.relative_to(project_root).as_posix()
    out_rel = vroom_output.relative_to(project_root).as_posix()

    mount_arg = f"{str(project_root)}:/work"

    cmd = [
        "docker", "run", "--rm",
        "-v", mount_arg,
        "--entrypoint", "vroom",
        docker_image,
        "-i", f"/work/{in_rel}",
        "-o", f"/work/{out_rel}",
        "-t", str(threads),
        "-x", str(exploration),
    ]
    run_cmd(cmd)


def parse_vroom_solution_to_node_routes(
    vroom_input_warm: Path,
    vroom_solution: Path,
) -> Tuple[list[tuple[int, ...]], list[dict]]:
    """
    После правки warm start мы используем job id в steps:
      step.id == pickup.id / delivery.id (job id),
    поэтому для восстановления маршрута в node-id достаточно брать step.id напрямую.

    Возвращаем:
      routes_out: list[tuple[int,...]] в формате (0 -> ... -> 0)
      unassigned: list[dict]
    """
    sol = json.loads(vroom_solution.read_text(encoding="utf-8"))

    routes_out: list[tuple[int, ...]] = []
    for r in sol.get("routes", []):
        seq: list[int] = [0]
        for step in r.get("steps", []):
            t = step.get("type")
            if t in ("pickup", "delivery"):
                # step["id"] теперь является job id, и он же node id из инстанса
                seq.append(int(step["id"]))
        seq.append(0)
        routes_out.append(tuple(seq))

    return routes_out, sol.get("unassigned", [])


def write_result_txt(
    out_txt: Path,
    instance_name: str,
    routes_ids: list[tuple[int, ...]],
    total: float,
) -> None:
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    with out_txt.open("w", encoding="utf-8") as f:
        f.write(f"Инстанс: {instance_name}\n\n")
        for r in routes_ids:
            f.write("маршрут (" + " -> ".join(map(str, r)) + ")\n")
        f.write(f"\nСуммарная протяженность всего пути: {total:.2f}\n")
        f.write(f"Количество использованных ТС: {len(routes_ids)}\n")


def solve_vroom_warmstart(
    *,
    project_root: Path,
    vroom_scripts_root: Path,
    docker_image: str,
    instance_path: Path,
    init_routes: list[list[int]],
    tmp_dir: Path,
    out_txt: Path,
    route_distance_fn,
    threads: int = 4,
    exploration: int = 5,
    scale: int = 1,
    matrix_npy: Path | None = None,
) -> Dict[str, Any]:
    """
    Единая обертка:
      Li&Lim -> vroom.json -> inject steps -> docker vroom -> parse -> compute distances -> write txt
    """
    run_id = uuid.uuid4().hex[:8]
    name = instance_path.stem

    vroom_in = tmp_dir / f"{name}.{run_id}.vroom.json"
    vroom_warm = tmp_dir / f"{name}.{run_id}.vroom.warm.json"
    vroom_sol = tmp_dir / f"{name}.{run_id}.solution.json"

    # 1) собрать vroom input
    li_lim_to_vroom_input(vroom_scripts_root, instance_path, vroom_in, scale=scale, matrix_npy=matrix_npy)

    # 2) warm start steps
    inject_steps_from_node_routes(vroom_in, init_routes, vroom_warm)

    # 3) docker vroom
    run_vroom_in_docker(project_root, vroom_warm, vroom_sol, docker_image, threads=threads, exploration=exploration)

    # 4) parse routes (node-id)
    routes_ids, unassigned = parse_vroom_solution_to_node_routes(vroom_warm, vroom_sol)

    # 5) distances
    route_distances = [route_distance_fn(r) for r in routes_ids]
    total = float(sum(route_distances))

    # 6) write txt
    write_result_txt(out_txt, name, routes_ids, total)

    return {
        "instance": name,
        "total": total,
        "routes": routes_ids,
        "route_distances": route_distances,
        "unassigned": unassigned,
        "out_txt": str(out_txt),
        "vroom_input": str(vroom_warm),
        "vroom_solution": str(vroom_sol),
    }
