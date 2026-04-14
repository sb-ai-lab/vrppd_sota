"""
Для каждого инстанса из clust_cond_1000_v_2 строит PDP_map.html:
  — Кластеризация по condition graph (Leiden на графе PDP-пар),
    а НЕ по географическим кластерам.
  — Стрелочки pickup → delivery, раскрашенные по кластеру из condition graph.
  — Формат карты как preview_clusters_map.html (folium + Leaflet).
"""

import json
import pickle
from pathlib import Path

import folium
import igraph as ig
import leidenalg as la
import networkx as nx
import pandas as pd

BASE = Path(__file__).parent
#INSTANCES_DIR = BASE / "clust_cond_1000_v_2"
INSTANCES_DIR = Path(r'C:\Users\Андрей\Desktop\create_bench\clust_cond_1000_v_4')
CLUSTER_COLORS = [
    "#e6194b",  # red
    "#3cb44b",  # green
    "#4363d8",  # blue
    "#f58231",  # orange
    "#911eb4",  # purple
    "#42d4f4",  # cyan
    "#f032e6",  # magenta
    "#bfef45",  # lime
    "#fabed4",  # pink
    "#469990",  # teal
    "#dcbeff",  # lavender
    "#9A6324",  # brown
    "#800000",  # maroon
    "#aaffc3",  # mint
    "#808000",  # olive
    "#000075",  # navy
]


def cluster_condition_graph(cg: nx.DiGraph) -> dict[int, int]:
    """
    Кластеризуем condition graph (Leiden / Modularity).
    Узлы графа — pickup node IDs, каждый представляет PDP-пару.
    Веса рёбер = weight (предсказанный вес совместимости).
    Возвращает {pickup_node_id: cluster_id}.
    """
    ug = cg.to_undirected()
    G_ig = ig.Graph.from_networkx(ug)

    weights = G_ig.es["weight"] if "weight" in G_ig.es.attributes() else None
    partition = la.find_partition(
        G_ig,
        partition_type=la.ModularityVertexPartition,
        weights=weights,
    )

    node2cluster = {}
    for cl_id, community in enumerate(partition):
        for v_idx in community:
            nx_name = G_ig.vs[v_idx]["_nx_name"]
            node2cluster[nx_name] = cl_id

    return node2cluster


def build_pdp_map(instance_dir: Path) -> Path:
    node_table = pd.read_csv(instance_dir / "node_table.csv")
    meta = json.loads((instance_dir / "meta.json").read_text(encoding="utf-8"))

    city = meta["city"]
    profile_name = meta["profile"]["name"]
    instance_id = meta["instance_id"]
    center = meta["city_center"]
    n_geo_clusters = meta["profile"]["n_clusters"]

    # Загружаем condition graph с предсказанными весами
    cg_path = instance_dir / "condition_graph_pred_new.pkl"
    if not cg_path.exists():
        cg_path = instance_dir / "condition_graph_pred.pkl"
    if not cg_path.exists():
        cg_path = instance_dir / "condition_graph.pkl"

    with open(cg_path, "rb") as f:
        cg = pickle.load(f)

    # Кластеризуем по condition graph (Modularity — сам находит оптимальное число)
    node2cluster = cluster_condition_graph(cg)
    
    # pickup -> delivery mapping
    pickups = node_table[node_table["role_pd"] == "pickup"].copy()
    deliveries = node_table[node_table["role_pd"] == "delivery"].copy()
    delivery_by_id = deliveries.set_index("id")

    # Назначаем routing-кластер пикапам
    pickups["routing_cluster"] = pickups["id"].map(node2cluster).fillna(-1).astype(int)

    m = folium.Map(location=center, zoom_start=12, tiles="cartodbpositron")

    # Info box
    used_clusters = sorted(pickups["routing_cluster"].unique())
    used_clusters = [c for c in used_clusters if c >= 0]
    n_routing_clusters = len(used_clusters)

    info_html = (
        f'<div style="position:fixed;top:10px;left:60px;z-index:1000;'
        f"background:rgba(255,255,255,0.92);padding:9px 14px;border-radius:7px;"
        f'border:1px solid #999;font-size:12px;font-family:sans-serif;max-width:420px">'
        f"<b>Instance {instance_id:02d}</b> | {city}<br>"
        f"<b>Profile:</b> {profile_name}<br>"
        f"<b>Geo clusters:</b> {n_geo_clusters} | "
        f"<b>Routing clusters (Leiden):</b> {n_routing_clusters}<br>"
        f"<b>Pairs:</b> {len(pickups)}<br>"
        f"Arrows: pickup &#8594; delivery, colored by <u>routing</u> cluster"
        f"</div>"
    )
    m.get_root().html.add_child(folium.Element(info_html))
    
    # Legend
    legend_items = ""
    for cl in used_clusters:
        color = CLUSTER_COLORS[cl % len(CLUSTER_COLORS)]
        legend_items += (
            f'<li><span style="background:{color};width:12px;height:12px;'
            f'display:inline-block;margin-right:6px;border-radius:50%;"></span>'
            f"Routing cluster {cl}</li>"
        )
    legend_html = (
        f'<div style="position:fixed;bottom:30px;right:20px;z-index:1000;'
        f"background:rgba(255,255,255,0.92);padding:9px 14px;border-radius:7px;"
        f'border:1px solid #999;font-size:11px;font-family:sans-serif">'
        f"<b>Routing Clusters</b>"
        f"<ul style='list-style:none;padding:0;margin:4px 0 0 0'>"
        f"{legend_items}</ul></div>"
    )
    m.get_root().html.add_child(folium.Element(legend_html))

    # Draw arrows
    for _, row in pickups.iterrows():
        p_id = row["id"]
        d_id = int(row["delivery_ref"])
        cluster = int(row["routing_cluster"])
        geo_cl = int(row["cluster_id"])
        color = CLUSTER_COLORS[cluster % len(CLUSTER_COLORS)] if cluster >= 0 else "#999999"

        p_lat, p_lon = row["lat"], row["lon"]

        if d_id not in delivery_by_id.index:
            continue
        d_row = delivery_by_id.loc[d_id]
        d_lat, d_lon = d_row["lat"], d_row["lon"]

        # Pickup marker
        folium.CircleMarker(
            location=[p_lat, p_lon],
            radius=4,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.9,
            weight=1,
            tooltip=f"P{p_id} route_cl={cluster} geo_cl={geo_cl}",
            popup=(
                f"<b>Pickup</b> id={p_id}<br>"
                f"-> delivery={d_id}<br>"
                f"<b>Routing cluster:</b> {cluster}<br>"
                f"Geo cluster: {geo_cl}"
            ),
        ).add_to(m)

        # Delivery marker
        folium.CircleMarker(
            location=[d_lat, d_lon],
            radius=3,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.5,
            weight=1,
            tooltip=f"D{d_id} route_cl={cluster} geo_cl={geo_cl}",
            popup=(
                f"<b>Delivery</b> id={d_id}<br>"
                f"<- pickup={p_id}<br>"
                f"<b>Routing cluster:</b> {cluster}<br>"
                f"Geo cluster: {geo_cl}"
            ),
        ).add_to(m)

        # Arrow line pickup -> delivery
        folium.PolyLine(
            locations=[[p_lat, p_lon], [d_lat, d_lon]],
            color=color,
            weight=1.5,
            opacity=0.6,
        ).add_to(m)

    # Depot marker
    depot = node_table[node_table["role_pd"] == "depot"].iloc[0]
    folium.Marker(
        location=[depot["lat"], depot["lon"]],
        tooltip="DEPOT",
        icon=folium.Icon(color="black", icon="home", prefix="fa"),
    ).add_to(m)

    out_path = instance_dir / "PDP_map.html"
    m.save(str(out_path))
    return out_path


if __name__ == "__main__":
    instance_dirs = sorted(
        [d for d in INSTANCES_DIR.iterdir() if d.is_dir() and d.name.startswith("instance_")]
    )
    print(f"Found {len(instance_dirs)} instances")

    for i, d in enumerate(instance_dirs, 1):
        out = build_pdp_map(d)
        if i % 10 == 0 or i == len(instance_dirs):
            print(f"[{i}/{len(instance_dirs)}] {out.name} -> {d.name}")

    print("Done!")
