"""
generate_benchmark.py
=====================
Запуск: python generate_benchmark.py

Генерирует PDPTW-инстанции: 10 городов x 3 профиля = 30 инстансов.

Профили v3: нацелены на создание разреженных condition graphs (density 0.15-0.35),
аналогичных Li&Lim 1000, где кластеризация по condition graph даёт
преимущество решателю VROOM (warm-start vs cold).

Каждый профиль тестирует отдельную гипотезу:
  0 rush_hour_tight      — жёсткие TW (30-60 мин), нормальная география
  1 cross_cluster        — 75% межкластерных пар, умеренные TW
  2 tight_cap_narrow     — малая вместимость (8) + узкие TW

Файлы каждой инстанции (instance_XX_<city>_<profile>/):
  instance.txt              Li&Lim-like PDPTW
  distances_m.npy           1001x1001 float32 — дорожные расстояния (метры)
  durations_s.npy           1001x1001 int32   — времена проезда (секунды)
  node_table.csv            полная таблица узлов
  preview_clusters_map.html интерактивная карта (открыть в браузере)
  meta.json                 параметры + sanity-отчёт
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import osmnx as ox
import pandas as pd
from pyproj import Transformer
from scipy.spatial import KDTree
from sklearn.cluster import KMeans

try:
    import folium
    HAS_FOLIUM = True
except ImportError:
    HAS_FOLIUM = False
    print("[WARN] folium не установлен. pip install folium")


# ================================================================
# ГОРОДА
# ================================================================
# MAIN_CITIES — крупные города для одногородских инстансов (pool ≥ 1000).
# SATELLITE_CITIES — города-спутники, используются ТОЛЬКО в мультигородских
#   группах (нужно ~250-333 узла на город, не 1000).
# CITIES = MAIN_CITIES + SATELLITE_CITIES — полный список для загрузки кэша.

MAIN_CITIES: list[dict] = [
    {"name": "moscow",           "center": (55.7558, 37.6173), "dist_m": 18_000},
    {"name": "saint_petersburg", "center": (59.9343, 30.3351), "dist_m": 18_000},
    {"name": "novosibirsk",      "center": (54.9885, 82.9207), "dist_m": 18_000},
    {"name": "ekaterinburg",     "center": (56.8389, 60.6057), "dist_m": 18_000},
    {"name": "kazan",            "center": (55.7887, 49.1221), "dist_m": 18_000},
    {"name": "nizhny_novgorod",  "center": (56.3269, 44.0059), "dist_m": 18_000},
    {"name": "rostov_on_don",    "center": (47.2357, 39.7015), "dist_m": 18_000},
    {"name": "ufa",              "center": (54.7388, 55.9721), "dist_m": 18_000},
    {"name": "krasnoyarsk",      "center": (56.0153, 92.8932), "dist_m": 18_000},
    {"name": "volgograd",        "center": (48.7080, 44.5133), "dist_m": 18_000},
]

SATELLITE_CITIES: list[dict] = [
    {"name": "tula",             "center": (54.1961, 37.6182), "dist_m": 12_000},
    {"name": "vladimir",         "center": (56.1294, 40.4066), "dist_m": 12_000},
    {"name": "ryazan",           "center": (54.6269, 39.6916), "dist_m": 12_000},
    {"name": "cheboksary",       "center": (56.1322, 47.2519), "dist_m": 12_000},
    {"name": "chelyabinsk",      "center": (55.1644, 61.4368), "dist_m": 15_000},
    {"name": "krasnodar",        "center": (45.0355, 38.9753), "dist_m": 15_000},
    {"name": "novorossiysk",     "center": (44.7177, 37.7715), "dist_m": 18_000},
    {"name": "veliky_novgorod",  "center": (58.5228, 31.2698), "dist_m": 18_000},
    {"name": "pskov",            "center": (57.8195, 28.3315), "dist_m": 18_000},
]

CITIES: list[dict] = MAIN_CITIES + SATELLITE_CITIES

# ================================================================
# 5 СТРУКТУРНЫХ ПРОФИЛЕЙ
# Параметры калиброваны по эталону Li&Lim pdp_100:
#   250 пар, 100 машин (ratio 0.40), TW mean ~5ч, capacity 40.
# Для 500 пар ratio ~0.30-0.50 -> 150-250 машин.
# ================================================================
# ── Старые профили v2 (закомментированы) ──────────────────────
# PROFILES_V2 = [
#     {"name": "tight_clustered", "n_clusters": 5, "intra_ratio": 0.95,
#      "n_vehicles": 250, "capacity": 40,
#      "tw": {"shift_bases_s": [8*3600,10*3600,13*3600],
#             "pickup_window_min_s":90*60, "pickup_window_max_s":180*60,
#             "delivery_gap_min_s":5*60, "delivery_gap_max_s":20*60,
#             "delivery_window_min_s":90*60, "delivery_window_max_s":180*60,
#             "jitter_s":30*60},
#      "demand": {"choices":[1,2,3], "probs":[0.50,0.35,0.15]},
#      "service_pickup_s":[180,240,300], "service_delivery_s":[180,240,300,360]},
#     {"name": "standard", "n_clusters": 10, "intra_ratio": 0.85,
#      "n_vehicles": 200, "capacity": 40,
#      "tw": {"shift_bases_s": [8*3600,11*3600,14*3600],
#             "pickup_window_min_s":2*3600, "pickup_window_max_s":4*3600,
#             "delivery_gap_min_s":10*60, "delivery_gap_max_s":30*60,
#             "delivery_window_min_s":3*3600, "delivery_window_max_s":5*3600,
#             "jitter_s":45*60},
#      "demand": {"choices":[1,2,3,4], "probs":[0.45,0.30,0.18,0.07]},
#      "service_pickup_s":[180,240,300,360,420], "service_delivery_s":[180,240,300,360,420,480]},
#     {"name": "dispersed_loose", "n_clusters": 15, "intra_ratio": 0.60,
#      "n_vehicles": 175, "capacity": 60,
#      "tw": {"shift_bases_s": [7*3600,10*3600,13*3600,16*3600],
#             "pickup_window_min_s":3*3600, "pickup_window_max_s":6*3600,
#             "delivery_gap_min_s":5*60, "delivery_gap_max_s":20*60,
#             "delivery_window_min_s":3*3600, "delivery_window_max_s":7*3600,
#             "jitter_s":90*60},
#      "demand": {"choices":[3,4,5,6], "probs":[0.30,0.35,0.25,0.10]},
#      "service_pickup_s":[240,300,360,420], "service_delivery_s":[300,360,420,480,540]},
#     {"name": "many_mixed", "n_clusters": 20, "intra_ratio": 0.50,
#      "n_vehicles": 250, "capacity": 40,
#      "tw": {"shift_bases_s": [8*3600,11*3600,14*3600],
#             "pickup_window_min_s":2*3600, "pickup_window_max_s":5*3600,
#             "delivery_gap_min_s":10*60, "delivery_gap_max_s":40*60,
#             "delivery_window_min_s":2*3600, "delivery_window_max_s":6*3600,
#             "jitter_s":60*60},
#      "demand": {"choices":[1,2,3,4], "probs":[0.40,0.32,0.20,0.08]},
#      "service_pickup_s":[180,240,300], "service_delivery_s":[180,240,300,360]},
#     {"name": "few_heavy", "n_clusters": 7, "intra_ratio": 0.75,
#      "n_vehicles": 150, "capacity": 80,
#      "tw": {"shift_bases_s": [6*3600,10*3600,15*3600],
#             "pickup_window_min_s":3*3600, "pickup_window_max_s":7*3600,
#             "delivery_gap_min_s":5*60, "delivery_gap_max_s":25*60,
#             "delivery_window_min_s":4*3600, "delivery_window_max_s":8*3600,
#             "jitter_s":2*3600},
#      "demand": {"choices":[4,6,8,10], "probs":[0.35,0.35,0.20,0.10]},
#      "service_pickup_s":[300,360,420,480], "service_delivery_s":[360,420,480,540,600]},
# ]

# ── Новые профили v3 ──────────────────────────────────────────
# Каждый профиль тестирует отдельную гипотезу:
#   0 rush_hour_tight  — жёсткие TW, один город
#   1 intercity        — адекватные TW, 3-4 города = кластеры, 75% межгородских
#   2 intercity_tight  — умеренно жёсткие TW + несколько городов (мягче 0 и 1)
#
# multicity=True → генерируется через process_multicity() (несколько городов).
# multicity=False → генерируется через process_city() (один город, как раньше).
PROFILES: list[dict] = [
    {
        # Гипотеза: жёсткие TW → разреженный condition graph.
        # Один город, кластеры внутри, короткие расстояния.
        # 60% заказов в обеденный пик 12-15ч (e-commerce).
        "name":         "rush_hour_tight",
        "multicity":    False,
        "n_clusters":   10,
        "intra_ratio":  0.80,
        "n_vehicles":   250,
        "capacity":     40,
        "tw": {
            "shift_bases_s":         [12*3600, 12*3600, 12*3600, 8*3600, 16*3600],
            "pickup_window_min_s":   30 * 60,        # 30 мин
            "pickup_window_max_s":   60 * 60,         # 1 час
            "delivery_gap_min_s":    5 * 60,
            "delivery_gap_max_s":    15 * 60,
            "delivery_window_min_s": 30 * 60,
            "delivery_window_max_s": 75 * 60,
            "jitter_s":              15 * 60,
        },
        "demand": {"choices": [1, 2, 3], "probs": [0.50, 0.35, 0.15]},
        "service_pickup_s":   [120, 180, 240],
        "service_delivery_s": [180, 240, 300],
    },
    {
        # Гипотеза: большие межгородские расстояния → разреженный граф.
        # 3-4 города = кластеры. 75% пар межгородские.
        # TW адекватные (2-3ч) — проверяем чисто эффект расстояния.
        "name":         "intercity",
        "multicity":    True,
        "n_clusters":   None,       # = число городов в группе
        "intra_ratio":  0.25,       # 75% межгородских пар
        "n_vehicles":   200,
        "capacity":     40,
        "tw": {
            "shift_bases_s":         [6*3600, 9*3600, 12*3600],
            "pickup_window_min_s":   120 * 60,       # 2 часа
            "pickup_window_max_s":   180 * 60,        # 3 часа
            "delivery_gap_min_s":    10 * 60,
            "delivery_gap_max_s":    30 * 60,
            "delivery_window_min_s": 120 * 60,
            "delivery_window_max_s": 240 * 60,
            "jitter_s":              45 * 60,
        },
        "demand": {"choices": [1, 2, 3], "probs": [0.50, 0.35, 0.15]},
        "service_pickup_s":   [180, 240, 300],
        "service_delivery_s": [180, 240, 300],
    },
    {
        # Комбинация: умеренно жёсткие TW + межгородские расстояния.
        # Мягче профиля 0 по TW (45-90 мин vs 30-60 мин).
        # Мягче профиля 1 по inter-city (60% vs 75% межгородских).
        "name":         "intercity_tight",
        "multicity":    True,
        "n_clusters":   None,
        "intra_ratio":  0.40,       # 60% межгородских
        "n_vehicles":   250,
        "capacity":     40,
        "tw": {
            "shift_bases_s":         [7*3600, 10*3600, 13*3600, 16*3600],
            "pickup_window_min_s":   45 * 60,        # 45 мин
            "pickup_window_max_s":   90 * 60,         # 1.5 часа
            "delivery_gap_min_s":    5 * 60,
            "delivery_gap_max_s":    20 * 60,
            "delivery_window_min_s": 45 * 60,
            "delivery_window_max_s": 120 * 60,
            "jitter_s":              20 * 60,
        },
        "demand": {"choices": [1, 2, 3], "probs": [0.50, 0.35, 0.15]},
        "service_pickup_s":   [120, 180, 240],
        "service_delivery_s": [180, 240, 300],
    },
]

# ================================================================
# ГРУППЫ ГОРОДОВ ДЛЯ МЕЖГОРОДСКИХ ИНСТАНСОВ
# ================================================================
# Реальные дорожные расстояния (км) между центрами городов.
# Каждая группа = один мультигородской инстанс.
# Депо — в первом городе группы.
CITY_GROUPS: list[dict] = [
    {
        # 4 города в радиусе ~200 км от Москвы, max попарное ~300 км
        "name": "moscow_area",
        "cities": ["moscow", "tula", "vladimir", "ryazan"],
        "intercity_km": {
            ("moscow", "tula"):      180,
            ("moscow", "vladimir"):  190,
            ("moscow", "ryazan"):    200,
            ("tula", "vladimir"):    300,
            ("tula", "ryazan"):      280,
            ("vladimir", "ryazan"):  250,
        },
    },
    {
        # Поволжье: NN—Чебоксары—Казань по М7
        "name": "volga",
        "cities": ["nizhny_novgorod", "cheboksary", "kazan"],
        "intercity_km": {
            ("nizhny_novgorod", "cheboksary"): 270,
            ("cheboksary", "kazan"):           150,
            ("nizhny_novgorod", "kazan"):      380,
        },
    },
    {
        # Урал: Екб—Челябинск—Уфа
        "name": "ural",
        "cities": ["ekaterinburg", "chelyabinsk", "ufa"],
        "intercity_km": {
            ("ekaterinburg", "chelyabinsk"): 200,
            ("ekaterinburg", "ufa"):         360,
            ("chelyabinsk", "ufa"):          410,
        },
    },
    {
        # Юг России: Ростов—Краснодар—Новороссийск
        "name": "south",
        "cities": ["rostov_on_don", "krasnodar", "novorossiysk"],
        "intercity_km": {
            ("rostov_on_don", "krasnodar"):    270,
            ("rostov_on_don", "novorossiysk"): 380,
            ("krasnodar", "novorossiysk"):     140,
        },
    },
    {
        # Северо-Запад: СПб—Великий Новгород—Псков
        "name": "northwest",
        "cities": ["saint_petersburg", "veliky_novgorod", "pskov"],
        "intercity_km": {
            ("saint_petersburg", "veliky_novgorod"): 190,
            ("saint_petersburg", "pskov"):           290,
            ("veliky_novgorod", "pskov"):             250,
        },
    },
]

INTERCITY_SPEED_KMPH = 70.0   # средняя скорость по трассе (км/ч)

# ================================================================
# ОБЩИЕ ПАРАМЕТРЫ
# ================================================================
OUT_ROOT   = Path("clust_cond_1000_v_4_train")
CACHE_ROOT = Path("clust_cond_1000") / "_city_cache"   # переиспользуем кэш из v1

N_SERVICE_VERTICES = 1000
N_PAIRS            = N_SERVICE_VERTICES // 2   # 500
BASE_SEED          = 2000
HORIZON_S          = 24 * 3600
AVG_SPEED_KMPH     = 25.0

OSM_TAGS = {
    "amenity": True, "shop": True, "office": True,
    "tourism": True, "leisure": True,
}

CLUSTER_COLORS = [
    "red", "blue", "green", "purple", "orange", "darkred",
    "darkblue", "darkgreen", "cadetblue", "pink",
    "beige", "lightblue", "lightgreen", "gray", "darkpurple",
    "lightred", "black", "lightgray", "white", "cadetblue",
]


# ================================================================
# ГРАФ
# ================================================================

def osmnx_setup() -> None:
    ox.settings.use_cache   = True
    ox.settings.log_console = True
    ox.settings.timeout     = 300


def load_or_download_graph(center: tuple, dist_m: int, cache_path: Path):
    if cache_path.exists():
        print(f"  [graph] Кэш: {cache_path.name}")
        return ox.load_graphml(cache_path)
    print(f"  [graph] Загружаю граф center={center}, dist={dist_m} м ...")
    G = ox.graph_from_point(center, dist=dist_m,
                             network_type="drive", simplify=True)
    G = ox.project_graph(G)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    ox.save_graphml(G, cache_path)
    return G


def build_undirected_lcc(G) -> nx.Graph:
    Gu = nx.Graph()
    Gu.graph.update(G.graph)
    for n, data in G.nodes(data=True):
        Gu.add_node(n, **data)
    for u, v, data in G.edges(data=True):
        length = float(data.get("length", 1.0))
        if Gu.has_edge(u, v):
            if length < Gu[u][v]["length"]:
                Gu[u][v]["length"] = length
        else:
            Gu.add_edge(u, v, length=length)
    largest = max(nx.connected_components(Gu), key=len)
    Gc = Gu.subgraph(largest).copy()
    Gc.graph.update(Gu.graph)
    print(f"  [graph] LCC: {len(Gc.nodes):,} узлов, {len(Gc.edges):,} рёбер")
    return Gc


def node_arrays(Gc: nx.Graph):
    ids  = list(Gc.nodes)
    xs   = np.array([float(Gc.nodes[n]["x"]) for n in ids], dtype=np.float64)
    ys   = np.array([float(Gc.nodes[n]["y"]) for n in ids], dtype=np.float64)
    tree = KDTree(np.column_stack([xs, ys]))
    return ids, tree


def nearest_node(x: float, y: float, ids, tree: KDTree):
    _, idx = tree.query([x, y])
    return ids[int(idx)]


def nearest_nodes_batch(xs: np.ndarray, ys: np.ndarray, ids, tree: KDTree):
    _, indices = tree.query(np.column_stack([xs, ys]))
    return [ids[i] for i in indices]


def get_transformers(graph_crs: Any):
    to_g = Transformer.from_crs("EPSG:4326", graph_crs, always_xy=True)
    to_w = Transformer.from_crs(graph_crs, "EPSG:4326", always_xy=True)
    return to_g, to_w


def lonlat_to_xy(graph_crs, lon: float, lat: float) -> tuple[float, float]:
    t, _ = get_transformers(graph_crs)
    x, y = t.transform(lon, lat)
    return float(x), float(y)


def xy_to_lonlat(graph_crs, x: float, y: float) -> tuple[float, float]:
    _, t = get_transformers(graph_crs)
    lon, lat = t.transform(x, y)
    return float(lon), float(lat)


# ================================================================
# ПУЛ КАНДИДАТОВ (без кластеризации — она делается per-instance)
# ================================================================

def geom_to_point(geom):
    if geom is None or geom.is_empty:
        return None
    t = geom.geom_type
    if t == "Point":
        return geom
    if t in ("Polygon", "MultiPolygon"):
        return geom.representative_point()
    try:
        return geom.interpolate(0.5, normalized=True)
    except Exception:
        return geom.centroid


def collect_candidates(center: tuple, dist_m: int,
                        Gc: nx.Graph, graph_crs: Any,
                        ids, tree: KDTree,
                        cache_csv: Path) -> pd.DataFrame:
    """
    OSM -> точки -> snap на LCC -> дедупликация.
    Кластеризация НЕ выполняется здесь — она задаётся профилем инстанции.
    """
    if cache_csv.exists():
        print(f"  [pool] Кэш: {cache_csv.name}")
        df = pd.read_csv(cache_csv)
        print(f"  [pool] {len(df):,} уникальных road-узлов")
        return df

    print(f"  [pool] OSM-запрос center={center}, dist={dist_m} м ...")
    gdf = ox.features_from_point(center, tags=OSM_TAGS, dist=dist_m)
    print(f"  [pool] Сырых объектов: {len(gdf):,}")

    gdf_proj = gdf.to_crs(graph_crs).copy()
    useful   = [c for c in ["amenity", "shop", "office", "tourism", "leisure", "name"]
                if c in gdf_proj.columns]

    pts_x, pts_y, metas = [], [], []
    for _, row in gdf_proj.iterrows():
        pt = geom_to_point(row.geometry)
        if pt is None:
            continue
        pts_x.append(pt.x); pts_y.append(pt.y)
        metas.append({c: row.get(c, None) for c in useful})

    snapped = nearest_nodes_batch(np.array(pts_x), np.array(pts_y), ids, tree)

    rows = []
    for nid, m in zip(snapped, metas):
        nd         = Gc.nodes[nid]
        nx_x, nx_y = float(nd["x"]), float(nd["y"])
        lon, lat   = xy_to_lonlat(graph_crs, nx_x, nx_y)
        rows.append({"road_node_id": nid,
                     "road_x": nx_x, "road_y": nx_y,
                     "lon": lon, "lat": lat, **m})

    pool = (pd.DataFrame(rows)
            .drop_duplicates(subset=["road_node_id"])
            .reset_index(drop=True))
    print(f"  [pool] Уникальных road-узлов: {len(pool):,}")

    cache_csv.parent.mkdir(parents=True, exist_ok=True)
    pool.to_csv(cache_csv, index=False)
    return pool


# ================================================================
# МАТРИЦА РАССТОЯНИЙ
# ================================================================

def compute_distance_matrix(Gc: nx.Graph, road_node_ids: list) -> np.ndarray:
    N      = len(road_node_ids)
    idx_of = {nid: i for i, nid in enumerate(road_node_ids)}
    D      = np.full((N, N), np.inf, dtype=np.float32)

    for i, src in enumerate(road_node_ids):
        lengths = nx.single_source_dijkstra_path_length(Gc, src, weight="length")
        row = D[i]
        for tgt, d in lengths.items():
            j = idx_of.get(tgt)
            if j is not None:
                row[j] = float(d)
        row[i] = 0.0
        if (i + 1) % 100 == 0 or i == N - 1:
            print(f"    Dijkstra: {i+1}/{N}", flush=True)

    inf_cnt = int(np.isinf(D).sum())
    if inf_cnt:
        print(f"  [WARN] {inf_cnt} inf-записей в матрице")
    return D


def load_or_compute_pool_matrix(Gc, depot_node, pool_df, cache_npy, cache_meta):
    all_nodes = [depot_node] + pool_df["road_node_id"].tolist()

    if cache_npy.exists() and cache_meta.exists():
        m = json.loads(cache_meta.read_text())
        if (m.get("n_nodes") == len(all_nodes)
                and m.get("depot_node") == str(depot_node)
                and m.get("pool_size") == len(pool_df)):
            print(f"  [matrix] Кэш: {cache_npy.name}")
            return np.load(cache_npy), all_nodes
        print("  [matrix] Кэш устарел, пересчитываю ...")
    else:
        print(f"  [matrix] Вычисляю {len(all_nodes)}x{len(all_nodes)} матрицу ...")
        print(f"           (depot + {len(pool_df)} pool-узлов, ~10-40 мин, кэшируется)")

    D = compute_distance_matrix(Gc, all_nodes)
    np.save(cache_npy, D)
    cache_meta.write_text(json.dumps({
        "n_nodes":    len(all_nodes),
        "depot_node": str(depot_node),
        "pool_size":  len(pool_df),
        "shape":      list(D.shape),
    }, indent=2), encoding="utf-8")
    print(f"  [matrix] Сохранён: shape={D.shape}")
    return D, all_nodes


# ================================================================
# ГЕНЕРАЦИЯ ИНСТАНЦИИ (параметризованная по профилю)
# ================================================================

def cluster_pool(pool_df: pd.DataFrame, n_clusters: int,
                 seed: int) -> pd.DataFrame:
    """K-Means кластеризация пула с заданным числом кластеров."""
    xy     = pool_df[["road_x", "road_y"]].to_numpy()
    km     = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
    result = pool_df.copy()
    result["cluster_id"] = km.fit_predict(xy)
    return result


def sample_preserving_clusters(clustered_df: pd.DataFrame,
                                n_sample: int, seed: int) -> pd.DataFrame:
    """Stratified sampling по кластерам (Largest Remainder Method)."""
    if len(clustered_df) < n_sample:
        raise RuntimeError(f"Пул {len(clustered_df)} < нужно {n_sample}")

    rng    = np.random.default_rng(seed)
    counts = clustered_df["cluster_id"].value_counts().sort_index()
    total  = len(clustered_df)

    raw_q = {cid: n_sample * cnt / total for cid, cnt in counts.items()}
    q     = {cid: min(int(math.floor(v)), int(counts[cid]))
             for cid, v in raw_q.items()}

    remainder = n_sample - sum(q.values())
    eligible  = sorted(
        [(cid, raw_q[cid] - q[cid]) for cid in q
         if q[cid] < int(counts[cid])],
        key=lambda x: x[1], reverse=True
    )
    for i in range(remainder):
        cid = eligible[i % max(len(eligible), 1)][0]
        if q[cid] < int(counts[cid]):
            q[cid] += 1

    parts = []
    for cid, need in q.items():
        cdf = clustered_df[clustered_df["cluster_id"] == cid]
        idx = rng.choice(cdf.index.to_numpy(), size=need, replace=False)
        parts.append(cdf.loc[idx])

    sampled = (pd.concat(parts)
               .sample(frac=1.0, random_state=int(seed % (2**31)))
               .reset_index(drop=True))
    sampled["service_vertex_id"] = np.arange(1, len(sampled) + 1)
    return sampled


def build_pairs(sampled: pd.DataFrame,
                intra_ratio: float, seed: int) -> pd.DataFrame:
    """N/2 пар pickup-delivery; доля внутрикластерных ~ intra_ratio."""
    rng         = np.random.default_rng(seed)
    cluster_map = dict(zip(sampled["service_vertex_id"], sampled["cluster_id"]))

    cluster_to_ids: dict[int, list[int]] = {}
    for cid, part in sampled.groupby("cluster_id"):
        ids = part["service_vertex_id"].tolist()
        rng.shuffle(ids)
        cluster_to_ids[int(cid)] = ids

    pairs: list[tuple[int, int]] = []
    leftovers: list[int] = []

    for ids in cluster_to_ids.values():
        while len(ids) >= 2:
            pairs.append((ids.pop(), ids.pop()))
        if ids:
            leftovers.append(ids.pop())

    rng.shuffle(leftovers)
    while len(leftovers) >= 2:
        pairs.append((leftovers.pop(), leftovers.pop()))

    def is_intra(p):
        return cluster_map[p[0]] == cluster_map[p[1]]

    if intra_ratio < 0.999:
        current = sum(is_intra(p) for p in pairs) / max(len(pairs), 1)
        if current > intra_ratio:
            n_break = int(round((current - intra_ratio) * len(pairs)))
            if n_break > 0:
                intra_idx = [i for i, p in enumerate(pairs) if is_intra(p)]
                rng.shuffle(intra_idx)
                intra_idx = intra_idx[:n_break]
                pool_v = [v for i in intra_idx for v in pairs[i]]
                rng.shuffle(pool_v)
                new_pairs = []
                for i in range(0, len(pool_v) - 1, 2):
                    a, b = pool_v[i], pool_v[i + 1]
                    if cluster_map[a] == cluster_map[b]:
                        for j in range(i + 2, len(pool_v)):
                            if cluster_map[a] != cluster_map[pool_v[j]]:
                                pool_v[i + 1], pool_v[j] = pool_v[j], pool_v[i + 1]
                                b = pool_v[i + 1]
                                break
                    new_pairs.append((a, b))
                for k, idx in enumerate(intra_idx):
                    if k < len(new_pairs):
                        pairs[idx] = new_pairs[k]

    rows = []
    for pid, (a, b) in enumerate(pairs, start=1):
        pu, de = (a, b) if a < b else (b, a)
        rows.append({"pair_id": pid,
                     "pickup_vertex_id": int(pu),
                     "delivery_vertex_id": int(de)})
    return pd.DataFrame(rows)


def dist_to_dur(dist_m: np.ndarray, speed_kmph: float) -> np.ndarray:
    speed_mps = speed_kmph * 1000.0 / 3600.0
    dur = np.rint(dist_m / speed_mps).astype(np.int32)
    dur[(dist_m > 0) & (dur == 0)] = 1
    dur[~np.isfinite(dist_m)] = 10**8
    return dur


def build_integer_xy(vertices: pd.DataFrame) -> pd.DataFrame:
    out   = vertices.copy()
    min_x = float(out["road_x"].min())
    min_y = float(out["road_y"].min())
    out["ll_x"] = np.rint(out["road_x"] - min_x).astype(int)
    out["ll_y"] = np.rint(out["road_y"] - min_y).astype(int)
    return out


def generate_node_table(vertices: pd.DataFrame,
                         pairs_df: pd.DataFrame,
                         dur_s: np.ndarray,
                         profile: dict,
                         seed: int,
                         horizon_s: int = HORIZON_S) -> pd.DataFrame:
    """
    Генерирует TW и спрос согласно профилю инстанции.
    Все параметры берутся из profile["tw"] и profile["demand"].
    """
    rng        = np.random.default_rng(seed)
    tw         = profile["tw"]
    dem        = profile["demand"]
    cluster_of = dict(zip(vertices["service_vertex_id"], vertices["cluster_id"]))

    rows = []
    dep  = vertices.loc[vertices["service_vertex_id"] == 0].iloc[0]
    rows.append({
        "id": 0,
        "x": int(dep["ll_x"]), "y": int(dep["ll_y"]),
        "demand": 0, "ready": 0, "due": horizon_s, "service": 0,
        "pickup_ref": 0, "delivery_ref": 0,
        "cluster_id": -1,
        "road_node_id": dep["road_node_id"],
        "lat": dep["lat"], "lon": dep["lon"],
        "role_pd": "depot",
    })

    used: set[int] = set()
    for _, pr in pairs_df.iterrows():
        p = int(pr["pickup_vertex_id"])
        d = int(pr["delivery_vertex_id"])
        if p in used or d in used:
            raise RuntimeError(f"Вершина использована повторно: ({p},{d})")
        used.add(p); used.add(d)

        cid       = int(cluster_of[p])
        demand    = int(rng.choice(dem["choices"], p=dem["probs"]))
        service_p = int(rng.choice(profile["service_pickup_s"]))
        service_d = int(rng.choice(profile["service_delivery_s"]))

        shift_bases = tw["shift_bases_s"]
        shift       = shift_bases[cid % len(shift_bases)]
        pw          = int(rng.integers(tw["pickup_window_min_s"],
                                       tw["pickup_window_max_s"] + 1))
        gap         = int(rng.integers(tw["delivery_gap_min_s"],
                                       tw["delivery_gap_max_s"] + 1))
        dw          = int(rng.integers(tw["delivery_window_min_s"],
                                       tw["delivery_window_max_s"] + 1))
        jitter      = int(rng.integers(-tw["jitter_s"], tw["jitter_s"] + 1))

        t_pd    = int(dur_s[p, d])
        p_ready = max(0, shift + jitter)
        p_due   = min(horizon_s, p_ready + pw)
        d_ready = p_ready + service_p + t_pd + gap
        d_due   = min(horizon_s, p_due + service_p + t_pd + gap + dw)

        if d_ready >= horizon_s:
            d_ready = horizon_s - 3600
        if d_due <= d_ready:
            d_due = min(horizon_s, d_ready + max(dw, service_d + 1800))

        p_row = vertices.loc[vertices["service_vertex_id"] == p].iloc[0]
        d_row = vertices.loc[vertices["service_vertex_id"] == d].iloc[0]

        for vid, vrow, dem_val, ready, due, srv, pref, dref, role in [
            (p, p_row, demand,   p_ready, p_due, service_p, 0, d, "pickup"),
            (d, d_row, -demand,  d_ready, d_due, service_d, p, 0, "delivery"),
        ]:
            rows.append({
                "id": vid,
                "x": int(vrow["ll_x"]), "y": int(vrow["ll_y"]),
                "demand": dem_val, "ready": ready, "due": due, "service": srv,
                "pickup_ref": pref, "delivery_ref": dref,
                "cluster_id": int(vrow["cluster_id"]),
                "road_node_id": vrow["road_node_id"],
                "lat": vrow["lat"], "lon": vrow["lon"],
                "role_pd": role,
            })

    node_df = pd.DataFrame(rows).sort_values("id").reset_index(drop=True)
    assert len(node_df) == len(vertices), \
        f"Ожидали {len(vertices)}, получили {len(node_df)}"
    return node_df


def write_lilim_txt(node_df: pd.DataFrame, out_path: Path,
                    n_vehicles: int, capacity: int) -> None:
    with out_path.open("w", encoding="utf-8") as f:
        f.write(f"{n_vehicles}\t{capacity}\t{HORIZON_S}\n")
        for _, row in node_df.iterrows():
            f.write(
                f"{int(row['id'])}\t"
                f"{int(row['x'])}\t{int(row['y'])}\t"
                f"{int(row['demand'])}\t"
                f"{int(row['ready'])}\t{int(row['due'])}\t"
                f"{int(row['service'])}\t"
                f"{int(row['pickup_ref'])}\t{int(row['delivery_ref'])}\n"
            )


def sanity_check(node_df, pairs_df, dur_s) -> dict:
    id_to = {int(r["id"]): r for _, r in node_df.iterrows()}
    ok, errors = 0, []
    for _, pr in pairs_df.iterrows():
        p, d = int(pr["pickup_vertex_id"]), int(pr["delivery_vertex_id"])
        rp, rd = id_to[p], id_to[d]
        if rp["demand"] <= 0 or rd["demand"] >= 0:
            errors.append(f"demand-sign ({p},{d})")
        if rp["delivery_ref"] != d or rd["pickup_ref"] != p:
            errors.append(f"ref-mismatch ({p},{d})")
        if int(rp["ready"]) + int(rp["service"]) + int(dur_s[p, d]) <= int(rd["due"]):
            ok += 1
        else:
            errors.append(f"time-infeasible ({p},{d})")
    return {"n_pairs": len(pairs_df), "n_feasible": ok,
            "n_errors": len(errors), "sample_errors": errors[:5]}


# ================================================================
# МУЛЬТИГОРОДСКАЯ ГЕНЕРАЦИЯ
# ================================================================

def get_intercity_dist_m(group: dict, city_a: str, city_b: str) -> float:
    """Дорожное расстояние между городами (метры). Симметричная таблица."""
    if city_a == city_b:
        return 0.0
    key = (city_a, city_b)
    rev = (city_b, city_a)
    km = group["intercity_km"].get(key) or group["intercity_km"].get(rev)
    if km is None:
        raise KeyError(f"Нет межгородского расстояния для {key}")
    return float(km) * 1000.0


def build_multicity_matrix(
    city_names: list[str],
    city_pools: dict[str, pd.DataFrame],
    city_D_fulls: dict[str, np.ndarray],
    sampled_per_city: dict[str, pd.DataFrame],
    depot_city: str,
    group: dict,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """
    Собирает единую матрицу расстояний 1001x1001 из нескольких городов.

    Индексация: 0 = depot (в depot_city), далее service_vertex_id 1..1000.
    Intra-city расстояния — из кэшированных Dijkstra-матриц.
    Inter-city: dist(A,depot_X) + road_dist(X,Y) + dist(depot_Y,B).

    Возвращает: (distances_m, durations_s, mat_order).
    """
    n_total = 1 + N_SERVICE_VERTICES  # 1001

    # Маппинг service_vertex_id -> (city_name, pool_idx в D_full)
    # D_full[city] индексация: 0=depot, 1..len(pool)=pool rows
    sv_to_city: dict[int, str] = {}
    sv_to_pool_idx: dict[int, int] = {}

    for cname, sdf in sampled_per_city.items():
        pool_df = city_pools[cname]
        pool_to_mat = {nid: i + 1
                       for i, nid in enumerate(pool_df["road_node_id"].tolist())}
        for _, row in sdf.iterrows():
            sv_id = int(row["service_vertex_id"])
            sv_to_city[sv_id] = cname
            sv_to_pool_idx[sv_id] = pool_to_mat[row["road_node_id"]]

    D = np.full((n_total, n_total), np.inf, dtype=np.float32)
    D[0, 0] = 0.0

    # Depot (index 0) — в depot_city
    D_depot = city_D_fulls[depot_city]
    for sv_id in range(1, n_total):
        cname = sv_to_city[sv_id]
        pidx = sv_to_pool_idx[sv_id]
        if cname == depot_city:
            # Внутри города депо
            D[0, sv_id] = D_depot[0, pidx]
            D[sv_id, 0] = D_depot[pidx, 0]
        else:
            # Межгород: depot → depot_city_center + intercity + city_center → node
            ic_m = get_intercity_dist_m(group, depot_city, cname)
            D_other = city_D_fulls[cname]
            D[0, sv_id] = D_depot[0, 0] + ic_m + D_other[0, pidx]   # depot[0,0]=0
            D[sv_id, 0] = D_other[pidx, 0] + ic_m + D_depot[0, 0]

    # Пары service_vertex
    for i in range(1, n_total):
        D[i, i] = 0.0
        ci = sv_to_city[i]
        pi = sv_to_pool_idx[i]
        for j in range(i + 1, n_total):
            cj = sv_to_city[j]
            pj = sv_to_pool_idx[j]
            if ci == cj:
                # Внутри одного города
                d_ij = city_D_fulls[ci][pi, pj]
            else:
                # Межгород: node_i → depot_ci + intercity + depot_cj → node_j
                ic_m = get_intercity_dist_m(group, ci, cj)
                d_ij = (city_D_fulls[ci][pi, 0] + ic_m +
                        city_D_fulls[cj][0, pj])
            D[i, j] = d_ij
            D[j, i] = d_ij

    dur_s = dist_to_dur(D, AVG_SPEED_KMPH)

    # Для межгородских пар пересчитываем длительность с трассовой скоростью
    for i in range(n_total):
        ci = sv_to_city.get(i, depot_city)
        for j in range(i + 1, n_total):
            cj = sv_to_city.get(j, depot_city)
            if ci != cj:
                ic_m = get_intercity_dist_m(group, ci, cj)
                # Внутригородские участки — 25 км/ч, трасса — 70 км/ч
                d_to_depot_i = city_D_fulls[ci][sv_to_pool_idx.get(i, 0), 0] if i > 0 else 0.0
                d_from_depot_j = city_D_fulls[cj][0, sv_to_pool_idx.get(j, 0)] if j > 0 else 0.0
                intra_dur = dist_to_dur(
                    np.array([d_to_depot_i + d_from_depot_j], dtype=np.float32),
                    AVG_SPEED_KMPH,
                )[0]
                highway_dur = int(round(ic_m / (INTERCITY_SPEED_KMPH * 1000.0 / 3600.0)))
                total_dur = intra_dur + highway_dur
                dur_s[i, j] = total_dur
                dur_s[j, i] = total_dur

    return D, dur_s


def build_multicity_pairs(
    sampled_per_city: dict[str, pd.DataFrame],
    intra_ratio: float,
    seed: int,
) -> pd.DataFrame:
    """
    Строит 500 пар pickup-delivery для мультигородского инстанса.
    cluster_id = индекс города. intra_ratio контролирует долю внутригородских пар.
    """
    # Объединяем все sampled в один DataFrame
    all_parts = []
    for cname, sdf in sampled_per_city.items():
        all_parts.append(sdf)
    combined = pd.concat(all_parts).reset_index(drop=True)

    return build_pairs(
        combined[["service_vertex_id", "cluster_id"]].copy(),
        intra_ratio=intra_ratio,
        seed=seed,
    )


def process_multicity(
    group: dict,
    profile: dict,
    global_idx: int,
    city_cfgs: dict[str, dict],
    city_graphs: dict[str, tuple],    # city -> (Gc, graph_crs, ids, tree)
    city_pools: dict[str, pd.DataFrame],
    city_D_fulls: dict[str, np.ndarray],
    city_depots: dict[str, tuple],    # city -> (depot_node, dep_nd, dep_lon, dep_lat)
) -> None:
    """Генерирует один мультигородской инстанс."""
    seed = BASE_SEED + global_idx
    rng = np.random.default_rng(seed)
    p_name = profile["name"]
    city_names = group["cities"]
    n_cities = len(city_names)
    depot_city = city_names[0]

    inst_dir = OUT_ROOT / f"instance_{global_idx:02d}_{'_'.join(city_names)}_{p_name}"
    inst_dir.mkdir(exist_ok=True)

    print(f"\n  [{global_idx:02d}] {group['name']} / {p_name}  "
          f"cities={city_names} intra={profile['intra_ratio']:.0%} seed={seed}")

    # 1. Сэмплируем ~N/n_cities узлов из каждого города
    nodes_per_city = N_SERVICE_VERTICES // n_cities
    remainder = N_SERVICE_VERTICES - nodes_per_city * n_cities

    sampled_per_city: dict[str, pd.DataFrame] = {}
    sv_offset = 1  # service_vertex_id начинается с 1

    for ci, cname in enumerate(city_names):
        n_sample = nodes_per_city + (1 if ci < remainder else 0)
        pool_df = city_pools[cname]

        # K-Means внутри города — не нужен, город = один кластер
        pool_with_cluster = pool_df.copy()
        pool_with_cluster["cluster_id"] = ci  # город = кластер

        sampled = sample_preserving_clusters(pool_with_cluster, n_sample, seed + ci)
        # Переназначаем service_vertex_id для глобальной нумерации
        sampled["service_vertex_id"] = np.arange(sv_offset, sv_offset + n_sample)
        sampled["cluster_id"] = ci  # город = кластер
        sv_offset += n_sample

        sampled_per_city[cname] = sampled
        print(f"    {cname}: {n_sample} узлов (cluster_id={ci})")

    # 2. Объединяем в один DataFrame с depot
    depot_node, dep_nd, dep_lon, dep_lat = city_depots[depot_city]
    Gc_depot = city_graphs[depot_city][0]
    graph_crs_depot = city_graphs[depot_city][1]

    depot_row = {
        "service_vertex_id": 0, "cluster_id": -1,
        "road_node_id": depot_node,
        "road_x": float(dep_nd["x"]), "road_y": float(dep_nd["y"]),
        "lon": dep_lon, "lat": dep_lat,
    }

    all_sampled = pd.concat(list(sampled_per_city.values()))
    vertices = (pd.concat([pd.DataFrame([depot_row]), all_sampled])
                .sort_values("service_vertex_id")
                .reset_index(drop=True))
    vertices = build_integer_xy(vertices)

    # 3. Матрица расстояний
    dist_m_arr, dur_s_arr = build_multicity_matrix(
        city_names, city_pools, city_D_fulls,
        sampled_per_city, depot_city, group,
    )

    np.save(inst_dir / "distances_m.npy", dist_m_arr.astype(np.float32))
    np.save(inst_dir / "durations_s.npy", dur_s_arr.astype(np.int32))

    # 4. Пары pickup-delivery
    pairs_df = build_multicity_pairs(
        sampled_per_city,
        intra_ratio=profile["intra_ratio"],
        seed=seed,
    )

    # 5. Атрибуты узлов (TW, demand)
    node_df = generate_node_table(
        vertices, pairs_df, dur_s_arr,
        profile=profile, seed=seed,
    )

    # 6. Файлы
    write_lilim_txt(node_df, inst_dir / "instance.txt",
                    n_vehicles=profile["n_vehicles"],
                    capacity=profile["capacity"])
    node_df.to_csv(inst_dir / "node_table.csv", index=False)

    # Карту генерируем с центром depot-города
    generate_preview_map(node_df, group["name"], profile,
                         global_idx, inst_dir / "preview_clusters_map.html")

    # 7. Sanity + meta
    chk = sanity_check(node_df, pairs_df, dur_s_arr)
    cl = dict(zip(vertices["service_vertex_id"], vertices["cluster_id"]))
    intra = sum(cl.get(int(r["pickup_vertex_id"]), -1) == cl.get(int(r["delivery_vertex_id"]), -2)
                for _, r in pairs_df.iterrows()) / len(pairs_df)

    meta = {
        "instance_id":     global_idx,
        "city":            group["name"],
        "cities":          city_names,
        "city_center":     list(city_cfgs[depot_city]["center"]),
        "multicity":       True,
        "intercity_km":    {f"{a}-{b}": km for (a, b), km in group["intercity_km"].items()},
        "seed":            int(seed),
        "profile": {
            "name":        p_name,
            "n_clusters":  n_cities,
            "intra_ratio_target": profile["intra_ratio"],
            "intra_ratio_actual": float(intra),
            "tw":          {k: v for k, v in profile["tw"].items()
                            if k != "shift_bases_s"},
            "demand":      profile["demand"],
            "n_vehicles":  profile["n_vehicles"],
            "capacity":    profile["capacity"],
        },
        "n_service_vertices": N_SERVICE_VERTICES,
        "n_pairs":         N_PAIRS,
        "horizon_s":       HORIZON_S,
        "avg_speed_kmph":  AVG_SPEED_KMPH,
        "intercity_speed_kmph": INTERCITY_SPEED_KMPH,
        "sanity": chk,
    }
    (inst_dir / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    ok = chk["n_feasible"]
    print(f"    feasible={ok}/{N_PAIRS} intra={intra:.3f} errors={chk['n_errors']}"
          + (f" [WARN: {chk['n_errors']} errors]" if chk["n_errors"] else ""))


# ================================================================
# ИНТЕРАКТИВНАЯ КАРТА
# ================================================================

def generate_preview_map(node_df: pd.DataFrame,
                          city_name: str, profile: dict,
                          inst_global_idx: int,
                          out_path: Path) -> None:
    if not HAS_FOLIUM:
        return

    service = node_df[node_df["role_pd"] != "depot"].copy()
    depot   = node_df[node_df["role_pd"] == "depot"].iloc[0]

    m = folium.Map(
        location=[float(service["lat"].mean()), float(service["lon"].mean())],
        zoom_start=12, tiles="OpenStreetMap", control_scale=True,
    )

    n_cl = int(service["cluster_id"].nunique())
    for cid in sorted(service["cluster_id"].unique()):
        color = CLUSTER_COLORS[int(cid) % len(CLUSTER_COLORS)]
        layer = folium.FeatureGroup(name=f"Кластер {cid}", show=True)
        part  = service[service["cluster_id"] == cid]

        for _, row in part.iterrows():
            is_p   = row["role_pd"] == "pickup"
            partner = int(row["delivery_ref" if is_p else "pickup_ref"])
            tw_min  = int(row["ready"]) // 60
            tw_max  = int(row["due"]) // 60
            popup   = (
                f"<b>{'Pickup' if is_p else 'Delivery'}</b> id={int(row['id'])}<br>"
                f"<-> partner={partner} | cluster={int(row['cluster_id'])}<br>"
                f"demand={int(row['demand'])} | service={int(row['service'])}s<br>"
                f"TW [{tw_min}-{tw_max} мин от полуночи]<br>"
                f"{row['lat']:.5f}, {row['lon']:.5f}"
            )
            folium.CircleMarker(
                location=[float(row["lat"]), float(row["lon"])],
                radius=5 if is_p else 3,
                color=color, fill=True, fill_color=color,
                fill_opacity=0.9 if is_p else 0.5,
                weight=2 if is_p else 1,
                popup=folium.Popup(popup, max_width=290),
                tooltip=f"{'P' if is_p else 'D'}{int(row['id'])} cl={int(row['cluster_id'])}",
            ).add_to(layer)
        layer.add_to(m)

    folium.Marker(
        location=[float(depot["lat"]), float(depot["lon"])],
        popup=f"<b>DEPOT</b><br>{depot['lat']:.5f}, {depot['lon']:.5f}",
        tooltip="DEPOT",
        icon=folium.Icon(color="black", icon="home", prefix="fa"),
    ).add_to(m)

    folium.LayerControl(collapsed=True).add_to(m)
    sw = [float(service["lat"].min()), float(service["lon"].min())]
    ne = [float(service["lat"].max()), float(service["lon"].max())]
    m.fit_bounds([sw, ne])

    tw  = profile["tw"]
    pw  = (tw["pickup_window_min_s"]//60, tw["pickup_window_max_s"]//60)
    title = (
        f'<div style="position:fixed;top:10px;left:60px;z-index:1000;'
        f'background:rgba(255,255,255,0.92);padding:9px 14px;border-radius:7px;'
        f'border:1px solid #999;font-size:12px;font-family:sans-serif;max-width:340px">'
        f'<b>Instance {inst_global_idx:02d}</b> &nbsp;|&nbsp; {city_name}<br>'
        f'<b>Профиль:</b> {profile["name"]}<br>'
        f'<b>Кластеров:</b> {n_cl} &nbsp;|&nbsp; '
        f'<b>Intra:</b> {profile["intra_ratio"]:.0%}<br>'
        f'<b>TW pickup:</b> {pw[0]}-{pw[1]} мин &nbsp;|&nbsp; '
        f'<b>Вместимость:</b> {profile["capacity"]}<br>'
        f'{N_SERVICE_VERTICES} вершин, {N_PAIRS} пар</div>'
    )
    m.get_root().html.add_child(folium.Element(title))
    m.save(str(out_path))


# ================================================================
# ОСНОВНОЙ ПРОЦЕСС
# ================================================================

def process_city(city_cfg: dict, pool_profiles: list[tuple[int, dict, int]],
                 Gc: nx.Graph, graph_crs: Any, ids, tree: KDTree,
                 pool_df: pd.DataFrame, D_full: np.ndarray,
                 depot_node, dep_nd: dict, dep_lon: float, dep_lat: float) -> None:
    """
    Генерирует все инстанции для одного города.
    pool_profiles: список (global_idx, profile, local_seed)
    """
    city_name  = city_cfg["name"]
    pool_to_mat = {nid: i + 1
                   for i, nid in enumerate(pool_df["road_node_id"].tolist())}

    depot_row_tmpl = {
        "service_vertex_id": 0, "cluster_id": -1,
        "road_node_id": depot_node,
        "road_x": float(dep_nd["x"]), "road_y": float(dep_nd["y"]),
        "lon": dep_lon, "lat": dep_lat,
    }

    for global_idx, profile, local_seed in pool_profiles:
        seed     = BASE_SEED + global_idx
        p_name   = profile["name"]
        n_cl     = profile["n_clusters"]
        inst_dir = OUT_ROOT / f"instance_{global_idx:02d}_{city_name}_{p_name}"
        inst_dir.mkdir(exist_ok=True)

        print(f"\n  [{global_idx:02d}] {city_name} / {p_name}  "
              f"n_cl={n_cl} intra={profile['intra_ratio']:.0%} seed={seed}")

        # 1. K-Means с числом кластеров по профилю
        clustered = cluster_pool(pool_df, n_cl, seed=42 + global_idx)

        # 2. Стратифицированная выборка 1000 вершин
        sampled = sample_preserving_clusters(clustered, N_SERVICE_VERTICES, seed)

        # 3. Таблица вершин (depot + 1000)
        vertices = (pd.concat([pd.DataFrame([depot_row_tmpl]), sampled])
                    .sort_values("service_vertex_id")
                    .reset_index(drop=True))
        vertices = build_integer_xy(vertices)

        # 4. Подматрица 1001x1001
        mat_idx = [0] + [
            pool_to_mat[r["road_node_id"]]
            for _, r in sampled.sort_values("service_vertex_id").iterrows()
        ]
        D_sub = D_full[np.ix_(mat_idx, mat_idx)]

        dist_m_arr = D_sub.astype(np.float32)
        dur_s_arr  = dist_to_dur(D_sub, AVG_SPEED_KMPH)

        np.save(inst_dir / "distances_m.npy", dist_m_arr)
        np.save(inst_dir / "durations_s.npy", dur_s_arr)

        # 5. Пары pickup-delivery
        pairs_df = build_pairs(
            sampled[["service_vertex_id", "cluster_id"]].copy(),
            intra_ratio=profile["intra_ratio"],
            seed=seed,
        )

        # 6. Атрибуты узлов по профилю TW/demand
        node_df = generate_node_table(
            vertices, pairs_df, dur_s_arr,
            profile=profile, seed=seed,
        )

        # 7. Файлы
        write_lilim_txt(node_df, inst_dir / "instance.txt",
                        n_vehicles=profile["n_vehicles"],
                        capacity=profile["capacity"])
        node_df.to_csv(inst_dir / "node_table.csv", index=False)

        generate_preview_map(node_df, city_name, profile,
                             global_idx, inst_dir / "preview_clusters_map.html")

        # 8. Sanity + meta
        chk   = sanity_check(node_df, pairs_df, dur_s_arr)
        cl    = dict(zip(sampled["service_vertex_id"], sampled["cluster_id"]))
        intra = sum(cl[r["pickup_vertex_id"]] == cl[r["delivery_vertex_id"]]
                    for _, r in pairs_df.iterrows()) / len(pairs_df)

        meta = {
            "instance_id":     global_idx,
            "city":            city_name,
            "city_center":     list(city_cfg["center"]),
            "seed":            int(seed),
            "profile": {
                "name":        p_name,
                "n_clusters":  n_cl,
                "intra_ratio_target": profile["intra_ratio"],
                "intra_ratio_actual": float(intra),
                "tw_type":     "see tw dict",
                "tw":          {k: v for k, v in profile["tw"].items()
                                if k != "shift_bases_s"},
                "demand":      profile["demand"],
                "n_vehicles":  profile["n_vehicles"],
                "capacity":    profile["capacity"],
            },
            "n_service_vertices": N_SERVICE_VERTICES,
            "n_pairs":         N_PAIRS,
            "horizon_s":       HORIZON_S,
            "avg_speed_kmph":  AVG_SPEED_KMPH,
            "distance_units":  "meters",
            "time_units":      "seconds",
            "matrix_indexing": "row/col 0=depot, k=service_vertex_id k",
            "files": {
                "instance_txt": "instance.txt",
                "dist_m":       "distances_m.npy  1001x1001 float32 road metres",
                "dur_s":        "durations_s.npy  1001x1001 int32 seconds",
                "node_table":   "node_table.csv",
                "preview":      "preview_clusters_map.html",
            },
            "sanity": chk,
        }
        (inst_dir / "meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

        ok = chk["n_feasible"]
        print(f"    feasible={ok}/{N_PAIRS} intra={intra:.3f} errors={chk['n_errors']}"
              + (f" [WARN: {chk['n_errors']} errors]" if chk["n_errors"] else ""))


# ================================================================
# MAIN
# ================================================================

def load_city_data(city_cfg: dict) -> tuple:
    """Загружает граф, пул и матрицу одного города из кэша."""
    city_name  = city_cfg["name"]
    center     = city_cfg["center"]
    dist_m     = city_cfg["dist_m"]
    city_cache = CACHE_ROOT / city_name
    city_cache.mkdir(parents=True, exist_ok=True)

    print(f"\n  Загрузка: {city_name.upper()}")

    G         = load_or_download_graph(center, dist_m,
                                        city_cache / "drive_graph.graphml")
    graph_crs = G.graph["crs"]
    Gc        = build_undirected_lcc(G)
    ids, tree = node_arrays(Gc)

    lat0, lon0   = center
    dep_x, dep_y = lonlat_to_xy(graph_crs, lon0, lat0)
    depot_node   = nearest_node(dep_x, dep_y, ids, tree)
    dep_nd       = Gc.nodes[depot_node]
    dep_lon, dep_lat = xy_to_lonlat(graph_crs,
                                     float(dep_nd["x"]), float(dep_nd["y"]))
    print(f"  [depot] {depot_node}  lat={dep_lat:.5f} lon={dep_lon:.5f}")

    pool_df = collect_candidates(center, dist_m, Gc, graph_crs, ids, tree,
                                  city_cache / "candidates_pool.csv")
    pool_df = pool_df[pool_df["road_node_id"] != depot_node].reset_index(drop=True)
    print(f"  [pool] {len(pool_df):,} узлов")

    D_full, _ = load_or_compute_pool_matrix(
        Gc, depot_node, pool_df,
        city_cache / "pool_dist_m.npy",
        city_cache / "pool_dist_meta.json",
    )

    return {
        "cfg":        city_cfg,
        "Gc":         Gc,
        "graph_crs":  graph_crs,
        "ids":        ids,
        "tree":       tree,
        "pool_df":    pool_df,
        "D_full":     D_full,
        "depot_node": depot_node,
        "dep_nd":     dep_nd,
        "dep_lon":    dep_lon,
        "dep_lat":    dep_lat,
    }


def main() -> None:
    singlecity_profiles = [p for p in PROFILES if not p.get("multicity")]
    multicity_profiles  = [p for p in PROFILES if p.get("multicity")]

    # Какие города нужны для мультигородских инстансов
    needed_cities: set[str] = set()
    for grp in CITY_GROUPS:
        for cname in grp["cities"]:
            needed_cities.add(cname)

    # Одногородские — только MAIN_CITIES (pool ≥ 1000)
    n_single = len(MAIN_CITIES) * len(singlecity_profiles)
    n_multi  = len(CITY_GROUPS) * len(multicity_profiles)
    total    = n_single + n_multi

    osmnx_setup()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)

    print("=" * 68)
    print(f"  PDPTW BENCHMARK  clust_cond_1000_v_4")
    print(f"  Одногородских: {len(MAIN_CITIES)} городов x {len(singlecity_profiles)} проф = {n_single}")
    print(f"  Мультигородских: {len(CITY_GROUPS)} групп x {len(multicity_profiles)} проф = {n_multi}")
    print(f"  ИТОГО: {total} инстансов")
    print(f"  {N_SERVICE_VERTICES} сервисных вершин + депо | {N_PAIRS} пар")
    print()
    for i, p in enumerate(PROFILES):
        tw = p["tw"]
        pw = (tw["pickup_window_min_s"]//60, tw["pickup_window_max_s"]//60)
        mc = "multicity" if p.get("multicity") else "single"
        print(f"  Профиль {i}: {p['name']} ({mc})")
        print(f"    intra={p['intra_ratio']:.0%}  "
              f"vehicles={p['n_vehicles']}  cap={p['capacity']}  "
              f"TW-pickup={pw[0]}-{pw[1]}мин  "
              f"demand={p['demand']['choices']}")
    print(f"\n  Вывод: {OUT_ROOT.resolve()}")
    print("=" * 68)

    # ── Загружаем данные всех нужных городов ──
    city_data: dict[str, dict] = {}
    city_cfg_by_name = {c["name"]: c for c in CITIES}

    # Основные города (для одногородских) + спутники (для мультигородских)
    main_city_names = {c["name"] for c in MAIN_CITIES}
    cities_to_load = main_city_names | needed_cities
    for city_cfg in CITIES:
        cname = city_cfg["name"]
        if cname in cities_to_load:
            city_data[cname] = load_city_data(city_cfg)

    global_idx = 0

    # ── Часть 1: одногородские инстансы (профиль rush_hour_tight) ──
    if singlecity_profiles:
        print(f"\n{'='*68}")
        print(f"  ОДНОГОРОДСКИЕ ИНСТАНСЫ")
        print(f"{'='*68}")

        for city_cfg in MAIN_CITIES:
            cname = city_cfg["name"]
            cd = city_data[cname]

            pool_profiles = [
                (global_idx + i, prof, i)
                for i, prof in enumerate(singlecity_profiles)
            ]

            process_city(
                city_cfg, pool_profiles,
                cd["Gc"], cd["graph_crs"], cd["ids"], cd["tree"],
                cd["pool_df"], cd["D_full"],
                cd["depot_node"], cd["dep_nd"], cd["dep_lon"], cd["dep_lat"],
            )

            global_idx += len(singlecity_profiles)

    # ── Часть 2: мультигородские инстансы ──
    if multicity_profiles:
        print(f"\n{'='*68}")
        print(f"  МУЛЬТИГОРОДСКИЕ ИНСТАНСЫ")
        print(f"{'='*68}")

        for group in CITY_GROUPS:
            grp_name = group["name"]
            grp_cities = group["cities"]

            print(f"\n{'─'*68}")
            print(f"  ГРУППА: {grp_name}  ({', '.join(grp_cities)})")
            print(f"{'─'*68}")

            # Собираем данные городов группы
            grp_city_cfgs   = {c: city_cfg_by_name[c] for c in grp_cities}
            grp_city_graphs = {c: (city_data[c]["Gc"], city_data[c]["graph_crs"],
                                   city_data[c]["ids"], city_data[c]["tree"])
                               for c in grp_cities}
            grp_city_pools  = {c: city_data[c]["pool_df"] for c in grp_cities}
            grp_city_Ds     = {c: city_data[c]["D_full"] for c in grp_cities}
            grp_city_depots = {c: (city_data[c]["depot_node"], city_data[c]["dep_nd"],
                                   city_data[c]["dep_lon"], city_data[c]["dep_lat"])
                               for c in grp_cities}

            for prof in multicity_profiles:
                process_multicity(
                    group, prof, global_idx,
                    grp_city_cfgs, grp_city_graphs,
                    grp_city_pools, grp_city_Ds, grp_city_depots,
                )
                global_idx += 1

    # ── Сводный мета-файл ──
    bench_meta = {
        "benchmark":          "clust_cond_1000_v_3",
        "description":        ("PDPTW benchmark v3: tight TW + intercity profiles "
                               "targeting sparse condition graphs"),
        "total_instances":    total,
        "n_service_vertices": N_SERVICE_VERTICES,
        "n_pairs":            N_PAIRS,
        "horizon_s":          HORIZON_S,
        "avg_speed_kmph":     AVG_SPEED_KMPH,
        "intercity_speed_kmph": INTERCITY_SPEED_KMPH,
        "profiles": [
            {"name": p["name"], "multicity": p.get("multicity", False),
             "intra_ratio": p["intra_ratio"], "capacity": p["capacity"],
             "n_vehicles": p["n_vehicles"]}
            for p in PROFILES
        ],
        "cities": [
            {"name": c["name"], "center": list(c["center"]), "dist_m": c["dist_m"]}
            for c in CITIES
        ],
        "city_groups": [
            {"name": g["name"], "cities": g["cities"]}
            for g in CITY_GROUPS
        ],
        "files_per_instance": [
            "instance.txt              Li&Lim PDPTW (tab-sep)",
            "distances_m.npy           1001x1001 float32, road metres",
            "durations_s.npy           1001x1001 int32, seconds",
            "node_table.csv            lat/lon/cluster/TW/demand/role",
            "preview_clusters_map.html open in browser",
            "meta.json                 all params + sanity",
        ],
    }
    meta_path = OUT_ROOT / "benchmark_meta.json"
    meta_path.write_text(json.dumps(bench_meta, ensure_ascii=False, indent=2),
                         encoding="utf-8")

    print(f"\n{'='*68}")
    print(f"  ГОТОВО. {total} инстансов -> {OUT_ROOT.resolve()}")
    print(f"  Превью: открыть любой instance_XX_.../preview_clusters_map.html")
    print(f"{'='*68}")


if __name__ == "__main__":
    main()
