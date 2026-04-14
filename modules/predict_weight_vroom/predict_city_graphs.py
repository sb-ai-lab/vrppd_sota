"""
Предсказание весов рёбер для масштабированных городских графов.

Входные графы: graph_condition_for_city_v_5/{city}_{profile}.pkl
Результат:     clust_cond_1000_v_2/instance_XX_.../condition_graph_pred.pkl
"""

import json
import pickle
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

# --- Настройки ---
NUM_KEYS = ["length", "l_ab", "l_cd", "l0", "l1", "t_ab", "t_cd", "t0", "t1"]
REM_LEN = 4
FEAT_DIM = len(NUM_KEYS) + REM_LEN  # 13

D_MODEL = 64
NHEAD = 8
NUM_LAYERS = 2
DIM_FEEDFORWARD = 256
DROPOUT = 0.1

BENCHMARK_DIR = Path(r"C:\Users\Андрей\Desktop\create_bench\clust_cond_1000_v_4")


def edge_attr_to_feat(attr: Dict[str, Any]) -> List[float]:
    feat = [float(attr.get(k, 0.0)) for k in NUM_KEYS]
    remainders = attr.get("remainders", [0, 0, 0, 0])
    if not isinstance(remainders, (list, tuple)):
        remainders = [remainders]
    remainders = list(remainders)
    if len(remainders) < REM_LEN:
        remainders += [0] * (REM_LEN - len(remainders))
    remainders = remainders[:REM_LEN]
    feat.extend(float(x) for x in remainders)
    return feat


class ZeroInflatedEdgeTransformer(nn.Module):
    def __init__(self,
                 num_features: int = FEAT_DIM,
                 d_model: int = 64,
                 nhead: int = 8,
                 num_layers: int = 2,
                 dim_feedforward: int = 256,
                 dropout: float = 0.1,
                 y_scale: float = 0.1):
        super().__init__()
        self.num_features = num_features
        self.d_model = d_model
        self.y_scale = float(y_scale)

        self.W = nn.Parameter(torch.empty(num_features, d_model))
        self.b = nn.Parameter(torch.empty(num_features, d_model))
        nn.init.xavier_uniform_(self.W)
        nn.init.zeros_(self.b)

        self.cls = nn.Parameter(torch.empty(1, 1, d_model))
        nn.init.xavier_uniform_(self.cls)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)

        self.cls_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))
        self.reg_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))

    def forward(self, x: torch.Tensor):
        B = x.size(0)
        x_ = x.unsqueeze(-1)
        tokens = x_ * self.W + self.b
        cls = self.cls.expand(B, 1, self.d_model)
        seq = torch.cat([cls, tokens], dim=1)
        h = self.encoder(seq)
        cls_h = h[:, 0, :]
        p_logit = self.cls_head(cls_h)
        w_raw = self.reg_head(cls_h)
        w_pos_hat = torch.sigmoid(w_raw) * self.y_scale
        weight_hat = torch.sigmoid(p_logit) * w_pos_hat
        return p_logit, w_pos_hat, weight_hat


@torch.no_grad()
def predict_graph_edge_weights(G, model, mean, std, device, batch_size=65536):
    model.eval()
    edges: List[Tuple[Any, Any, Dict[str, Any]]] = list(G.edges(data=True))
    if not edges:
        return G

    feats = [edge_attr_to_feat(attr) for (_, _, attr) in edges]
    X = torch.tensor(feats, dtype=torch.float32)
    X = (X - mean) / std

    n = X.size(0)
    pred_weight = np.zeros((n,), dtype=np.float32)
    pred_p = np.zeros((n,), dtype=np.float32)
    pred_wpos = np.zeros((n,), dtype=np.float32)

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        xb = X[start:end].to(device, non_blocking=True)
        p_logit, w_pos_hat, weight_hat = model(xb)
        p_hat = torch.sigmoid(p_logit)
        pred_weight[start:end] = weight_hat.squeeze(1).detach().cpu().numpy()
        pred_p[start:end] = p_hat.squeeze(1).detach().cpu().numpy()
        pred_wpos[start:end] = w_pos_hat.squeeze(1).detach().cpu().numpy()

    for i, (u, v, attr) in enumerate(edges):
        attr["weight"] = float(pred_weight[i])
        attr["p_hat"] = float(pred_p[i])
        attr["w_pos_hat"] = float(pred_wpos[i])

    return G


def get_city_profile(instance_dir: Path) -> str:
    """Возвращает '{city}_{profile}' для папки инстанса."""
    meta = json.loads((instance_dir / "meta.json").read_text())
    city = meta["city"]
    profile = meta.get("profile", "unknown")
    if isinstance(profile, dict):
        profile = profile["name"]
    return f"{city}_{profile}"


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    meta = torch.load("meta_vroom.pt", map_location="cpu")
    y_scale = float(meta["y_scale"])

    ns = torch.load("norm_stats_vroom.pt", map_location="cpu")
    mean, std = ns["mean"], ns["std"]

    model = ZeroInflatedEdgeTransformer(
        num_features=FEAT_DIM,
        d_model=D_MODEL,
        nhead=NHEAD,
        num_layers=NUM_LAYERS,
        dim_feedforward=DIM_FEEDFORWARD,
        dropout=DROPOUT,
        y_scale=y_scale,
    ).to(device)

    model.load_state_dict(torch.load("zi_transformer_vroom.pt", map_location=device))
    model.eval()
    print(f"Model loaded, device={device}")

    instance_dirs = sorted(BENCHMARK_DIR.glob("instance_*"))
    print(f"Instances: {len(instance_dirs)}")

    ok, skip, fail = 0, 0, 0
    for d in instance_dirs:
        out_path = d / "condition_graph_pred_vroom.pkl"

        graph_path = d / "condition_graph.pkl"
        if not graph_path.exists():
            print(f"[WARN] No condition_graph.pkl in {d.name}")
            fail += 1
            continue

        with open(graph_path, "rb") as f:
            G = pickle.load(f)

        G = predict_graph_edge_weights(G, model=model, mean=mean, std=std, device=device)

        with open(out_path, "wb") as f:
            pickle.dump(G, f)

        # Краткая статистика p_hat
        p_vals = [data["p_hat"] for _, _, data in G.edges(data=True)]
        p_mean = np.mean(p_vals)
        p_pos = np.mean([p > 0.1 for p in p_vals])

        print(f"[OK] {d.name}  edges={G.number_of_edges()}  p_hat_mean={p_mean:.4f}  p>0.1={p_pos:.1%}")
        ok += 1

    print(f"\nDone: {ok} OK, {skip} skipped, {fail} failed")


if __name__ == "__main__":
    main()
