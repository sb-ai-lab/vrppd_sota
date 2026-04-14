"""
finetune_model.py

Дообучение ZeroInflatedEdgeTransformer на обучающих инстансах
с метками weight = n/M (частота co-routing из condition_graph_labeled.pkl).

Входные файлы:
  - zi_transformer_new.pt      — предобученная модель (Li&Lim)
  - norm_stats_train.pt        — mean/std по нашим обучающим данным
  - clust_cond_1000_v_4_train/instance_*/condition_graph_labeled.pkl

Выходные файлы:
  - zi_transformer_finetuned.pt  — дообученная модель
  - meta_finetuned.pt            — y_scale=1.0
"""

import pickle
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# ─────────────────────────── НАСТРОЙКИ ───────────────────────────

TRAIN_DIR = Path(r'C:\Users\Андрей\Desktop\create_bench\clust_cond_1000_v_4_train')

PRETRAINED_MODEL = Path('zi_transformer_new.pt')
NORM_STATS       = Path('norm_stats_train.pt')
OUT_MODEL        = Path('zi_transformer_finetuned.pt')
OUT_META         = Path('meta_finetuned.pt')

# Архитектура (должна совпадать с predict_city_graphs.py)
FEAT_DIM       = 13
D_MODEL        = 64
NHEAD          = 8
NUM_LAYERS     = 2
DIM_FEEDFORWARD= 256
DROPOUT        = 0.1
Y_SCALE        = 1.0   # наши таргеты в [0,1], поэтому 1.0 (было 0.1 на Li&Lim)

# Гиперпараметры дообучения
LR          = 1e-5   # маленький lr — не ломаем предобученные веса
EPOCHS      = 10
BATCH_SIZE  = 1024
NEG_RATIO   = 3      # негативных на 1 позитивный (балансировка классов)
EPS         = 1e-9   # порог разделения positive/negative

# Коэффициенты лосса (из оригинального обучения)
ALPHA_BCE     = 1.0   # BCE(p_logit, is_positive)
BETA_REG_POS  = 20.0  # SmoothL1(w_pos_hat, y) только на позитивных
GAMMA_MSE_ALL = 1.0   # MSE(weight_hat, y) на всех

SEED = 42

NUM_KEYS = ["length", "l_ab", "l_cd", "l0", "l1", "t_ab", "t_cd", "t0", "t1"]
REM_LEN  = 4

# ─────────────────────────────────────────────────────────────────


class ZeroInflatedEdgeTransformer(nn.Module):
    def __init__(self, num_features=FEAT_DIM, d_model=D_MODEL, nhead=NHEAD,
                 num_layers=NUM_LAYERS, dim_feedforward=DIM_FEEDFORWARD,
                 dropout=DROPOUT, y_scale=Y_SCALE):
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
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True, activation='gelu',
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


def edge_attr_to_feat(attr: dict) -> list:
    feat = [float(attr.get(k, 0.0)) for k in NUM_KEYS]
    rems = attr.get('remainders', [0, 0, 0, 0])
    if not isinstance(rems, (list, tuple)):
        rems = [rems]
    rems = list(rems)
    if len(rems) < REM_LEN:
        rems += [0] * (REM_LEN - len(rems))
    feat.extend(float(x) for x in rems[:REM_LEN])
    return feat


def load_samples(instance_dirs: list) -> tuple:
    """
    Загружает все рёбра из condition_graph_labeled.pkl.
    Возвращает (X, y) — numpy arrays.
    """
    all_feats, all_weights = [], []
    for d in instance_dirs:
        pkl = d / 'condition_graph_labeled.pkl'
        if not pkl.exists():
            print(f'  [WARN] нет labeled графа: {d.name}')
            continue
        with open(pkl, 'rb') as f:
            G = pickle.load(f)
        for _, _, data in G.edges(data=True):
            all_feats.append(edge_attr_to_feat(data))
            all_weights.append(float(data.get('weight', 0.0)))

    X = np.array(all_feats, dtype=np.float32)
    y = np.array(all_weights, dtype=np.float32)
    print(f'Загружено: {len(y)} рёбер из {len(instance_dirs)} инстансов')
    return X, y


def balance_samples(X: np.ndarray, y: np.ndarray, neg_ratio: int, seed: int):
    """
    Все позитивные + downsampled негативные (neg_ratio на 1 позитивный).
    """
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y > EPS)[0]
    neg_idx = np.where(y <= EPS)[0]

    n_neg_keep = min(len(neg_idx), neg_ratio * len(pos_idx))
    neg_idx_sampled = rng.choice(neg_idx, size=n_neg_keep, replace=False)

    idx = np.concatenate([pos_idx, neg_idx_sampled])
    rng.shuffle(idx)

    print(f'Балансировка: pos={len(pos_idx)}, neg_sampled={n_neg_keep} '
          f'(neg_ratio={neg_ratio}), итого={len(idx)}')
    return X[idx], y[idx]


def compute_loss(p_logit, w_pos_hat, weight_hat, y_batch):
    is_pos = (y_batch > EPS).float()

    # BCE: предсказываем, является ли ребро позитивным
    bce = nn.functional.binary_cross_entropy_with_logits(
        p_logit.squeeze(1), is_pos
    )

    # SmoothL1 только на позитивных: предсказываем конкретный вес
    pos_mask = is_pos.bool()
    if pos_mask.any():
        reg_pos = nn.functional.smooth_l1_loss(
            w_pos_hat.squeeze(1)[pos_mask], y_batch[pos_mask]
        )
    else:
        reg_pos = torch.tensor(0.0, device=y_batch.device)

    # MSE на всех рёбрах
    mse_all = nn.functional.mse_loss(weight_hat.squeeze(1), y_batch)

    return ALPHA_BCE * bce + BETA_REG_POS * reg_pos + GAMMA_MSE_ALL * mse_all


def main():
    random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    # Загружаем нормировочную статистику обучающих данных
    ns = torch.load(NORM_STATS, map_location='cpu')
    mean = ns['mean'].to(device)
    std  = ns['std'].to(device)
    print(f'Norm stats loaded: mean.shape={mean.shape}')

    # Загружаем предобученную модель с y_scale=1.0
    model = ZeroInflatedEdgeTransformer(y_scale=Y_SCALE).to(device)
    state = torch.load(PRETRAINED_MODEL, map_location=device)
    model.load_state_dict(state)
    print(f'Предобученная модель загружена: {PRETRAINED_MODEL}')
    print(f'y_scale: original -> 1.0 (targets in [0,1])')

    # Загружаем обучающие данные
    instance_dirs = sorted(TRAIN_DIR.glob('instance_*'))
    X_raw, y = load_samples(instance_dirs)

    # Статистика меток
    pos = y[y > EPS]
    print(f'Метки: positives={len(pos)} ({100*len(pos)/len(y):.1f}%), '
          f'mean_pos={pos.mean():.4f}, max={y.max():.4f}')

    # Балансировка
    X_bal, y_bal = balance_samples(X_raw, y, neg_ratio=NEG_RATIO, seed=SEED)

    # Нормировка
    X_tensor = torch.tensor(X_bal, dtype=torch.float32)
    X_tensor = (X_tensor - mean.cpu()) / std.cpu()
    y_tensor = torch.tensor(y_bal, dtype=torch.float32)

    dataset = TensorDataset(X_tensor, y_tensor)
    loader  = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    print(f'\nДообучение: epochs={EPOCHS}, lr={LR}, batch={BATCH_SIZE}')
    print('=' * 60)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        n_batches  = 0

        for X_b, y_b in loader:
            X_b = X_b.to(device)
            y_b = y_b.to(device)

            optimizer.zero_grad()
            p_logit, w_pos_hat, weight_hat = model(X_b)
            loss = compute_loss(p_logit, w_pos_hat, weight_hat, y_b)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            n_batches  += 1

        avg_loss = total_loss / n_batches

        # Диагностика: p_hat spread на обучающих данных
        model.eval()
        with torch.no_grad():
            sample_x = X_tensor[:10000].to(device)
            p_logit_s, _, _ = model(sample_x)
            p_hat_s = torch.sigmoid(p_logit_s).squeeze(1).cpu().numpy()

        print(f'Epoch {epoch:2d}/{EPOCHS}: loss={avg_loss:.4f} | '
              f'p_hat: mean={p_hat_s.mean():.4f}, '
              f'std={p_hat_s.std():.4f}, '
              f'min={p_hat_s.min():.4f}, '
              f'max={p_hat_s.max():.4f}')

    # Сохраняем
    torch.save(model.state_dict(), OUT_MODEL)
    torch.save({'y_scale': Y_SCALE}, OUT_META)
    print(f'\nСохранено: {OUT_MODEL}')
    print(f'Сохранено: {OUT_META}')
    print(f'Старая модель zi_transformer_new.pt не тронута.')


if __name__ == '__main__':
    main()
