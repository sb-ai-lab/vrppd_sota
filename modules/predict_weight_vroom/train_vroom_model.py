"""
train_vroom_model.py

Обучение ZeroInflatedEdgeTransformer с нуля на данных,
полученных из VROOM-решений (Li&Lim бенчмарки + кастомные инстансы).

Входные файлы:
  - train_for_VROOM/li_lim/**/condition_graph_labeled.pkl
  - train_for_VROOM/custom/*/condition_graph_labeled.pkl

Выходные файлы:
  - norm_stats_vroom.pt       -- mean/std по всем обучающим рёбрам
  - zi_transformer_vroom.pt  -- обученная модель
  - meta_vroom.pt             -- y_scale=1.0
"""

import pickle
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# ─────────────────────────── НАСТРОЙКИ ───────────────────────────

TRAIN_DIR = Path(__file__).parent / 'train_for_VROOM'

OUT_MODEL      = Path(__file__).parent / 'zi_transformer_vroom.pt'
OUT_META       = Path(__file__).parent / 'meta_vroom.pt'
OUT_NORM_STATS = Path(__file__).parent / 'norm_stats_vroom.pt'

# Архитектура (должна совпадать с predict_city_graphs.py)
FEAT_DIM        = 13
D_MODEL         = 64
NHEAD           = 8
NUM_LAYERS      = 2
DIM_FEEDFORWARD = 256
DROPOUT         = 0.1
Y_SCALE         = 1.0   # таргеты в [0,1]

# Гиперпараметры обучения
LR          = 1e-3
EPOCHS      = 10
BATCH_SIZE  = 1024
NEG_RATIO   = 3      # негативных на 1 позитивный
EPS         = 1e-9

# Коэффициенты лосса (из оригинального обучения)
ALPHA_BCE     = 1.0
BETA_REG_POS  = 20.0
GAMMA_MSE_ALL = 1.0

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


def load_all_samples() -> tuple:
    """
    Загружает все condition_graph_labeled.pkl из TRAIN_DIR рекурсивно.
    Возвращает (X, y) — numpy arrays float32.
    """
    pkl_files = sorted(TRAIN_DIR.rglob('condition_graph_labeled.pkl'))
    print(f'Найдено pkl файлов: {len(pkl_files)}', flush=True)

    all_feats, all_weights = [], []
    for i, pkl in enumerate(pkl_files):
        if (i + 1) % 10 == 0 or i == 0:
            print(f'  [{i+1:3d}/{len(pkl_files)}] {pkl.parent.name}  edges_so_far={len(all_weights):,}', flush=True)
        try:
            with open(pkl, 'rb') as f:
                G = pickle.load(f)
            for _, _, data in G.edges(data=True):
                all_feats.append(edge_attr_to_feat(data))
                all_weights.append(float(data.get('weight', 0.0)))
        except Exception as e:
            print(f'  [WARN] Ошибка при загрузке {pkl}: {e}', flush=True)

    X = np.array(all_feats, dtype=np.float32)
    y = np.array(all_weights, dtype=np.float32)
    print(f'Загружено: {len(y):,} рёбер из {len(pkl_files)} файлов', flush=True)
    return X, y


def compute_and_save_norm_stats(X: np.ndarray) -> tuple:
    """
    Вычисляет mean/std по полному сырому датасету и сохраняет в norm_stats_vroom.pt.
    Возвращает (mean, std) как torch.Tensor.
    """
    mean = X.mean(axis=0).astype(np.float32)
    std  = X.std(axis=0).astype(np.float32)
    std[std < 1e-9] = 1.0  # избегаем деления на 0

    feat_names = NUM_KEYS + [f'rem[{i}]' for i in range(REM_LEN)]
    print('Norm stats:')
    for i, fn in enumerate(feat_names):
        print(f'  {fn:<12}: mean={mean[i]:.4f}, std={std[i]:.4f}')

    torch.save(
        {'mean': torch.tensor(mean), 'std': torch.tensor(std)},
        OUT_NORM_STATS,
    )
    print(f'Сохранено: {OUT_NORM_STATS}')
    return torch.tensor(mean), torch.tensor(std)


def balance_samples(X: np.ndarray, y: np.ndarray) -> tuple:
    """
    Все позитивные + downsampled негативные (NEG_RATIO на 1 позитивный).
    """
    rng = np.random.default_rng(SEED)
    pos_idx = np.where(y > EPS)[0]
    neg_idx = np.where(y <= EPS)[0]

    n_neg_keep = min(len(neg_idx), NEG_RATIO * len(pos_idx))
    neg_sampled = rng.choice(neg_idx, size=n_neg_keep, replace=False)

    idx = np.concatenate([pos_idx, neg_sampled])
    rng.shuffle(idx)

    print(f'Балансировка: pos={len(pos_idx):,}, neg_sampled={n_neg_keep:,} '
          f'(NEG_RATIO={NEG_RATIO}), итого={len(idx):,}')
    return X[idx], y[idx]


def compute_loss(p_logit, w_pos_hat, weight_hat, y_batch):
    is_pos = (y_batch > EPS).float()

    bce = nn.functional.binary_cross_entropy_with_logits(
        p_logit.squeeze(1), is_pos
    )

    pos_mask = is_pos.bool()
    if pos_mask.any():
        reg_pos = nn.functional.smooth_l1_loss(
            w_pos_hat.squeeze(1)[pos_mask], y_batch[pos_mask]
        )
    else:
        reg_pos = torch.tensor(0.0, device=y_batch.device)

    mse_all = nn.functional.mse_loss(weight_hat.squeeze(1), y_batch)

    return ALPHA_BCE * bce + BETA_REG_POS * reg_pos + GAMMA_MSE_ALL * mse_all


def main():
    import sys
    sys.stdout.reconfigure(line_buffering=True)

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}', flush=True)
    print(f'Train dir: {TRAIN_DIR}', flush=True)

    # 1. Загрузка данных
    print('\n=== Загрузка данных ===')
    X_raw, y_raw = load_all_samples()

    pos_mask_raw = y_raw > EPS
    print(f'Positives: {pos_mask_raw.sum():,} ({100*pos_mask_raw.mean():.1f}%)', flush=True)
    print(f'y max={y_raw.max():.4f}, mean_pos={y_raw[pos_mask_raw].mean():.4f}', flush=True)

    # 2. Нормировочная статистика (по ПОЛНОМУ датасету)
    print('\n=== Вычисление norm_stats ===', flush=True)
    mean_t, std_t = compute_and_save_norm_stats(X_raw)

    # 3. Балансировка (уменьшаем объём для обучения)
    print('\n=== Балансировка ===', flush=True)
    X_bal, y_bal = balance_samples(X_raw, y_raw)
    del X_raw, y_raw  # освобождаем память

    # 4. Нормировка и тензоры
    X_tensor = (torch.tensor(X_bal, dtype=torch.float32) - mean_t) / std_t
    y_tensor = torch.tensor(y_bal, dtype=torch.float32)
    del X_bal, y_bal

    dataset = TensorDataset(X_tensor, y_tensor)
    loader  = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    print(f'Батчей: {len(loader)}', flush=True)

    # 5. Инициализация модели с нуля
    print('\n=== Инициализация модели ===', flush=True)
    model = ZeroInflatedEdgeTransformer(y_scale=Y_SCALE).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f'Параметров: {total_params:,}', flush=True)
    print(f'y_scale={Y_SCALE}, LR={LR}, EPOCHS={EPOCHS}, BATCH_SIZE={BATCH_SIZE}', flush=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    # 6. Обучение
    print('\n=== Обучение ===', flush=True)
    print('=' * 60, flush=True)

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

        # Диагностика на случайной выборке
        model.eval()
        with torch.no_grad():
            n_diag = min(10000, len(X_tensor))
            sample_x = X_tensor[:n_diag].to(device)
            p_logit_s, _, weight_hat_s = model(sample_x)
            p_hat_s = torch.sigmoid(p_logit_s).squeeze(1).cpu().numpy()
            w_hat_s = weight_hat_s.squeeze(1).cpu().numpy()

        print(f'Epoch {epoch:2d}/{EPOCHS}: loss={avg_loss:.4f} | '
              f'p_hat: mean={p_hat_s.mean():.4f}, std={p_hat_s.std():.4f}, '
              f'max={p_hat_s.max():.4f} | '
              f'weight_hat: mean={w_hat_s.mean():.4f}, max={w_hat_s.max():.4f}',
              flush=True)

    # 7. Сохранение
    print('\n=== Сохранение ===')
    torch.save(model.state_dict(), OUT_MODEL)
    torch.save({'y_scale': Y_SCALE}, OUT_META)
    print(f'Сохранено: {OUT_MODEL}')
    print(f'Сохранено: {OUT_META}')
    print(f'Сохранено: {OUT_NORM_STATS}')
    print('\nГотово.')


if __name__ == '__main__':
    main()
