"""
optimize_params.py — отдельный скрипт для подбора BEST_PARAMS.

Пути к данным — как в app.py:
    data/games_clean1.csv
    data/chempionaty_vyshaya_liga_komandy_dodelany_2.xlsx

Использование:
    python optimize_params.py

Ничего в model.py не меняется.
"""

import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution

# ============================================================
# CONFIG — правьте только этот блок
# ============================================================
_HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(_HERE, "data")

CONFIG = {
    "games_path": os.path.join(DATA_DIR, "games_clean1.csv"),
    "teams_path": os.path.join(DATA_DIR, "chempionaty_vyshaya_liga_komandy_dodelany_2.xlsx"),

    # Разбиение по времени (доли от количества уникальных дат)
    "train_frac": 0.70,
    "val_frac":   0.15,

    # Границы поиска: (min, max)
    "bounds": {
        "sigma":      (0.10, 1.50),
        "max_draw":   (0.10, 0.35),
        "scale":      (0.30, 2.50),
        "home_bonus": (-0.50, 0.80),
        "w_ppg":      (0.00, 1.50),
        "w_gd":       (0.00, 1.00),
        "w_form":     (0.00, 1.00),
    },

    # differential_evolution
    "de_maxiter": 200,
    "de_popsize": 20,
    "de_tol":     1e-6,
    "de_seed":    42,
    "de_workers": 1,      # на Windows многопроцессность с замыканием не работает

    # Куда сохранять результаты — рядом с model.py
    "out_json":        os.path.join(_HERE, "best_params.json"),
    "out_metrics_json": os.path.join(_HERE, "metrics.json"),

    # Имя модуля модели (без .py)
    "model_module": "model",

    # Обрезать датасет по сегодняшней дате
    "drop_future": True,
}
# ============================================================


def log(msg: str) -> None:
    print(f"[optimize] {msg}", flush=True)


# ---------- 1. Загрузка модели ----------
def load_model():
    mod = __import__(CONFIG["model_module"])
    model = mod.Model(CONFIG["games_path"], CONFIG["teams_path"])
    return model, mod


# ---------- 2. Разбиение по времени ----------
def split_by_time(df: pd.DataFrame):
    df = df.sort_values("date").reset_index(drop=True)
    df = df.dropna(subset=["home_goals", "away_goals"]).reset_index(drop=True)

    if CONFIG["drop_future"]:
        today = pd.Timestamp.today().normalize()
        n_future = (df["date"] > today).sum()
        if n_future:
            log(f"Отбрасываю {n_future} матчей с датой > {today.date()}")
        df = df[df["date"] <= today].reset_index(drop=True)

    dates = np.sort(df["date"].unique())
    n = len(dates)
    if n < 30:
        raise ValueError(f"Слишком мало уникальных дат ({n}) для разбиения")

    i_train = int(n * CONFIG["train_frac"])
    i_val = int(n * (CONFIG["train_frac"] + CONFIG["val_frac"]))
    train_end = dates[i_train]
    val_end = dates[i_val]

    train = df[df["date"] < train_end].copy()
    val = df[(df["date"] >= train_end) & (df["date"] < val_end)].copy()
    test = df[df["date"] >= val_end].copy()
    return train, val, test


# ---------- 3. Кэш статистики ----------
class StatsCache:
    def __init__(self, model):
        self.model = model
        self._stats = {}
        self._forms = {}

    def stats(self, team_id, before_date):
        key = (int(team_id), before_date)
        if key not in self._stats:
            self._stats[key] = self.model.team_stats_before(team_id, before_date)
        return self._stats[key]

    def form(self, team_id, before_date, n=5):
        key = (int(team_id), before_date, n)
        if key not in self._forms:
            self._forms[key] = self.model.team_form_last_n(team_id, before_date, n=n)
        return self._forms[key]


# ---------- 4. Предрасчёт признаков ----------
def build_features(model, cache: StatsCache, part: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in part.iterrows():
        h = cache.stats(r["home_team"], r["date"])
        a = cache.stats(r["away_team"], r["date"])
        fh = cache.form(r["home_team"], r["date"])
        fa = cache.form(r["away_team"], r["date"])
        rows.append({
            "d_ppg":  model.smoothed_ppg(h) - model.smoothed_ppg(a),
            "d_gd":   model.smoothed_goal_diff(h) - model.smoothed_goal_diff(a),
            "d_form": (fh["form_points"] - fa["form_points"]) / 5.0,
            "y":      r["result"],
        })
    return pd.DataFrame(rows)


# ---------- 5. Вероятности ----------
PARAM_NAMES = ["sigma", "max_draw", "scale", "home_bonus", "w_ppg", "w_gd", "w_form"]
CLASSES = ("H", "D", "A")


def to_params(x):
    return dict(zip(PARAM_NAMES, x))


def probs_for(F: pd.DataFrame, p: dict):
    diff = (
        p["w_ppg"] * F["d_ppg"].values
        + p["w_gd"] * F["d_gd"].values
        + p["w_form"] * F["d_form"].values
        + p["home_bonus"]
    )
    ph_raw = 1.0 / (1.0 + np.exp(-diff * p["scale"]))
    pa_raw = 1.0 / (1.0 + np.exp(diff * p["scale"]))
    pd_raw = p["max_draw"] * np.exp(-(diff / p["sigma"]) ** 2)
    total = ph_raw + pa_raw + pd_raw
    return ph_raw / total, pd_raw / total, pa_raw / total


# ---------- 6. Базовые метрики ----------
def log_loss(F: pd.DataFrame, p: dict) -> float:
    ph, pd_, pa = probs_for(F, p)
    y = F["y"].values
    eps = 1e-12
    return float(-np.mean(
        np.where(
            y == "H", np.log(ph + eps),
            np.where(y == "D", np.log(pd_ + eps), np.log(pa + eps)),
        )
    ))


def accuracy(F: pd.DataFrame, p: dict) -> float:
    ph, pd_, pa = probs_for(F, p)
    pred = np.where(ph > pd_, np.where(ph > pa, "H", "A"),
                    np.where(pd_ > pa, "D", "A"))
    return float((pred == F["y"].values).mean())


def brier(F: pd.DataFrame, p: dict) -> float:
    ph, pd_, pa = probs_for(F, p)
    y = F["y"].values
    Y = np.zeros((len(y), 3))
    Y[y == "H", 0] = 1
    Y[y == "D", 1] = 1
    Y[y == "A", 2] = 1
    P = np.stack([ph, pd_, pa], axis=1)
    return float(((P - Y) ** 2).sum(axis=1).mean())


def rps(F: pd.DataFrame, p: dict) -> float:
    """Ranked Probability Score — учитывает порядок H < D < A.
    Для футбола считается более правильной метрикой, чем Brier."""
    ph, pd_, pa = probs_for(F, p)
    P = np.stack([ph, pd_, pa], axis=1)
    y = F["y"].values
    Y = np.zeros((len(y), 3))
    Y[y == "H", 0] = 1
    Y[y == "D", 1] = 1
    Y[y == "A", 2] = 1
    cumP = np.cumsum(P, axis=1)
    cumY = np.cumsum(Y, axis=1)
    return float(((cumP - cumY) ** 2).sum(axis=1).mean() / 2.0)


# ---------- 7. Расширенные метрики ----------
def pred_labels(F: pd.DataFrame, p: dict) -> np.ndarray:
    ph, pd_, pa = probs_for(F, p)
    return np.where(ph > pd_, np.where(ph > pa, "H", "A"),
                    np.where(pd_ > pa, "D", "A"))


def confusion(F: pd.DataFrame, p: dict) -> pd.DataFrame:
    """Строки — реальный исход, столбцы — предсказанный."""
    y = F["y"].values
    yhat = pred_labels(F, p)
    m = pd.DataFrame(0, index=list(CLASSES), columns=list(CLASSES), dtype=int)
    for t, h in zip(y, yhat):
        m.loc[t, h] += 1
    return m


def per_class_report(F: pd.DataFrame, p: dict) -> pd.DataFrame:
    """Precision / recall / F1 по каждому классу."""
    y = F["y"].values
    yhat = pred_labels(F, p)
    rows = []
    for c in CLASSES:
        tp = int(((y == c) & (yhat == c)).sum())
        fp = int(((y != c) & (yhat == c)).sum())
        fn = int(((y == c) & (yhat != c)).sum())
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        support = int((y == c).sum())
        rows.append({
            "class": c, "support": support,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "predicted": int((yhat == c).sum()),
        })
    return pd.DataFrame(rows)


def calibration_table(F: pd.DataFrame, p: dict, n_bins: int = 10) -> pd.DataFrame:
    """Калибровка: разбиваем прогнозы по вероятности на бины и сравниваем
    среднюю предсказанную вероятность с фактической частотой."""
    ph, pd_, pa = probs_for(F, p)
    P = np.stack([ph, pd_, pa], axis=1)          # N x 3
    y = F["y"].values
    Y = np.zeros((len(y), 3))
    Y[y == "H", 0] = 1
    Y[y == "D", 1] = 1
    Y[y == "A", 2] = 1

    # Складываем все (класс, вероятность, факт) в один длинный вектор
    prob_flat = P.ravel()
    fact_flat = Y.ravel()

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (prob_flat >= lo) & (prob_flat < hi)
        n = int(mask.sum())
        if n == 0:
            continue
        mean_pred = float(prob_flat[mask].mean())
        mean_fact = float(fact_flat[mask].mean())
        rows.append({
            "bin": f"{lo:.1f}-{hi:.1f}",
            "n": n,
            "pred": round(mean_pred, 4),
            "fact": round(mean_fact, 4),
            "gap": round(mean_fact - mean_pred, 4),
        })
    return pd.DataFrame(rows)


def draw_bias(F: pd.DataFrame, p: dict) -> dict:
    """Сравниваем реальную долю ничьих со средней предсказанной."""
    real = float((F["y"].values == "D").mean())
    _, pd_, _ = probs_for(F, p)
    pred = float(pd_.mean())
    return {"real_draw_rate": round(real, 4),
            "pred_draw_rate": round(pred, 4),
            "gap": round(pred - real, 4)}


# ---------- 8. Оптимизация ----------
def optimize(F_train: pd.DataFrame):
    names = PARAM_NAMES
    bounds = [CONFIG["bounds"][n] for n in names]

    def objective(x):
        return log_loss(F_train, to_params(x))

    log("Запуск differential_evolution...")
    t0 = time.time()
    res = differential_evolution(
        objective, bounds,
        strategy="best1bin",
        maxiter=CONFIG["de_maxiter"],
        popsize=CONFIG["de_popsize"],
        tol=CONFIG["de_tol"],
        seed=CONFIG["de_seed"],
        polish=True,
        workers=CONFIG["de_workers"],
        updating="deferred",
    )
    log(f"DE завершён за {time.time() - t0:.1f} c, train log-loss = {res.fun:.4f}")
    return to_params(res.x), res


# ---------- 9. Вывод ----------
def print_summary_table(Fs: dict, p: dict, label: str = ""):
    """Компактная сводка по всем наборам."""
    print(f"\n--- Сводка метрик {label}---")
    header = f"{'set':8s} {'n':>5s}  {'logloss':>8s} {'acc':>6s} {'brier':>7s} {'rps':>7s} {'draw_real':>9s} {'draw_pred':>9s}"
    print(header)
    for name, F in Fs.items():
        d = draw_bias(F, p)
        print(f"{name:8s} {len(F):>5d}  "
              f"{log_loss(F, p):>8.4f} {accuracy(F, p):>6.4f} "
              f"{brier(F, p):>7.4f} {rps(F, p):>7.4f} "
              f"{d['real_draw_rate']:>9.4f} {d['pred_draw_rate']:>9.4f}")


def print_detailed(Fs: dict, p: dict):
    for name, F in Fs.items():
        print(f"\n===== {name} (n={len(F)}) =====")
        print("Матрица ошибок (строки — реальный, столбцы — предсказанный):")
        print(confusion(F, p).to_string())

        print("\nПо классам:")
        print(per_class_report(F, p).to_string(index=False))

        print("\nКалибровка (prob — предсказанная, fact — фактическая частота):")
        print(calibration_table(F, p, n_bins=5).to_string(index=False))

        d = draw_bias(F, p)
        print(f"\nНичьи: реально {d['real_draw_rate']:.3f}, "
              f"в среднем предсказано {d['pred_draw_rate']:.3f} "
              f"(gap {d['gap']:+.3f})")


def print_params_block(p: dict):
    print("\n--- Вставьте в model.py (или в best_params.json) ---\n")
    print("BEST_PARAMS = {")
    for k in PARAM_NAMES:
        print(f"    '{k}': {p[k]:.4f},")
    print("}")


def collect_metrics(Fs: dict, p: dict) -> dict:
    """Складываем всё в словарь для сохранения в JSON."""
    out = {"params": {k: float(p[k]) for k in PARAM_NAMES}, "splits": {}}
    for name, F in Fs.items():
        out["splits"][name] = {
            "n": int(len(F)),
            "logloss": log_loss(F, p),
            "accuracy": accuracy(F, p),
            "brier": brier(F, p),
            "rps": rps(F, p),
            "draw": draw_bias(F, p),
            "confusion": confusion(F, p).to_dict(),
            "per_class": per_class_report(F, p).to_dict(orient="records"),
            "calibration": calibration_table(F, p, n_bins=5).to_dict(orient="records"),
        }
    return out


# ---------- 10. main ----------
def main():
    for key in ("games_path", "teams_path"):
        if not os.path.exists(CONFIG[key]):
            log(f"НЕ НАЙДЕН ФАЙЛ: {CONFIG[key]}")
            sys.exit(1)

    log(f"games: {CONFIG['games_path']}")
    log(f"teams: {CONFIG['teams_path']}")

    model, mod = load_model()
    train, val, test = split_by_time(model.df)

    log(f"train={len(train)} ({train.date.min().date()} .. {train.date.max().date()})")
    log(f"val  ={len(val)}   ({val.date.min().date()} .. {val.date.max().date()})")
    log(f"test ={len(test)}  ({test.date.min().date()} .. {test.date.max().date()})")

    if len(train) < 50 or len(val) < 10 or len(test) < 10:
        log("Слишком мало данных — проверьте пути и разбиение.")
        sys.exit(1)

    cache = StatsCache(model)
    log("Считаю признаки для train/val/test...")
    F_train = build_features(model, cache, train)
    F_val = build_features(model, cache, val)
    F_test = build_features(model, cache, test)
    Fs = {"train": F_train, "val": F_val, "test": F_test}

    # --- Сравнение со старыми BEST_PARAMS из model.py ---
    old = dict(getattr(mod, "BEST_PARAMS", {}))
    if old:
        print_summary_table(Fs, old, label="[OLD BEST_PARAMS из model.py] ")

    # --- Оптимизация ---
    best, _res = optimize(F_train)

    # --- Результаты ---
    print_summary_table(Fs, best, label="[NEW optimized] ")
    print_detailed(Fs, best)
    print_params_block(best)

    # --- Сохранение ---
    with open(CONFIG["out_json"], "w", encoding="utf-8") as f:
        json.dump({k: float(best[k]) for k in PARAM_NAMES}, f, indent=2, ensure_ascii=False)
    log(f"Параметры сохранены в {CONFIG['out_json']}")

    metrics = collect_metrics(Fs, best)
    with open(CONFIG["out_metrics_json"], "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    log(f"Метрики сохранены в {CONFIG['out_metrics_json']}")


if __name__ == "__main__":
    main()