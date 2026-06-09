"""
Пайплайн прогнозирования энергопотребления.

По итогам экспериментов в notebooks/analysis.ipynb лучше всего на этом
ряде работает LightGBM с лагами 1/24/168 и скользящими средними по 24
и 168 часам — он и стоит по умолчанию. Альтернативные модели можно
выбрать через --model.

Скрипт читает очищенный ряд из data/electricity_clean.csv (или собирает
его из сырого data/electricity.csv, если очищенного нет), обучает
выбранную модель на всей доступной истории, прогнозирует на --horizon
часов вперёд и сохраняет результат в results/forecast.csv. Время
обучения и предсказания печатается в лог.

Запуск:
    python src/pipeline.py
    python src/pipeline.py --horizon 48 --model lgbm
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW   = ROOT / "data" / "electricity.csv"
DATA_CLEAN = ROOT / "data" / "electricity_clean.csv"
RESULTS    = ROOT / "results" / "forecast.csv"

DEFAULT_HORIZON = 24       # часов прогноза
DEFAULT_MODEL   = "lgbm"   # lgbm | xgb | ridge | seasonal_naive
RANDOM_STATE    = 42

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("pipeline")


def load_clean_data() -> pd.DataFrame:
    """Возвращает очищенный ряд с регулярным часовым шагом."""
    if DATA_CLEAN.exists():
        log.info("Загрузка очищенных данных: %s", DATA_CLEAN.name)
        df = pd.read_csv(DATA_CLEAN, parse_dates=["DateTime"])
    else:
        log.info("Очищенный файл отсутствует, обрабатываем сырые: %s",
                 DATA_RAW.name)
        df = pd.read_csv(DATA_RAW, parse_dates=["DateTime"])

    df = df.sort_values("DateTime").drop_duplicates("DateTime")
    df = df.set_index("DateTime")

    # Регуляризация шага
    full_range = pd.date_range(df.index.min(), df.index.max(), freq="H")
    if len(full_range) != len(df):
        log.info("Reindex: добавлено %d пропусков", len(full_range) - len(df))
        df = df.reindex(full_range)
        df.index.name = "DateTime"
        df = df.interpolate(method="time").ffill().bfill()

    log.info("Подготовлено наблюдений: %d (%s — %s)",
             len(df), df.index.min(), df.index.max())
    return df


def to_long(df: pd.DataFrame, value_col: str = "Consumption") -> pd.DataFrame:
    """Переводит ряд в формат mlforecast: колонки unique_id, ds, y."""
    return pd.DataFrame({
        "unique_id": "electricity",
        "ds": df.index,
        "y": df[value_col].values,
    })


def build_model(name: str):
    """Собирает MLForecast (или StatsForecast для seasonal_naive) под имя модели."""
    from mlforecast import MLForecast
    from mlforecast.lag_transforms import RollingMean

    if name == "lgbm":
        from lightgbm import LGBMRegressor
        model = LGBMRegressor(
            n_estimators=400, learning_rate=0.05, num_leaves=64,
            random_state=RANDOM_STATE, verbose=-1,
        )
    elif name == "xgb":
        from xgboost import XGBRegressor
        model = XGBRegressor(
            n_estimators=400, learning_rate=0.05, max_depth=6,
            random_state=RANDOM_STATE, tree_method="hist", verbosity=0,
        )
    elif name == "ridge":
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        model = make_pipeline(StandardScaler(),
                              Ridge(alpha=1.0, random_state=RANDOM_STATE))
    elif name == "seasonal_naive":
        from statsforecast import StatsForecast
        from statsforecast.models import SeasonalNaive
        return StatsForecast(models=[SeasonalNaive(season_length=24,
                                                    alias="SNaive")],
                              freq="H", n_jobs=1)
    else:
        raise ValueError(f"Неизвестная модель: {name!r}")

    return MLForecast(
        models={name: model},
        freq="H",
        lags=[1, 24, 168],
        lag_transforms={1: [RollingMean(window_size=24),
                            RollingMean(window_size=168)]},
        date_features=["hour", "dayofweek", "day", "month"],
    )


def fit_and_predict(model_obj, long_df: pd.DataFrame,
                    horizon: int) -> tuple[pd.DataFrame, float, float]:
    """Обучает модель и считает прогноз; отдаёт также время на каждый шаг."""
    log.info("Обучение модели...")
    t0 = time.perf_counter()
    model_obj.fit(long_df)
    train_sec = time.perf_counter() - t0
    log.info("  обучение заняло %.2f c", train_sec)

    log.info("Прогноз на %d часов вперёд...", horizon)
    t1 = time.perf_counter()
    forecast = model_obj.predict(h=horizon)
    pred_sec = time.perf_counter() - t1
    log.info("  прогноз занял %.3f c", pred_sec)

    return forecast, train_sec, pred_sec


def save_forecast(forecast: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    forecast.to_csv(path, index=False)
    log.info("Прогноз сохранён: %s (%d строк)", path, len(forecast))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Прогноз энергопотребления")
    p.add_argument("--horizon", type=int, default=DEFAULT_HORIZON,
                   help=f"Горизонт прогноза в часах (по умолчанию {DEFAULT_HORIZON})")
    p.add_argument("--model", choices=["lgbm", "xgb", "ridge", "seasonal_naive"],
                   default=DEFAULT_MODEL,
                   help=f"Какую модель использовать (по умолчанию {DEFAULT_MODEL})")
    p.add_argument("--output", type=Path, default=RESULTS,
                   help="Куда сохранить прогноз (по умолчанию results/forecast.csv)")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    log.info("Старт. Модель: %s, горизонт: %d ч, output: %s",
             args.model, args.horizon, args.output)

    df = load_clean_data()
    long_df = to_long(df)
    model_obj = build_model(args.model)
    forecast, train_sec, pred_sec = fit_and_predict(model_obj, long_df,
                                                     args.horizon)
    save_forecast(forecast, args.output)

    total = train_sec + pred_sec
    log.info("Готово за %.2f c (train=%.2f c, predict=%.3f c)",
             total, train_sec, pred_sec)
    return 0


if __name__ == "__main__":
    sys.exit(main())
