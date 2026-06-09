# Прогнозирование энергопотребления и производства электроэнергии

Итоговый проект по курсу «Анализ временных рядов».

## Что внутри

Задача — прогноз почасовых данных энергопотребления на 24 часа вперёд.
В работе я сравниваю три семейства моделей (классические статистические,
ML, DL), ищу аномалии тремя разными методами и собираю всё в один CLI-скрипт,
который пригоден для регулярного запуска. Подробный разбор — в `report.md`,
весь код и эксперименты — в `notebooks/analysis.ipynb`.

Если коротко по моделям: 6 статистических (SeasonalNaive×2, HistoricAverage,
AutoARIMA, AutoETS, AutoTheta), 3 ML (LightGBM, XGBoost, Ridge с лаговыми
признаками) и 3 DL (NHITS, LSTM, TFT). Победил LightGBM.

## Структура репозитория

```
.
├── data/                 # исходные и обработанные данные
│   └── electricity.csv
├── notebooks/            # анализ и эксперименты
│   └── analysis.ipynb
├── src/                  # пайплайн прогнозирования
│   └── pipeline.py
├── results/              # прогнозы и сводка метрик
├── report.md             # итоговый отчёт
├── requirements.txt
└── README.md
```

## Источник данных

Датасет *Electricity Consumption and Production Data* —
[ссылка на исходный репозиторий курса](https://github.com/MVRonkin/TimeSeriesCourse/tree/main/OLD%20Versions/2026/datasets/Electricity%20Consumption%20and%20Production%20Data).
Это почасовые наблюдения по потреблению и производству электроэнергии
с разбивкой по источникам генерации: АЭС, ветер, ГЭС, нефть/газ, уголь,
солнечные, биомасса.

## Установка

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux/Mac
source venv/bin/activate

pip install -r requirements.txt
```

## Запуск

Основной анализ — в ноутбуке:

```bash
jupyter notebook notebooks/analysis.ipynb
```

Пайплайн прогнозирования:

```bash
python src/pipeline.py
```

## Задача и метрики

Горизонт прогноза — 24 часа. Метрики: MAE, RMSE, sMAPE. Бэктестинг —
скользящее окно с 5 фолдами.
