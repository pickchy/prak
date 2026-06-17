import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

from statsmodels.tools.sm_exceptions import ConvergenceWarning
warnings.filterwarnings('ignore', category=ConvergenceWarning)

# Модели и метрики
from xgboost import XGBRegressor
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit

# Алгоритмы для модификаций XGBoost
from sklearn.ensemble import IsolationForest

# AutoGluon
from autogluon.timeseries import TimeSeriesDataFrame, TimeSeriesPredictor

# Папка для сохранения графиков
PLOTS_DIR = "plots"
os.makedirs(PLOTS_DIR, exist_ok=True)


#  Загрузка данных 

def load_and_prepare_data(file_path):
    """Загрузка и подготовка данных"""
    df = pd.read_csv(file_path, sep=';', decimal='.', encoding='utf-8')

    def parse_custom_date(date_str):
        try:
            date_str = str(date_str).strip()
            if '.' in date_str:
                parts = date_str.split('.')
                if len(parts) == 2:
                    month = parts[0].strip().zfill(2)
                    year = parts[1].strip()
                    return pd.to_datetime(f"{month}.{year}", format='%m.%Y')
            return pd.to_datetime(date_str)
        except Exception:
            return None

    df['Дата'] = df['Дата'].apply(parse_custom_date)
    df = df.dropna(subset=['Дата'])
    df = df.sort_values('Дата')
    df.set_index('Дата', inplace=True)

    df['Расход'] = pd.to_numeric(df['Расход'], errors='coerce')
    df['Запас']  = pd.to_numeric(df['Запас'],  errors='coerce')
    df['Приход'] = pd.to_numeric(df['Приход'], errors='coerce')
    df = df.dropna(subset=['Расход'])

    df.index = pd.DatetimeIndex(df.index)
    df = df.asfreq('MS')

    df['Запас']  = df['Запас'].fillna(0)
    df['Приход'] = df['Приход'].fillna(0)

    return df[['Расход', 'Приход', 'Запас']]


#  Признаки для XGBoost 

def create_features(df, target_col='Расход', n_lags=3):
    """Признаки только из прошлых значений — без утечек"""
    data = df.copy()

    for i in range(1, n_lags + 1):
        data[f'lag_{i}'] = data[target_col].shift(i)

    # Скользящие средние — shift чтобы не включать текущее значение
    data['rolling_mean_2'] = data[target_col].shift(1).rolling(window=2, min_periods=1).mean()
    data['rolling_mean_3'] = data[target_col].shift(1).rolling(window=3, min_periods=1).mean()

    # Лаги прихода и запаса — прошлый месяц всегда известен
    if 'Приход' in data.columns:
        data['приход_lag_1'] = data['Приход'].shift(1)
    if 'Запас' in data.columns:
        data['запас_lag_1'] = data['Запас'].shift(1)

    data['month']     = data.index.month
    data['quarter']   = data.index.quarter
    data['month_sin'] = np.sin(2 * np.pi * data['month'] / 12)
    data['month_cos'] = np.cos(2 * np.pi * data['month'] / 12)

    return data.dropna()


#  GridSearch XGBoost 

def tune_xgboost(X_train, y_train):
    param_grid = {
        'n_estimators':  [50, 100, 200],
        'max_depth':     [3, 4, 6],
        'learning_rate': [0.05, 0.1, 0.2],
        'subsample':     [0.8, 1.0],
    }
    n_splits = min(3, len(X_train) // 4)
    if n_splits < 2:
        print("  [GridSearch XGB] Мало данных, используются параметры по умолчанию")
        return {'n_estimators': 100, 'max_depth': 4, 'learning_rate': 0.1, 'subsample': 1.0}

    gs = GridSearchCV(
        XGBRegressor(random_state=42), param_grid,
        scoring='neg_root_mean_squared_error',
        cv=TimeSeriesSplit(n_splits=n_splits),
        n_jobs=-1, refit=True
    )
    gs.fit(X_train, y_train)
    print(f"  [GridSearch XGB] Параметры: {gs.best_params_}, CV RMSE: {-gs.best_score_:.2f}")
    return gs.best_params_


def train_xgboost(data, target_col='Расход', test_size=3):
    df_features = create_features(data, target_col)
    if len(df_features) <= test_size:
        return None, None, None, None, None

    train = df_features.iloc[:-test_size]
    test  = df_features.iloc[-test_size:]
    if len(train) == 0:
        return None, None, None, None, None

    exclude      = {target_col, 'Приход', 'Запас'}
    feature_cols = [c for c in train.columns if c not in exclude]

    scaler         = StandardScaler()
    X_train_scaled = scaler.fit_transform(train[feature_cols])
    X_test_scaled  = scaler.transform(test[feature_cols])

    best_params = tune_xgboost(X_train_scaled, train[target_col])
    model       = XGBRegressor(random_state=42, **best_params)
    model.fit(X_train_scaled, train[target_col])
    xgb_pred = model.predict(X_test_scaled)

    return xgb_pred, test[target_col].values, data[target_col], data.index[-test_size:], model


# 
# МОДИФИКАЦИИ XGBoost для устойчивости к шумам и аномалиям в данных продаж
# 


#  1. Сигмоидальное взвешивание оценок аномальности 

def sigmoid_weights(scores, power=1.0, bias=0.0):
    """
    Преобразование оценок аномальности (sample_score из IsolationForest)
    в веса для sample_weight XGBoost через сигмоиду:

        W(x_i) = 1 / (1 + exp(-x_i * power + bias))

    Аргументы 'power' (множитель) и 'bias' (смещение) позволяют гибко
    регулировать влияние весов на алгоритм XGBoost.
    """
    scores = np.asarray(scores, dtype=float)
    return 1.0 / (1.0 + np.exp(-scores * power + bias))


#  2. XGBoost + L1/L2/gamma регуляризация (базовый подход) 

def train_xgboost_regularized(data, target_col='Расход', test_size=3,
                              reg_alpha=1.0, reg_lambda=1.0, gamma=1.0):
    """
    XGBoost со стандартной регуляризацией:
      • L1 (Лассо) — обнуляет незначительные вклады
      • L2 (Гребня) — снижает влияние слабых вкладов
      • gamma — останавливает рост дерева при незначительном приросте

    Используется как baseline для сравнения с модификациями на основе
    взвешивания аномалий.
    """
    df_features = create_features(data, target_col)
    if len(df_features) <= test_size:
        return None, None, None, None, None

    train = df_features.iloc[:-test_size]
    test  = df_features.iloc[-test_size:]
    if len(train) == 0:
        return None, None, None, None, None

    exclude      = {target_col, 'Приход', 'Запас'}
    feature_cols = [c for c in train.columns if c not in exclude]

    scaler   = StandardScaler()
    X_train  = scaler.fit_transform(train[feature_cols])
    X_test   = scaler.transform(test[feature_cols])
    y_train  = train[target_col].values

    base = tune_xgboost(X_train, y_train)
    model = XGBRegressor(
        random_state=42,
        reg_alpha=reg_alpha,
        reg_lambda=reg_lambda,
        gamma=gamma,
        **base
    )
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    print(f"  [XGB+L1/L2/gamma] α={reg_alpha}, λ={reg_lambda}, γ={gamma}")

    return pred, test[target_col].values, data[target_col], data.index[-test_size:], model


#  3. XGBoost + Isolation Forest (взвешивание аномалий) 

def train_xgboost_isoforest(data, target_col='Расход', test_size=3,
                            iso_n_estimators=200, iso_max_samples=0.8,
                            sigmoid_power=2.0, sigmoid_bias=0.0):
    """
    XGBoost с корректировкой расчёта градиента на основе оценок
    аномальности образцов методом Isolation Forest.

    Алгоритм Isolation Forest присваивает каждому образцу sample_score
    (расстояние изоляции в дереве). Эти оценки взвешиваются сигмоидой
    с параметрами power/bias и передаются в XGBoost через
    sample_weight для коррекции градиента: «нормальные» точки получают
    больший вес, аномальные — меньший.
    """
    df_features = create_features(data, target_col)
    if len(df_features) <= test_size:
        return None, None, None, None, None

    train = df_features.iloc[:-test_size]
    test  = df_features.iloc[-test_size:]
    if len(train) == 0:
        return None, None, None, None, None

    exclude      = {target_col, 'Приход', 'Запас'}
    feature_cols = [c for c in train.columns if c not in exclude]

    scaler   = StandardScaler()
    X_train  = scaler.fit_transform(train[feature_cols])
    X_test   = scaler.transform(test[feature_cols])
    y_train  = train[target_col].values

    # Isolation Forest: чем выше score_samples, тем "нормальнее" точка.
    iso = IsolationForest(
        n_estimators=iso_n_estimators,
        max_samples=iso_max_samples,
        contamination='auto',
        random_state=42,
        n_jobs=-1
    )
    iso.fit(X_train)
    raw_scores = iso.score_samples(X_train)  # больше → нормальнее

    # Сигмоидальное взвешивание оценок аномальности
    weights = sigmoid_weights(raw_scores, power=sigmoid_power, bias=sigmoid_bias)
    print(f"  [IsoForest] веса: min={weights.min():.3f}, "
          f"mean={weights.mean():.3f}, max={weights.max():.3f}")

    base = tune_xgboost(X_train, y_train)
    model = XGBRegressor(random_state=42, **base)
    model.fit(X_train, y_train, sample_weight=weights)
    pred = model.predict(X_test)

    return pred, test[target_col].values, data[target_col], data.index[-test_size:], model


#  4. Расширяющееся окно кросс-валидации (Time Series CV) 

def expanding_window_cv_split(n_samples, n_splits=5, min_train_size=None):
    """
    Кросс-валидация с расширяющимся окном:
    тренировочная выборка постепенно расширяется, проверочная сдвигается
    по времени. Перемешивание блоков не допускается, чтобы не нарушить
    временную структуру данных продаж.
    """
    if min_train_size is None:
        min_train_size = max(6, n_samples // (n_splits + 1))

    fold_size = (n_samples - min_train_size) // n_splits
    if fold_size < 1:
        return []

    splits = []
    for i in range(n_splits):
        train_end = min_train_size + i * fold_size
        val_end   = min(train_end + fold_size, n_samples)
        if val_end <= train_end:
            break
        splits.append((np.arange(train_end), np.arange(train_end, val_end)))
    return splits


def tune_xgboost_cv(X_train, y_train, sample_weight=None, n_splits=5):
    """
    Подбор гиперпараметров XGBoost на расширяющемся окне CV.
    Возвращает лучшие гиперпараметры по среднему RMSE на проверочных блоках.
    """
    splits = expanding_window_cv_split(len(X_train), n_splits=n_splits)
    if not splits:
        print("  [CV-XGB] недостаточно данных для CV — параметры по умолчанию")
        return {'n_estimators': 100, 'max_depth': 4, 'learning_rate': 0.1, 'subsample': 1.0}

    param_combinations = [
        {'n_estimators': ne, 'max_depth': md, 'learning_rate': lr, 'subsample': ss}
        for ne in [50, 100, 200]
        for md in [3, 4, 6]
        for lr in [0.05, 0.1]
        for ss in [0.8, 1.0]
    ]

    best_params, best_rmse = param_combinations[0], np.inf
    for params in param_combinations:
        fold_rmses = []
        for tr_idx, val_idx in splits:
            try:
                model = XGBRegressor(random_state=42, **params)
                sw = sample_weight[tr_idx] if sample_weight is not None else None
                model.fit(X_train[tr_idx], y_train[tr_idx], sample_weight=sw)
                pred = model.predict(X_train[val_idx])
                fold_rmses.append(np.sqrt(mean_squared_error(y_train[val_idx], pred)))
            except Exception:
                continue
        if fold_rmses:
            mean_rmse = np.mean(fold_rmses)
            if mean_rmse < best_rmse:
                best_rmse, best_params = mean_rmse, params

    print(f"  [CV-XGB] лучшие параметры: {best_params}, CV RMSE: {best_rmse:.2f}")
    return best_params


#  5. ИТОГОВАЯ модель: XGBoost + IsolationForest + CV 

def train_xgboost_modified(data, target_col='Расход', test_size=3,
                           use_isoforest=True, use_cv=True,
                           sigmoid_power=2.0, sigmoid_bias=0.0,
                           reg_alpha=0.0, reg_lambda=0.0, gamma=0.0,
                           cv_splits=5):
    """
    Итоговая модифицированная модель XGBoost. Объединяет все доступные
    модификации:

      • Isolation Forest → sample_score → сигмоида → sample_weight для XGBoost
      • Кросс-валидация с расширяющимся окном для подбора гиперпараметров
      • Опциональная регуляризация L1/L2/gamma

    Возвращает: (predictions, actual, history, test_dates, model)
    """
    df_features = create_features(data, target_col)
    if len(df_features) <= test_size:
        return None, None, None, None, None

    train = df_features.iloc[:-test_size]
    test  = df_features.iloc[-test_size:]
    if len(train) < 6:
        return None, None, None, None, None

    exclude      = {target_col, 'Приход', 'Запас'}
    feature_cols = [c for c in train.columns if c not in exclude]

    scaler  = StandardScaler()
    X_train = scaler.fit_transform(train[feature_cols])
    X_test  = scaler.transform(test[feature_cols])
    y_train = train[target_col].values

    print(f"  [Modified XGB] iso={use_isoforest}, cv={use_cv}")

    #  (1) Веса аномальности через Isolation Forest + сигмоида 
    sample_weights = None
    if use_isoforest:
        iso = IsolationForest(
            n_estimators=200, max_samples=0.8,
            contamination='auto', random_state=42, n_jobs=-1
        )
        iso.fit(X_train)
        raw_scores = iso.score_samples(X_train)
        sample_weights = sigmoid_weights(raw_scores,
                                         power=sigmoid_power, bias=sigmoid_bias)
        print(f"  [Modified XGB] веса аномальности: "
              f"min={sample_weights.min():.3f}, "
              f"mean={sample_weights.mean():.3f}, "
              f"max={sample_weights.max():.3f}")

    #  (2) Подбор гиперпараметров 
    if use_cv:
        best_params = tune_xgboost_cv(
            X_train, y_train,
            sample_weight=sample_weights,
            n_splits=min(cv_splits, max(2, len(X_train) // 4))
        )
    else:
        best_params = tune_xgboost(X_train, y_train)

    #  (3) Финальное обучение 
    model = XGBRegressor(
        random_state=42,
        reg_alpha=reg_alpha, reg_lambda=reg_lambda, gamma=gamma,
        **best_params
    )
    model.fit(X_train, y_train, sample_weight=sample_weights)
    pred = model.predict(X_test)

    return pred, test[target_col].values, data[target_col], data.index[-test_size:], model


#  Расширенный расчёт метрик (RMSE, MAE, R²) 

def calculate_metrics_extended(y_true, y_pred, model_name):
    """
    Расширенный набор метрик:
      • RMSE — Root Mean Squared Error
      • MAE  — Mean Absolute Error
      • R²   — коэффициент детерминации
    """
    if y_true is None or y_pred is None or len(y_true) == 0:
        return None
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae  = mean_absolute_error(y_true, y_pred)
    try:
        r2 = r2_score(y_true, y_pred) if len(y_true) > 1 else float('nan')
    except Exception:
        r2 = float('nan')

    return {
        'Модель':    model_name,
        'RMSE (шт)': round(rmse, 2),
        'MAE (шт)':  round(mae, 2),
        'R²':        round(r2, 3) if not np.isnan(r2) else 'n/a',
    }


#  Сравнительный эксперимент: все варианты модификаций 

def run_modification_experiment(data, target_col='Расход', test_size=3,
                                sigmoid_power=2.0, sigmoid_bias=0.0):
    """
    Сравнительный эксперимент: обучение XGBoost с различными комбинациями
    модификаций для оценки вклада каждой из них в итоговую точность.

    Параметры sigmoid_power/sigmoid_bias передаются во все конфигурации,
    использующие Isolation Forest, чтобы таблица сравнения отражала те же
    настройки взвешивания аномалий, что и отдельные модели в дашборде.
    """
    print(f"\n{'='*72}")
    print(f"Эксперимент по модификациям XGBoost (тест {test_size} мес.)")
    print(f"Параметры сигмоиды: power={sigmoid_power}, bias={sigmoid_bias}")
    print(f"{'='*72}")

    results = []

    configs = [
        ('XGBoost (базовый)',
         lambda: train_xgboost(data, target_col, test_size)),

        ('XGBoost + L1, L2, gamma',
         lambda: train_xgboost_regularized(data, target_col, test_size,
                                           reg_alpha=1.0, reg_lambda=1.0, gamma=1.0)),

        ('XGBoost + IsolationForest',
         lambda: train_xgboost_isoforest(data, target_col, test_size,
                                         sigmoid_power=sigmoid_power,
                                         sigmoid_bias=sigmoid_bias)),

        ('XGBoost + CV',
         lambda: train_xgboost_modified(data, target_col, test_size,
                                        use_isoforest=False, use_cv=True,
                                        sigmoid_power=sigmoid_power,
                                        sigmoid_bias=sigmoid_bias)),

        ('XGBoost + IsoForest + CV (итог)',
         lambda: train_xgboost_modified(data, target_col, test_size,
                                        use_isoforest=True, use_cv=True,
                                        sigmoid_power=sigmoid_power,
                                        sigmoid_bias=sigmoid_bias)),
    ]

    for name, fn in configs:
        try:
            print(f"\n  ▶ {name}")
            pred, y_true, _, _, _ = fn()
            if pred is None:
                print(f"    ✗ Не удалось обучить")
                continue
            m = calculate_metrics_extended(y_true, pred, name)
            results.append(m)
            print(f"    RMSE={m['RMSE (шт)']}, MAE={m['MAE (шт)']}, R²={m['R²']}")
        except Exception as e:
            print(f"    ✗ Ошибка: {type(e).__name__}: {e}")

    return pd.DataFrame(results) if results else None


# 
# Конец блока модификаций XGBoost
# 


#  Проверка стационарности: тест Дики–Фуллера (ADF) 

def adf_stationarity_test(series, target_col='Расход', max_diff=2, alpha=0.05):
    """
    Расширенный тест Дики–Фуллера (Augmented Dickey–Fuller, ADF) для проверки
    стационарности временного ряда.

    Нулевая гипотеза H0: ряд имеет единичный корень (нестационарен).
    Альтернатива  H1: ряд стационарен.
    Если p-value < alpha, H0 отвергается — ряд считается стационарным.

    Функция последовательно дифференцирует ряд до тех пор, пока он не станет
    стационарным (или не будет достигнут предел max_diff), и возвращает
    рекомендуемый порядок интегрирования d для модели ARIMA/SARIMA.

    Возвращает словарь:
      • is_stationary  — стационарен ли исходный ряд (bool)
      • d              — рекомендуемый порядок интегрирования (int)
      • steps          — список результатов теста на каждом шаге
                         дифференцирования (statistic, p_value, ...)
    """
    from statsmodels.tsa.stattools import adfuller

    if hasattr(series, 'columns') or (hasattr(series, 'ndim') and series.ndim > 1):
        series = series[target_col]
    s = pd.Series(series).dropna().astype(float)

    steps = []
    d = 0
    work = s.copy()

    while True:
        # Минимальная длина ряда для устойчивого теста
        if len(work) < 4:
            break
        try:
            stat, p_value, used_lag, n_obs, crit, icbest = adfuller(
                work, autolag='AIC'
            )
        except Exception as e:
            print(f"  [ADF] ошибка на d={d}: {type(e).__name__}: {e}")
            break

        stationary = p_value < alpha
        steps.append({
            'd':              d,
            'statistic':      round(float(stat), 4),
            'p_value':        round(float(p_value), 4),
            'used_lag':       int(used_lag),
            'n_obs':          int(n_obs),
            'crit_1%':        round(float(crit['1%']), 4),
            'crit_5%':        round(float(crit['5%']), 4),
            'crit_10%':       round(float(crit['10%']), 4),
            'is_stationary':  bool(stationary),
        })
        print(f"  [ADF] d={d}: ADF-статистика={stat:.4f}, "
              f"p-value={p_value:.4f} -> "
              f"{'стационарен' if stationary else 'нестационарен'}")

        if stationary or d >= max_diff:
            break
        work = work.diff().dropna()
        d += 1

    is_stationary_original = bool(steps[0]['is_stationary']) if steps else False
    recommended_d = next((st['d'] for st in steps if st['is_stationary']), max_diff)

    return {
        'is_stationary': is_stationary_original,
        'd':             recommended_d,
        'steps':         steps,
    }


#  GridSearch ARIMA по AIC 

def tune_arima(train_series):
    best_aic, best_order, best_model = np.inf, (1, 1, 1), None
    for p in [0, 1, 2]:
        for d in [0, 1]:
            for q in [0, 1, 2]:
                if p == 0 and q == 0:
                    continue
                try:
                    m = ARIMA(train_series, order=(p, d, q)).fit()
                    if m.aic < best_aic:
                        best_aic, best_order, best_model = m.aic, (p, d, q), m
                except Exception as e:
                    # Конкретные порядки не сходятся — это нормально, но логируем тип
                    print(f"  [ARIMA] order=({p},{d},{q}) пропущен: {type(e).__name__}")
                    continue
    print(f"  [GridSearch ARIMA] Порядок: {best_order}, AIC: {best_aic:.2f}")
    return best_order, best_model


def train_arima(data, target_col='Расход', test_size=3):
    if len(data) <= test_size + 6:
        return None, None, None, None, None
    train = data.iloc[:-test_size]
    test  = data.iloc[-test_size:]
    if len(train) < 6:
        return None, None, None, None, None

    try:
        _, fitted = tune_arima(train[target_col])
        if fitted is None:
            raise ValueError("ARIMA: ни один порядок не сошёлся")
        arima_pred = fitted.forecast(steps=test_size).values
        return arima_pred, test[target_col].values, train[target_col], test.index, fitted
    except Exception as e:
        print(f"  [ARIMA] fallback на последнее значение: {type(e).__name__}: {e}")
        pred = np.full(test_size, train[target_col].iloc[-1])
        return pred, test[target_col].values, train[target_col], test.index, None


#  GridSearch SARIMA по AIC 

def tune_sarima(train_series, use_seasonal):
    best_aic   = np.inf
    best_order = (1, 0, 1)
    best_seas  = (0, 0, 0, 0)
    best_model = None

    P_vals = [0, 1] if use_seasonal else [0]
    D_vals = [0, 1] if use_seasonal else [0]
    Q_vals = [0, 1] if use_seasonal else [0]
    s      = 12 if use_seasonal else 0

    for p in [0, 1, 2]:
        for d in [0, 1]:
            for q in [0, 1, 2]:
                if p == 0 and q == 0:
                    continue
                for P in P_vals:
                    for D in D_vals:
                        for Q in Q_vals:
                            if use_seasonal and P == 0 and Q == 0:
                                continue
                            try:
                                m = SARIMAX(
                                    train_series,
                                    order=(p, d, q),
                                    seasonal_order=(P, D, Q, s),
                                    enforce_stationarity=False,
                                    enforce_invertibility=False
                                ).fit(disp=False, maxiter=200)
                                if m.aic < best_aic:
                                    best_aic   = m.aic
                                    best_order = (p, d, q)
                                    best_seas  = (P, D, Q, s)
                                    best_model = m
                            except Exception:
                                # Перебор большой — детальный лог не нужен
                                continue

    print(f"  [GridSearch SARIMA] Порядок: {best_order}{best_seas}, AIC: {best_aic:.2f}")
    return best_order, best_seas, best_model


def train_sarima(data, target_col='Расход', test_size=3):
    if len(data) <= test_size + 6:
        return None, None, None, None, None
    train = data.iloc[:-test_size]
    test  = data.iloc[-test_size:]
    if len(train) < 6:
        return None, None, None, None, None

    train_mean = train[target_col].mean()
    train_std  = train[target_col].std()
    train_min  = train[target_col].min()
    train_max  = train[target_col].max()

    try:
        _, _, fitted = tune_sarima(train[target_col], use_seasonal=len(train) >= 24)
        if fitted is None:
            raise ValueError("SARIMA: ни один порядок не сошёлся")

        sarima_pred = fitted.forecast(steps=test_size).values
        sarima_pred = np.clip(sarima_pred,
                              max(0, train_min - train_std),
                              train_max + train_std * 3)

        if np.any(np.abs(sarima_pred - train_mean) > train_std * 4):
            print("  [SARIMA] прогноз отклонился >4σ — fallback на последнее значение")
            sarima_pred = np.full(test_size, train[target_col].iloc[-1])

        return sarima_pred, test[target_col].values, train[target_col], test.index, fitted
    except Exception as e:
        print(f"  [SARIMA] fallback на последнее значение: {type(e).__name__}: {e}")
        pred = np.full(test_size, train[target_col].iloc[-1])
        return pred, test[target_col].values, train[target_col], test.index, None


#  AutoGluon 

def train_autogluon(data, target_col='Расход', test_size=3, time_limit=60):
    if len(data) <= test_size + 6:
        return None, None, None, None, None
    try:
        df_ag = data[['Расход']].copy()
        df_ag['item_id'] = 'series_1'
        df_ag = df_ag.reset_index().rename(columns={'Дата': 'timestamp', 'Расход': 'target'})

        if len(df_ag) - test_size < 6:
            return None, None, None, None, None

        train_data = TimeSeriesDataFrame.from_data_frame(
            df_ag.iloc[:-test_size],
            id_column='item_id', timestamp_column='timestamp'
        )
        predictor = TimeSeriesPredictor(
            prediction_length=test_size, target='target',
            eval_metric='RMSE', freq='MS'
        )
        # Расширенный набор моделей: статистические + ML на табличных признаках
        # для реальной конкуренции с XGBoost
        predictor.fit(
            train_data,
            time_limit=time_limit,
            hyperparameters={
                'ETS':              {},
                'Theta':            {},
                'Naive':            {},
                'SeasonalNaive':    {},
                'AutoETS':          {},
                'DirectTabular':    {},
                'RecursiveTabular': {},
            },
            verbosity=0
        )
        ag_pred = predictor.predict(train_data)['mean'].values[-test_size:]
        return ag_pred, data[target_col].values[-test_size:], data[target_col], data.index[-test_size:], predictor
    except Exception as e:
        print(f"  [AutoGluon] ошибка: {type(e).__name__}: {e}")
        return None, None, None, None, None


#  Метрики 

def calculate_metrics(y_true, y_pred, model_name):
    """RMSE и MAE."""
    if y_true is None or y_pred is None or len(y_true) == 0:
        return None

    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae  = mean_absolute_error(y_true, y_pred)

    return {
        'Модель':     model_name,
        'RMSE (шт)':  round(rmse, 2),
        'MAE (шт)':   round(mae, 2),
    }


#  Визуализация 

def plot_results(history, actual_values, xgb_pred, sarima_pred, arima_pred, ag_pred,
                 test_dates, metrics_df, test_size, stock_history=None):

    fig = plt.figure(figsize=(18, 13))
    gs  = fig.add_gridspec(3, 2, hspace=0.5, wspace=0.35)

    # Проверка аномальности SARIMA по истории (train), а не по тесту
    train_mean = history.iloc[:-len(test_dates)].mean()
    train_std  = history.iloc[:-len(test_dates)].std()
    sarima_ok  = (sarima_pred is not None and
                  not np.any(np.abs(sarima_pred - train_mean) > train_std * 5))

    #  График 1: расход (левая ось) + исторический запас (правая ось) 
    ax1       = fig.add_subplot(gs[0, :])
    ax1_stock = ax1.twinx()

    train_history = history.iloc[:-len(test_dates)]

    ax1.plot(train_history.index, train_history.values,
             color='blue', linewidth=2, marker='o', markersize=4, label='Расход (история)')
    ax1.plot(test_dates, actual_values,
             color='green', linewidth=2, marker='o', markersize=8, label='Расход (факт)')

    if xgb_pred   is not None: ax1.plot(test_dates, xgb_pred,    color='red',    linestyle='--', linewidth=2, marker='s', markersize=6, label='XGBoost')
    if sarima_ok:               ax1.plot(test_dates, sarima_pred,  color='orange', linestyle='--', linewidth=2, marker='^', markersize=6, label='SARIMA')
    if arima_pred is not None:  ax1.plot(test_dates, arima_pred,   color='purple', linestyle='--', linewidth=2, marker='d', markersize=6, label='ARIMA')
    if ag_pred    is not None:  ax1.plot(test_dates, ag_pred,      color='brown',  linestyle='--', linewidth=2, marker='v', markersize=6, label='AutoGluon')

    ax1.axvline(x=train_history.index[-1], color='gray', linestyle=':', linewidth=1, alpha=0.7)

    # Исторический запас на правой оси — только факт, никаких прогнозов
    if stock_history is not None:
        stock_train = stock_history.iloc[:-len(test_dates)]
        stock_test  = stock_history.iloc[-len(test_dates):]
        ax1_stock.plot(stock_train.index, stock_train.values,
                       color='teal', linewidth=1.5, linestyle='-', alpha=0.5, label='Запас (история)')
        ax1_stock.plot(stock_test.index, stock_test.values,
                       color='teal', linewidth=2, linestyle='-', marker='o', markersize=5,
                       alpha=0.9, label='Запас (факт тест)')
        ax1_stock.axhline(y=0, color='teal', linestyle='--', linewidth=0.8, alpha=0.4)
        ax1_stock.set_ylabel('Запас (шт)', color='teal', fontsize=10)
        ax1_stock.tick_params(axis='y', labelcolor='teal')

    ax1.set_title(f'Прогноз расхода и фактический запас (тест {test_size} мес.)',
                  fontsize=13, fontweight='bold')
    ax1.set_xlabel('Дата')
    ax1.set_ylabel('Расход (шт)', color='blue', fontsize=10)
    ax1.tick_params(axis='x', rotation=45)
    ax1.grid(True, alpha=0.3)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = (ax1_stock.get_legend_handles_labels()
                       if stock_history is not None else ([], []))
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left', fontsize=8, ncol=2)

    #  График 2: столбцы по месяцам 
    ax2    = fig.add_subplot(gs[1, 0])
    x_pos  = np.arange(len(test_dates))
    width  = 0.18
    offset = -1.5

    ax2.bar(x_pos + width * offset, actual_values, width, label='Факт', color='green', alpha=0.7); offset += 1
    if xgb_pred   is not None: ax2.bar(x_pos + width*offset, xgb_pred,    width, label='XGBoost',   color='red',    alpha=0.7); offset += 1
    if sarima_ok:               ax2.bar(x_pos + width*offset, sarima_pred,  width, label='SARIMA',    color='orange', alpha=0.7); offset += 1
    if arima_pred is not None:  ax2.bar(x_pos + width*offset, arima_pred,   width, label='ARIMA',     color='purple', alpha=0.7); offset += 1
    if ag_pred    is not None:  ax2.bar(x_pos + width*offset, ag_pred,      width, label='AutoGluon', color='brown',  alpha=0.7)

    ax2.set_title('Сравнение по месяцам', fontsize=12, fontweight='bold')
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([d.strftime('%m.%Y') for d in test_dates])
    ax2.set_ylabel('Расход (шт)')
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3, axis='y')

    #  График 3: абсолютные ошибки 
    ax3 = fig.add_subplot(gs[1, 1])
    if xgb_pred   is not None: ax3.plot(test_dates, np.abs(xgb_pred   - actual_values), 'o-', color='red',    linewidth=2, marker='s', label='XGBoost')
    if sarima_ok:               ax3.plot(test_dates, np.abs(sarima_pred - actual_values), 'o-', color='orange', linewidth=2, marker='^', label='SARIMA')
    if arima_pred is not None:  ax3.plot(test_dates, np.abs(arima_pred  - actual_values), 'o-', color='purple', linewidth=2, marker='d', label='ARIMA')
    if ag_pred    is not None:  ax3.plot(test_dates, np.abs(ag_pred     - actual_values), 'o-', color='brown',  linewidth=2, marker='v', label='AutoGluon')

    ax3.set_title('Абсолютные ошибки прогнозов (шт)', fontsize=12, fontweight='bold')
    ax3.set_ylabel('|Ошибка| (шт)')
    ax3.legend(fontsize=8)
    ax3.grid(True, alpha=0.3)
    ax3.tick_params(axis='x', rotation=45)

    #  График 4: таблица метрик 
    ax4 = fig.add_subplot(gs[2, :])
    ax4.axis('off')

    metrics_sorted = metrics_df.sort_values('RMSE (шт)')

    col_labels = ['Модель', 'RMSE (шт)', 'MAE (шт)']

    table_data = [
        [r['Модель'], f"{r['RMSE (шт)']:,.0f}", f"{r['MAE (шт)']:,.0f}"]
        for _, r in metrics_sorted.iterrows()
    ]

    n_cols = len(col_labels)
    col_widths = [0.3, 0.2, 0.2]

    tbl = ax4.table(cellText=table_data,
                    colLabels=col_labels,
                    cellLoc='center', loc='center',
                    colWidths=col_widths)
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(11)
    tbl.scale(1.2, 1.8)

    medal = {1: '#FFD700', 2: '#C0C0C0', 3: '#CD7F32'}
    for (row, col), cell in tbl.get_celld().items():
        if row == 0:
            cell.set_facecolor('#4472C4')
            cell.set_text_props(weight='bold', color='white')
        elif row in medal:
            cell.set_facecolor(medal[row])
        elif row % 2 == 0:
            cell.set_facecolor('#D9E1F2')
        else:
            cell.set_facecolor('#FFFFFF')

    ax4.set_title('Метрики качества', fontsize=12, fontweight='bold', pad=15)

    plot_path = os.path.join(PLOTS_DIR, f"forecast_test{test_size}.png")
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"  [Plot] Сохранён: {plot_path}")
    plt.show()


#  Основной цикл 

def evaluate_on_test_sizes(file_path, test_sizes=[1, 2, 3, 4, 5, 6]):
    df = load_and_prepare_data(file_path)
    if df is None or len(df) == 0:
        return

    results_summary = []

    for test_size in test_sizes:
        print(f"\n=== Тестовый период: {test_size} мес. ===")
        if len(df) < test_size + 12:
            continue

        actual_values = df['Расход'].values[-test_size:]
        history       = df['Расход']
        test_dates    = df.index[-test_size:]

        xgb_result = train_xgboost(df, test_size=test_size)
        xgb_pred   = xgb_result[0] if xgb_result[0] is not None else None
        if xgb_result[0] is not None:
            actual_values, history, test_dates = xgb_result[1], xgb_result[2], xgb_result[3]

        sarima_result = train_sarima(df, test_size=test_size)
        sarima_pred   = sarima_result[0] if sarima_result[0] is not None else None
        if sarima_result[0] is not None:
            actual_values, test_dates = sarima_result[1], sarima_result[3]

        arima_result = train_arima(df, test_size=test_size)
        arima_pred   = arima_result[0] if arima_result[0] is not None else None
        if arima_result[0] is not None:
            actual_values, test_dates = arima_result[1], arima_result[3]

        ag_result = train_autogluon(df, test_size=test_size, time_limit=60)
        ag_pred   = ag_result[0] if ag_result[0] is not None else None
        if ag_result[0] is not None:
            actual_values, test_dates = ag_result[1], ag_result[3]

        metrics_list = []
        for pred, name in [(xgb_pred, 'XGBoost'), (sarima_pred, 'SARIMA'),
                           (arima_pred, 'ARIMA'), (ag_pred, 'AutoGluon')]:
            if pred is not None:
                m = calculate_metrics(actual_values, pred, name)
                if m:
                    metrics_list.append(m)

        if metrics_list:
            metrics_df     = pd.DataFrame(metrics_list)
            metrics_sorted = metrics_df.sort_values('RMSE (шт)')

            results_summary.append({
                'Тестовый период (мес)': test_size,
                'Лучшая модель':         metrics_sorted.iloc[0]['Модель'],
                'Лучший RMSE (шт)':      metrics_sorted.iloc[0]['RMSE (шт)']
            })

            plot_results(
                history, actual_values,
                xgb_pred, sarima_pred, arima_pred, ag_pred,
                test_dates, metrics_sorted, test_size,
                stock_history=df['Запас'] if 'Запас' in df.columns else None
            )

    # Сводная таблица
    if results_summary:
        summary_df = pd.DataFrame(results_summary)
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.axis('off')

        tbl = ax.table(
            cellText=[[r['Тестовый период (мес)'], r['Лучшая модель'],
                        f"{r['Лучший RMSE (шт)']:,.0f}"]
                       for _, r in summary_df.iterrows()],
            colLabels=['Тестовый период (мес)', 'Лучшая модель', 'Лучший RMSE (шт)'],
            cellLoc='center', loc='center',
            colWidths=[0.3, 0.4, 0.3]
        )
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(12)
        tbl.scale(1.2, 1.6)
        for (row, col), cell in tbl.get_celld().items():
            if row == 0:
                cell.set_facecolor('#4472C4')
                cell.set_text_props(weight='bold', color='white')
            elif row % 2 == 0:
                cell.set_facecolor('#D9E1F2')
            else:
                cell.set_facecolor('#FFFFFF')

        ax.set_title('Сводка результатов', fontsize=14, fontweight='bold', pad=20)
        plt.tight_layout()
        summary_path = os.path.join(PLOTS_DIR, "summary_table.png")
        plt.savefig(summary_path, dpi=150, bbox_inches='tight')
        print(f"\n[Plot] Сводная таблица сохранена: {summary_path}")
        plt.show()


def main(file_path):
    evaluate_on_test_sizes(file_path)


if __name__ == "__main__":
    file_path = "data.csv"
    main(file_path)