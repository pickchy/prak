import io
import warnings
warnings.filterwarnings('ignore')

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from prak import (
    load_and_prepare_data,
    adf_stationarity_test,
    train_xgboost,
    train_sarima,
    train_arima,
    train_autogluon,
    calculate_metrics,
    # Модификации XGBoost для устойчивости к шумам и аномалиям
    train_xgboost_regularized,
    train_xgboost_isoforest,
    train_xgboost_modified,
    run_modification_experiment,
    calculate_metrics_extended,
)

st.set_page_config(page_title='Прогноз расхода', layout='wide')
st.title('📦 Прогноз расхода товара')
st.markdown('Загрузите CSV-файл с колонками: **Дата, Артикул, Склад, Приход, Расход, Запас**')


# ─── Загрузка файла ─────────────────────────────────────────────────────────

uploaded = st.file_uploader('Выберите CSV-файл', type='csv')

if uploaded is None:
    st.info('Загрузите файл чтобы начать анализ.')
    st.stop()

# Сохраняем во временный файл чтобы передать в load_and_prepare_data
import tempfile, os
with tempfile.NamedTemporaryFile(delete=False, suffix='.csv') as tmp:
    tmp.write(uploaded.read())
    tmp_path = tmp.name

try:
    df = load_and_prepare_data(tmp_path)
finally:
    os.unlink(tmp_path)

if df is None or len(df) == 0:
    st.error('Не удалось загрузить данные. Проверьте формат файла.')
    st.stop()

st.success(f'Загружено {len(df)} месяцев данных: {df.index[0].strftime("%m.%Y")} — {df.index[-1].strftime("%m.%Y")}')

with st.expander('Просмотр данных'):
    st.dataframe(df.style.format('{:,.0f}'), use_container_width=True)


# ─── Проверка стационарности (тест Дики–Фуллера) ──────────────────────────────

with st.expander('📈 Проверка стационарности (тест Дики–Фуллера)'):
    st.caption(
        'Расширенный тест Дики–Фуллера (ADF) проверяет, является ли ряд расхода '
        'стационарным. Нулевая гипотеза — ряд нестационарен (имеет единичный '
        'корень). Если p-value < 0.05, гипотеза отвергается и ряд считается '
        'стационарным. Ряд последовательно дифференцируется до достижения '
        'стационарности — это даёт рекомендуемый порядок интегрирования d '
        'для моделей ARIMA и SARIMA.'
    )
    adf_res = adf_stationarity_test(df['Расход'])
    if adf_res['steps']:
        adf_table = pd.DataFrame(adf_res['steps']).rename(columns={
            'd':             'd (число дифф.)',
            'statistic':     'ADF-статистика',
            'p_value':       'p-value',
            'used_lag':      'Лаги',
            'n_obs':         'Наблюдений',
            'crit_1%':       'Крит. 1%',
            'crit_5%':       'Крит. 5%',
            'crit_10%':      'Крит. 10%',
            'is_stationary': 'Стационарен',
        })
        st.dataframe(
            adf_table.style.format({
                'ADF-статистика': '{:.4f}',
                'p-value':        '{:.4f}',
                'Крит. 1%':       '{:.4f}',
                'Крит. 5%':       '{:.4f}',
                'Крит. 10%':      '{:.4f}',
            }),
            use_container_width=True
        )
        if adf_res['is_stationary']:
            st.success(
                'Исходный ряд стационарен (p-value < 0.05). '
                'Дифференцирование не требуется: d = 0.'
            )
        else:
            st.info(
                f'Исходный ряд нестационарен. После {adf_res["d"]}-кратного '
                f'дифференцирования ряд становится стационарным. '
                f'Рекомендуемый порядок интегрирования: d = {adf_res["d"]}.'
            )
    else:
        st.warning('Не удалось выполнить тест: слишком короткий ряд.')


# ─── Настройки ──────────────────────────────────────────────────────────────

st.sidebar.header('⚙️ Настройки')

max_test = min(6, len(df) - 12)
if max_test < 1:
    st.error('Недостаточно данных (нужно минимум 13 месяцев).')
    st.stop()

test_sizes = st.sidebar.multiselect(
    'Тестовые периоды (мес.)',
    options=list(range(1, max_test + 1)),
    default=list(range(1, min(4, max_test + 1))),
    help='Сколько последних месяцев из данных «спрятать» от моделей и '
         'использовать для проверки прогноза. Можно выбрать несколько — '
         'тогда анализ проведётся по каждому варианту, чтобы оценить '
         'устойчивость моделей на разной длине прогноза.'
)

use_xgb = st.sidebar.checkbox(
    'XGBoost', value=True,
    help='Градиентный бустинг над деревьями решений. Универсальная и '
         'быстрая модель, хорошо работает на табличных данных с большим '
         'количеством признаков.'
)
use_sar = st.sidebar.checkbox(
    'SARIMA', value=True,
    help='Сезонная ARIMA — статистическая модель временных рядов, '
         'учитывающая сезонность (например, годовую). Хороша для '
         'данных с чёткой повторяющейся структурой.'
)
use_ar = st.sidebar.checkbox(
    'ARIMA', value=True,
    help='Классическая модель авторегрессии без явного учёта сезонности. '
         'Подходит для коротких рядов и трендовых данных.'
)
use_ag = st.sidebar.checkbox(
    'AutoGluon', value=True,
    help='Автоматическая платформа от Amazon: сама подбирает и комбинирует '
         'несколько моделей прогноза временных рядов (ETS, Theta, Naive, '
         'табличные ML). Часто даёт лучший результат, но требует времени.'
)
ag_limit = st.sidebar.slider(
    'AutoGluon time_limit (сек)', 10, 120, 60,
    help='Сколько секунд AutoGluon может потратить на обучение. '
         'Больше времени → лучше точность, но дольше анализ.'
)

st.sidebar.markdown('---')
st.sidebar.markdown('### 🛠️ Модификации XGBoost')
st.sidebar.caption(
    'Дополнительные варианты XGBoost, повышающие устойчивость к шумам '
    'и выбросам в данных продаж.'
)

use_xgb_reg = st.sidebar.checkbox(
    'XGBoost + L1/L2/gamma',
    value=False,
    help='XGBoost со штрафами за сложность модели (регуляризация). '
         'L1 (Лассо) обнуляет малозначимые веса, L2 (Гребень) сглаживает их, '
         'gamma запрещает рост дерева при незначительном приросте качества. '
         'Помогает против переобучения, но на зашумлённых данных продаж '
         'часто, наоборот, ухудшает прогноз.'
)

use_xgb_iso = st.sidebar.checkbox(
    'XGBoost + IsolationForest',
    value=False,
    help='XGBoost, в котором каждой строке данных алгоритм Isolation Forest '
         'присваивает оценку «насколько эта точка похожа на аномалию». '
         'Аномальные строки получают меньший вес при обучении — модель '
         'меньше реагирует на выбросы, но не теряет информацию (как при '
         'простом удалении).'
)

use_xgb_cv = st.sidebar.checkbox(
    'XGBoost + CV',
    value=False,
    help='XGBoost с подбором гиперпараметров через кросс-валидацию с '
         'расширяющимся окном (без взвешивания аномалий). Позволяет '
         'оценить вклад именно кросс-валидации отдельно от Isolation '
         'Forest.'
)

use_xgb_mod = st.sidebar.checkbox(
    'XGBoost + IsoForest + CV (итог)',
    value=True,
    help='Итоговая модель: объединяет взвешивание аномалий через '
         'Isolation Forest и кросс-валидацию с расширяющимся окном для подбора '
         'гиперпараметров. На практике — самый надёжный вариант XGBoost.'
)

run_full_exp = st.sidebar.checkbox(
    'Сравнить все модификации (таблица)',
    value=False,
    help='Запускает все модификации XGBoost подряд и выводит сравнительную '
         'таблицу с метриками RMSE, MAE и R². Удобно, чтобы понять, какая '
         'модификация даёт лучший результат на ваших данных. Модификации с '
         'Isolation Forest используют текущие значения power/bias, '
         'выставленные ниже. '
         'Учтите: это значительно увеличивает время анализа.'
)

st.sidebar.markdown('---')
st.sidebar.markdown('### ⚖️ Параметры взвешивания аномалий')
st.sidebar.caption(
    'Влияют только на модели «+ IsolationForest» и «итог».'
)

sig_power = st.sidebar.slider(
    'power (крутизна)',
    -10.0, 10.0, 2.0, step=0.5,
    help='Множитель оценки аномальности. Чем больше |power|, тем резче '
         'различаются веса нормальных и аномальных точек (модель сильнее '
         'игнорирует выбросы). Значения около 0 делают веса почти '
         'одинаковыми — взвешивание перестаёт работать. '
         'Отрицательные значения инвертируют логику. По умолчанию 2.0 — '
         'умеренное влияние.'
)

sig_bias = st.sidebar.slider(
    'bias (смещение)',
    -10.0, 10.0, 0.0, step=0.5,
    help='Сдвиг сигмоиды по горизонтали. Положительные значения '
         'смещают порог в сторону «всё более аномально» — больше точек '
         'получат низкий вес. Отрицательные, наоборот, делают модель '
         'более «доверчивой». 0 — нейтрально.'
)

run = st.sidebar.button('🚀 Запустить анализ', type='primary', use_container_width=True)

if not run:
    st.info('Настройте параметры и нажмите **Запустить анализ**.')
    st.stop()

if not test_sizes:
    st.warning('Выберите хотя бы один тестовый период.')
    st.stop()


# ─── Вспомогательная функция графика ────────────────────────────────────────

def make_figure(history, actual_values, xgb_pred, sarima_pred, arima_pred, ag_pred,
                test_dates, metrics_df, test_size, stock_history,
                xgb_reg_pred=None, xgb_iso_pred=None, xgb_mod_pred=None, xgb_cv_pred=None):

    train_mean = history.iloc[:-len(test_dates)].mean()
    train_std  = history.iloc[:-len(test_dates)].std()
    sarima_ok  = (sarima_pred is not None and
                  not np.any(np.abs(sarima_pred - train_mean) > train_std * 5))

    fig = plt.figure(figsize=(16, 12))
    gs  = fig.add_gridspec(3, 2, hspace=0.55, wspace=0.35)

    # ── График 1: расход + запас ─────────────────────────────────────────────
    ax1       = fig.add_subplot(gs[0, :])
    ax1_stock = ax1.twinx()

    train_history = history.iloc[:-len(test_dates)]
    ax1.plot(train_history.index, train_history.values,
             color='blue', linewidth=2, marker='o', markersize=3, label='Расход (история)')
    ax1.plot(test_dates, actual_values,
             color='green', linewidth=2, marker='o', markersize=7, label='Расход (факт)')

    if xgb_pred     is not None: ax1.plot(test_dates, xgb_pred,     color='red',      linestyle='--', lw=2, marker='s', ms=6, label='XGBoost')
    if sarima_ok:                 ax1.plot(test_dates, sarima_pred,  color='orange',   linestyle='--', lw=2, marker='^', ms=6, label='SARIMA')
    if arima_pred   is not None: ax1.plot(test_dates, arima_pred,   color='purple',   linestyle='--', lw=2, marker='d', ms=6, label='ARIMA')
    if ag_pred      is not None: ax1.plot(test_dates, ag_pred,      color='brown',    linestyle='--', lw=2, marker='v', ms=6, label='AutoGluon')
    if xgb_reg_pred is not None: ax1.plot(test_dates, xgb_reg_pred, color='magenta',  linestyle=':',  lw=2, marker='X', ms=6, label='XGB + L1/L2/γ')
    if xgb_iso_pred is not None: ax1.plot(test_dates, xgb_iso_pred, color='darkcyan', linestyle=':',  lw=2, marker='P', ms=6, label='XGB + IsoForest')
    if xgb_cv_pred  is not None: ax1.plot(test_dates, xgb_cv_pred,  color='dodgerblue', linestyle=':', lw=2, marker='D', ms=6, label='XGB + CV')
    if xgb_mod_pred is not None: ax1.plot(test_dates, xgb_mod_pred, color='black',    linestyle='-',  lw=2.5, marker='*', ms=10, label='XGB-Mod (итог)')

    ax1.axvline(x=train_history.index[-1], color='gray', linestyle=':', lw=1, alpha=0.7)

    if stock_history is not None:
        st_h = stock_history.iloc[:-len(test_dates)]
        sv = stock_history.iloc[-len(test_dates):]
        ax1_stock.plot(st_h.index, st_h.values, color='teal', lw=1.5, alpha=0.45, label='Запас (история)')
        ax1_stock.plot(sv.index, sv.values, color='teal', lw=2, marker='o', ms=5, alpha=0.9, label='Запас (факт)')
        ax1_stock.axhline(y=0, color='teal', linestyle='--', lw=0.8, alpha=0.4)
        ax1_stock.set_ylabel('Запас (шт)', color='teal', fontsize=10)
        ax1_stock.tick_params(axis='y', labelcolor='teal')

    ax1.set_title(f'Прогноз расхода и фактический запас — тест {test_size} мес.',
                  fontsize=13, fontweight='bold')
    ax1.set_ylabel('Расход (шт)', color='blue', fontsize=10)
    ax1.tick_params(axis='x', rotation=45)
    ax1.grid(True, alpha=0.3)

    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = (ax1_stock.get_legend_handles_labels() if stock_history is not None else ([], []))
    ax1.legend(l1 + l2, lb1 + lb2, loc='upper left', fontsize=8, ncol=2)

    # ── График 2: столбцы ───────────────────────────────────────────────────
    ax2  = fig.add_subplot(gs[1, 0])

    bars_to_draw = [('Факт', actual_values, 'green')]
    if xgb_pred     is not None: bars_to_draw.append(('XGBoost',     xgb_pred,     'red'))
    if sarima_ok:                 bars_to_draw.append(('SARIMA',      sarima_pred,  'orange'))
    if arima_pred   is not None: bars_to_draw.append(('ARIMA',       arima_pred,   'purple'))
    if ag_pred      is not None: bars_to_draw.append(('AutoGluon',   ag_pred,      'brown'))
    if xgb_reg_pred is not None: bars_to_draw.append(('XGB+L1/L2/γ', xgb_reg_pred, 'magenta'))
    if xgb_iso_pred is not None: bars_to_draw.append(('XGB+IsoFor',  xgb_iso_pred, 'darkcyan'))
    if xgb_cv_pred  is not None: bars_to_draw.append(('XGB+CV',      xgb_cv_pred,  'dodgerblue'))
    if xgb_mod_pred is not None: bars_to_draw.append(('XGB-Mod',     xgb_mod_pred, 'black'))

    xpos = np.arange(len(test_dates))
    n_bars = len(bars_to_draw)
    w = max(0.08, min(0.18, 0.9 / n_bars))
    start_off = -(n_bars - 1) / 2.0
    for i, (lbl, vals, clr) in enumerate(bars_to_draw):
        ax2.bar(xpos + w * (start_off + i), vals, w, label=lbl, color=clr, alpha=0.7)

    ax2.set_title('Сравнение по месяцам', fontsize=12, fontweight='bold')
    ax2.set_xticks(xpos)
    ax2.set_xticklabels([d.strftime('%m.%Y') for d in test_dates])
    ax2.set_ylabel('Расход (шт)')
    ax2.legend(fontsize=7, ncol=2)
    ax2.grid(True, alpha=0.3, axis='y')

    # ── График 3: ошибки ────────────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[1, 1])
    if xgb_pred     is not None: ax3.plot(test_dates, np.abs(xgb_pred     - actual_values), 'o-', color='red',      lw=2, marker='s', label='XGBoost')
    if sarima_ok:                 ax3.plot(test_dates, np.abs(sarima_pred  - actual_values), 'o-', color='orange',   lw=2, marker='^', label='SARIMA')
    if arima_pred   is not None: ax3.plot(test_dates, np.abs(arima_pred   - actual_values), 'o-', color='purple',   lw=2, marker='d', label='ARIMA')
    if ag_pred      is not None: ax3.plot(test_dates, np.abs(ag_pred      - actual_values), 'o-', color='brown',    lw=2, marker='v', label='AutoGluon')
    if xgb_reg_pred is not None: ax3.plot(test_dates, np.abs(xgb_reg_pred - actual_values), 'o-', color='magenta',  lw=2, marker='X', label='XGB+L1/L2/γ')
    if xgb_iso_pred is not None: ax3.plot(test_dates, np.abs(xgb_iso_pred - actual_values), 'o-', color='darkcyan', lw=2, marker='P', label='XGB+IsoFor')
    if xgb_cv_pred  is not None: ax3.plot(test_dates, np.abs(xgb_cv_pred  - actual_values), 'o-', color='dodgerblue', lw=2, marker='D', label='XGB+CV')
    if xgb_mod_pred is not None: ax3.plot(test_dates, np.abs(xgb_mod_pred - actual_values), 'o-', color='black',    lw=2.5, marker='*', label='XGB-Mod')
    ax3.set_title('Абсолютные ошибки (шт)', fontsize=12, fontweight='bold')
    ax3.set_ylabel('|Ошибка| (шт)')
    ax3.legend(fontsize=7, ncol=2)
    ax3.grid(True, alpha=0.3)
    ax3.tick_params(axis='x', rotation=45)

    # ── График 4: таблица метрик ────────────────────────────────────────────
    ax4 = fig.add_subplot(gs[2, :])
    ax4.axis('off')
    ms  = metrics_df.sort_values('RMSE (шт)')
    tbl = ax4.table(
        cellText=[[r['Модель'], f"{r['RMSE (шт)']:,.0f}", f"{r['MAE (шт)']:,.0f}"] for _, r in ms.iterrows()],
        colLabels=['Модель', 'RMSE (шт)', 'MAE (шт)'],
        cellLoc='center', loc='center', colWidths=[0.3, 0.2, 0.2]
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(11)
    tbl.scale(1.2, 1.8)
    medals = {1: '#FFD700', 2: '#C0C0C0', 3: '#CD7F32'}
    for (row, col), cell in tbl.get_celld().items():
        if row == 0:
            cell.set_facecolor('#4472C4'); cell.set_text_props(weight='bold', color='white')
        elif row in medals: cell.set_facecolor(medals[row])
        elif row % 2 == 0:  cell.set_facecolor('#D9E1F2')
        else:                cell.set_facecolor('#FFFFFF')
    ax4.set_title('Метрики качества', fontsize=12, fontweight='bold', pad=15)

    plt.tight_layout()
    return fig, sarima_ok


# ─── Основной цикл ──────────────────────────────────────────────────────────

all_summary = []

for test_size in sorted(test_sizes):
    st.markdown(f'---\n## Тестовый период: {test_size} мес.')

    if len(df) < test_size + 12:
        st.warning(f'Недостаточно данных для тестового периода {test_size} мес.')
        continue

    actual_values = df['Расход'].values[-test_size:]
    history       = df['Расход']
    test_dates    = df.index[-test_size:]

    col_status = st.empty()
    progress   = st.progress(0)
    step       = 0
    n_models   = sum([use_xgb, use_sar, use_ar, use_ag,
                      use_xgb_reg, use_xgb_iso, use_xgb_mod, use_xgb_cv])
    n_models   = max(n_models, 1)

    xgb_pred = sarima_pred = arima_pred = ag_pred = None
    xgb_reg_pred = xgb_iso_pred = xgb_mod_pred = xgb_cv_pred = None

    if use_xgb:
        col_status.info('⏳ XGBoost: подбор гиперпараметров...')
        r = train_xgboost(df, test_size=test_size)
        if r[0] is not None:
            xgb_pred, actual_values, history, test_dates = r[0], r[1], r[2], r[3]
        step += 1; progress.progress(step / n_models)

    if use_sar:
        col_status.info('⏳ SARIMA: перебор порядков...')
        r = train_sarima(df, test_size=test_size)
        if r[0] is not None:
            sarima_pred, actual_values, test_dates = r[0], r[1], r[3]
        step += 1; progress.progress(step / n_models)

    if use_ar:
        col_status.info('⏳ ARIMA: перебор порядков...')
        r = train_arima(df, test_size=test_size)
        if r[0] is not None:
            arima_pred, actual_values, test_dates = r[0], r[1], r[3]
        step += 1; progress.progress(step / n_models)

    if use_ag:
        col_status.info('⏳ AutoGluon: обучение...')
        r = train_autogluon(df, test_size=test_size, time_limit=ag_limit)
        if r[0] is not None:
            ag_pred, actual_values, test_dates = r[0], r[1], r[3]
        step += 1; progress.progress(step / n_models)

    # ── Модификации XGBoost ─────────────────────────────────────────────────
    if use_xgb_reg:
        col_status.info('⏳ XGBoost + L1/L2/gamma...')
        r = train_xgboost_regularized(df, test_size=test_size,
                                      reg_alpha=1.0, reg_lambda=1.0, gamma=1.0)
        if r[0] is not None:
            xgb_reg_pred, actual_values, test_dates = r[0], r[1], r[3]
        step += 1; progress.progress(step / n_models)

    if use_xgb_iso:
        col_status.info('⏳ XGBoost + IsolationForest (взвешивание аномалий)...')
        r = train_xgboost_isoforest(df, test_size=test_size,
                                    sigmoid_power=sig_power, sigmoid_bias=sig_bias)
        if r[0] is not None:
            xgb_iso_pred, actual_values, test_dates = r[0], r[1], r[3]
        step += 1; progress.progress(step / n_models)

    if use_xgb_cv:
        col_status.info('⏳ XGBoost + CV (кросс-валидация на расширяющемся окне)...')
        r = train_xgboost_modified(df, test_size=test_size,
                                   use_isoforest=False, use_cv=True,
                                   sigmoid_power=sig_power, sigmoid_bias=sig_bias)
        if r[0] is not None:
            xgb_cv_pred, actual_values, test_dates = r[0], r[1], r[3]
        step += 1; progress.progress(step / n_models)

    if use_xgb_mod:
        col_status.info('⏳ XGBoost + IsoForest + CV (итоговая модель)...')
        r = train_xgboost_modified(df, test_size=test_size,
                                   use_isoforest=True, use_cv=True,
                                   sigmoid_power=sig_power, sigmoid_bias=sig_bias)
        if r[0] is not None:
            xgb_mod_pred, actual_values, test_dates = r[0], r[1], r[3]
        step += 1; progress.progress(step / n_models)

    col_status.success('✅ Готово!')
    progress.empty()

    metrics_list = []
    for pred, name in [(xgb_pred, 'XGBoost'), (sarima_pred, 'SARIMA'),
                       (arima_pred, 'ARIMA'), (ag_pred, 'AutoGluon'),
                       (xgb_reg_pred, 'XGBoost + L1/L2/γ'),
                       (xgb_iso_pred, 'XGBoost + IsoForest'),
                       (xgb_cv_pred, 'XGBoost + CV'),
                       (xgb_mod_pred, 'XGBoost-Mod (итог)')]:
        if pred is not None:
            m = calculate_metrics(actual_values, pred, name)
            if m:
                metrics_list.append(m)

    if not metrics_list:
        st.warning('Ни одна модель не дала результат.')
        continue

    metrics_df_cur = pd.DataFrame(metrics_list).sort_values('RMSE (шт)')

    all_summary.append({
        'Тестовый период (мес)': test_size,
        'Лучшая модель':         metrics_df_cur.iloc[0]['Модель'],
        'Лучший RMSE (шт)':      metrics_df_cur.iloc[0]['RMSE (шт)']
    })

    fig, _ = make_figure(
        history, actual_values,
        xgb_pred, sarima_pred, arima_pred, ag_pred,
        test_dates, metrics_df_cur, test_size,
        stock_history=df['Запас'] if 'Запас' in df.columns else None,
        xgb_reg_pred=xgb_reg_pred,
        xgb_iso_pred=xgb_iso_pred,
        xgb_cv_pred=xgb_cv_pred,
        xgb_mod_pred=xgb_mod_pred,
    )
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    # Кнопка скачать PNG
    buf = io.BytesIO()
    fig2, _ = make_figure(
        history, actual_values,
        xgb_pred, sarima_pred, arima_pred, ag_pred,
        test_dates, metrics_df_cur, test_size,
        stock_history=df['Запас'] if 'Запас' in df.columns else None,
        xgb_reg_pred=xgb_reg_pred,
        xgb_iso_pred=xgb_iso_pred,
        xgb_cv_pred=xgb_cv_pred,
        xgb_mod_pred=xgb_mod_pred,
    )
    fig2.savefig(buf, format='png', dpi=150, bbox_inches='tight')
    plt.close(fig2)
    st.download_button(
        label=f'⬇️ Скачать график (тест {test_size} мес.)',
        data=buf.getvalue(),
        file_name=f'forecast_test{test_size}.png',
        mime='image/png'
    )

    # ── Сравнительный эксперимент по модификациям ───────────────────────
    if run_full_exp:
        with st.spinner(f'Эксперимент: сравнение всех модификаций (тест {test_size} мес.)...'):
            exp_df = run_modification_experiment(df, test_size=test_size,
                                                 sigmoid_power=sig_power,
                                                 sigmoid_bias=sig_bias)
        if exp_df is not None and len(exp_df) > 0:
            st.markdown('### 🧪 Сравнение модификаций XGBoost')
            st.markdown(
                'Для каждой модификации обучается модель XGBoost и считаются '
                'метрики на одном и том же тестовом периоде — чтобы было видно, '
                'какая модификация даёт лучший прогноз именно на ваших данных.'
            )
            exp_df_sorted = exp_df.sort_values('RMSE (шт)')
            st.dataframe(
                exp_df_sorted.style.format({
                    'RMSE (шт)': '{:,.2f}',
                    'MAE (шт)':  '{:,.2f}',
                }),
                use_container_width=True
            )

            # CSV-выгрузка эксперимента
            buf_exp = io.BytesIO()
            exp_df_sorted.to_csv(buf_exp, index=False, encoding='utf-8-sig')
            st.download_button(
                f'⬇️ Скачать таблицу эксперимента (тест {test_size} мес.)',
                data=buf_exp.getvalue(),
                file_name=f'experiment_test{test_size}.csv',
                mime='text/csv',
                key=f'exp_{test_size}'
            )


# ─── Сводная таблица ────────────────────────────────────────────────────────

if all_summary:
    st.markdown('---\n## Сводка по всем периодам')
    summary_df = pd.DataFrame(all_summary)
    st.dataframe(
        summary_df.style
            .format({'Лучший RMSE (шт)': '{:,.0f}'})
            .set_properties(**{'text-align': 'center'}),
        use_container_width=True
    )

    buf = io.BytesIO()
    summary_df.to_csv(buf, index=False, encoding='utf-8-sig')
    st.download_button(
        '⬇️ Скачать сводку (CSV)',
        data=buf.getvalue(),
        file_name='summary.csv',
        mime='text/csv'
    )