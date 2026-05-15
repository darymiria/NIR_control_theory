# -*- coding: utf-8 -*-

import argparse
import re
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import warnings
warnings.filterwarnings('ignore')

#пропуски показаний gps для каждого заезда
GAPS_PER_DRIVE = {
    1: [(25, 35),
        (60, 67),
        (85, 97)],

    2: [(25, 40),
        (75, 83),
        (110, 122),
        (160, 178),
        (200, 210)],

    3: [(30, 42),
        (85, 95),
        (120, 135),
        (148, 156)],

    4: [(20, 30),
        (60, 68),
        (90, 105),
        (110, 122)],

    5: [(20, 33),
        (70, 79),
        (95, 109),
        (113, 123)],
}
#скользящее среднее для каждого из заездов
SMOOTH_S_PER_DRIVE = {
    1: 2.0,
    2: 2.0,
    3: 4.0,
    4: 2.0,
    5: 2.0,
}

POSTFILTER_WINDOW = 5


def read_gps(path: Path) -> pd.DataFrame:
    df = pd.read_excel(path, header=None, engine='calamine')
    rec = []
    pattern = re.compile(
        r"\$GNRMC,([^,]+),A,([^,]+),([NS]),([^,]+),([EW]),([^,]*),"
    )
    for v in df.iloc[:, 0].astype(str):
        m = pattern.search(v)
        if not m:
            continue
        tu, lat_r, lat_d, lon_r, lon_d, sp = m.groups()
        try:
            h, mi, s = int(tu[0:2]), int(tu[2:4]), float(tu[4:])
            v_ms = float(sp) * 0.514444 if sp else 0.0   # 1 узел = 0.514444 м/с
            rec.append((h * 3600 + mi * 60 + s, v_ms))
        except ValueError:
            pass
    g = pd.DataFrame(rec, columns=['t', 'v'])
    g['t_rel'] = g['t'] - g['t'].iloc[0]
    return g

def read_bins_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep=';', decimal=',')

def find_gps_file(data_dir: Path, drive_num: int) -> Path:
    candidates = [data_dir / f'GPS_{drive_num}.xlsx',
                  data_dir / f'GPS_{drive_num}_30_s_d.xlsx']
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(f"Не найден GPS-файл для заезда {drive_num}")


def integrate_bins_speed(a_x_raw, bias, rate, smooth_window_s=2.0):
    dt = 1.0 / rate
    N = len(a_x_raw)
    t_bins = np.arange(N) * dt
    a_filt = (pd.Series(a_x_raw - bias)
              .rolling(int(rate * smooth_window_s),
                       center=True, min_periods=1)
              .mean().values)
    v_bins = np.cumsum(a_filt) * dt
    return t_bins, a_filt, v_bins


def resample_to_gps(t_bins, signal, t_gps, half_window=0.5):
    out = np.zeros(len(t_gps))
    for i, tg in enumerate(t_gps):
        m = (t_bins >= tg - half_window) & (t_bins < tg + half_window)
        if m.any():
            out[i] = signal[m].mean()
    return out

def prepare_drive(drive_num: int, data_dir: Path) -> dict:
    bd = read_bins_csv(data_dir / f'BINS_DRIVE_MASL_0000_0000_{drive_num}.csv')
    bs = read_bins_csv(data_dir / f'BINS_STOP_MASL_0000_0000_{drive_num}.csv')
    g  = read_gps(find_gps_file(data_dir, drive_num))

    bias_x = bs['X_ACCL (32 bit)'].mean()
    T = g.t_rel.iloc[-1]
    N = len(bd)
    rate = N / T

    a_raw = bd['X_ACCL (32 bit)'].values
    t_bins, a_filt, v_bins = integrate_bins_speed(
        a_raw, bias_x, rate,
        smooth_window_s=SMOOTH_S_PER_DRIVE.get(drive_num, 2.0)
    )

    t_1hz = g.t_rel.values
    v_bins_1hz = resample_to_gps(t_bins, v_bins, t_1hz)
    a_filt_1hz = resample_to_gps(t_bins, a_filt, t_1hz)
    dV_true = v_bins_1hz - g.v.values

    gaps = GAPS_PER_DRIVE[drive_num]
    gap_mask = np.zeros(len(t_1hz), dtype=bool)
    for t0, t1 in gaps:
        gap_mask |= (t_1hz >= t0) & (t_1hz < t1)

    return {
        'drive_num': drive_num,
        'rate': rate, 'bias_x': bias_x,
        't_bins': t_bins, 'a_raw': a_raw, 'a_filt': a_filt,
        't_1hz': t_1hz, 'v_bins_1hz': v_bins_1hz,
        'a_filt_1hz': a_filt_1hz, 'v_gps': g.v.values,
        'dV_true': dV_true,
        'gaps': gaps, 'gap_mask': gap_mask,
        'train_mask': ~gap_mask,
    }

#составление признаков для обучения модели
def build_features(d: dict) -> np.ndarray:
    s_bins_1hz = np.cumsum(d['v_bins_1hz'])    # пройденный путь по БИНС
    return np.column_stack([
        d['t_1hz'],
        d['v_bins_1hz'],
        d['a_filt_1hz'],
        d['t_1hz'] ** 2,
        d['v_bins_1hz'] ** 2,
        d['t_1hz'] * d['v_bins_1hz'],
        s_bins_1hz,
        d['a_filt_1hz'] * d['v_bins_1hz'],
    ])


#     y = a0 + a1·xi + a2·xj + a3·xi·xj + a4·xi² + a5·xj²

def _fit_partial(xi, xj, y, lam):
    F = np.column_stack([np.ones_like(xi), xi, xj, xi * xj,
                          xi * xi, xj * xj])
    A = F.T @ F + lam * np.eye(F.shape[1])
    return np.linalg.solve(A, F.T @ y)


def _eval_partial(xi, xj, c):
    return (c[0] + c[1] * xi + c[2] * xj + c[3] * xi * xj
            + c[4] * xi ** 2 + c[5] * xj ** 2)


def gmdh_fit_predict(X_train, y_train, X_all,
                     max_layers=3, keep=12, val_share=0.5,
                     lam=5.0, seed=42):
    n = len(y_train)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    nv = int(n * val_share)
    val_idx, tr_idx = idx[:nv], idx[nv:]

    cur_tr  = [X_train[:, j].astype(float) for j in range(X_train.shape[1])]
    cur_all = [X_all[:, j].astype(float)   for j in range(X_all.shape[1])]

    best_pred, best_crit = None, np.inf
    history = []

    for layer in range(max_layers):
        candidates = []
        for i, j in combinations(range(len(cur_tr)), 2):
            xi_tr, xj_tr = cur_tr[i], cur_tr[j]
            c = _fit_partial(xi_tr[tr_idx], xj_tr[tr_idx],
                             y_train[tr_idx], lam=lam)
            yp_val = _eval_partial(xi_tr[val_idx], xj_tr[val_idx], c)
            crit = float(np.sqrt(np.mean((y_train[val_idx] - yp_val) ** 2)))
            yp_tr_all  = _eval_partial(xi_tr, xj_tr, c)
            yp_all_all = _eval_partial(cur_all[i], cur_all[j], c)
            candidates.append((crit, yp_tr_all, yp_all_all))

        candidates.sort(key=lambda x: x[0])
        top = candidates[:keep]
        history.append(top[0][0])
        if top[0][0] < best_crit:
            best_crit, best_pred = top[0][0], top[0][2].copy()
        if layer >= 2 and history[-1] >= history[-2]:
            break
        cur_tr  = [c[1] for c in top]
        cur_all = [c[2] for c in top]

    return best_pred, best_crit, history


def metrics(y_true, y_pred):
    err = y_true - y_pred
    return {
        'RMSE': float(np.sqrt(np.mean(err ** 2))),
        'MAE':  float(np.mean(np.abs(err))),
    }

import matplotlib as mpl
mpl.rcParams.update({
    'font.family':       'serif',
    'font.serif':        ['Times New Roman', 'DejaVu Serif'],
    'font.size':         14,
    'axes.titlesize':    14,
    'axes.labelsize':    14,
    'xtick.labelsize':   12,
    'ytick.labelsize':   12,
    'legend.fontsize':   12,
    'figure.titlesize':  14,
})


def shade_gaps(ax, gaps, color='#fff2cc', alpha=0.85, label=None):
    for i, (t0, t1) in enumerate(gaps):
        ax.axvspan(t0, t1, color=color, alpha=alpha,
                   label=label if i == 0 else None, zorder=0)


def _split_pred_continuous(t, pred, gap_mask, gaps):
    pred_tr = np.full_like(pred, np.nan, dtype=float)
    pred_gp = np.full_like(pred, np.nan, dtype=float)
    pred_tr[~gap_mask] = pred[~gap_mask]
    pred_gp[gap_mask]  = pred[gap_mask]

    for t0, t1 in gaps:
        i_start = int(np.argmin(np.abs(t - t0)))
        i_end   = int(np.argmin(np.abs(t - t1)))
        if i_start - 1 >= 0:
            pred_gp[i_start - 1] = pred[i_start - 1]
        if i_end < len(t):
            pred_gp[i_end] = pred[i_end]
    return pred_tr, pred_gp


def plot_drive_panel(d: dict, pred: np.ndarray, save_to: Path,
                     title_prefix: str, rmse_tr: float, rmse_gp: float):
    fig, axes = plt.subplots(3, 1, figsize=(13, 12), sharex=False)
    fig.subplots_adjust(hspace=0.65)

    #БИНС
    ax = axes[0]
    ax.plot(d['t_bins'], d['a_raw'], color='gray',
            linewidth=0.3, alpha=0.5, label='X_ACCL сырой')
    ax.plot(d['t_bins'], d['a_filt'] + d['bias_x'], color='m',
            linewidth=1.0, label='X_ACCL сглаженный')
    ax.set_xlabel('Время t, с')
    ax.set_ylabel('Кажущееся ускорение $a_x$, м/с²')
    ax.set_title(f'{title_prefix} — исходные данные БИНС (кажущееся ускорение по оси X)')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.22),
              ncol=2, frameon=True)
    ax.grid(True)

    #GPS с пропусками
    ax = axes[1]
    shade_gaps(ax, d['gaps'], color='#dddddd', alpha=0.7, label='Пропуск GPS')
    v_show = d['v_gps'].copy(); v_show[d['gap_mask']] = np.nan
    ax.plot(d['t_1hz'], v_show, 'b-', linewidth=1.6, label='Скорость по GPS')
    ax.set_xlabel('Время t, с')
    ax.set_ylabel('Скорость $v_{GPS}$, м/с')
    ax.set_title(f'{title_prefix} — скорость по данным GPS с искусственными пропусками')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.22),
              ncol=2, frameon=True)
    ax.grid(True)

    #Модель МГУА
    ax = axes[2]
    shade_gaps(ax, d['gaps'], color='#fff2cc', alpha=0.85,
               label='Зона прогноза (GPS отсутствует)')
    ax.plot(d['t_1hz'], d['dV_true'], 'b-', linewidth=1.5,
            label='$\\delta V$ истинная (эталон по GPS)')

    pred_tr, pred_gp = _split_pred_continuous(
        d['t_1hz'], pred, d['gap_mask'], d['gaps']
    )
    ax.plot(d['t_1hz'], pred_tr, 'r-', linewidth=1.3,
            alpha=0.9, label='Модель МГУА (участок обучения)')
    ax.plot(d['t_1hz'], pred_gp, color='darkorange', linewidth=2.6,
            label='Модель МГУА (участок прогноза)')

    ax.axhline(0, color='k', linewidth=0.4)
    ax.set_xlabel('Время t, с')
    ax.set_ylabel('Ошибка скорости $\\delta V$, м/с')
    ax.set_title(
        f'{title_prefix} — математическая модель ошибки ИНС (МГУА).\n'
        f'RMSE обуч. = {rmse_tr:.2f} м/с,   RMSE прогноз = {rmse_gp:.2f} м/с'
    )
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.22),
              ncol=2, frameon=True)
    ax.grid(True)

    plt.savefig(save_to, dpi=130, bbox_inches='tight')
    plt.close()


def plot_summary(drives, preds, save_to):
    fig, axes = plt.subplots(5, 1, figsize=(13, 18), sharex=False)
    fig.subplots_adjust(hspace=0.65)
    legend_added = False
    for ax, k in zip(axes, sorted(drives.keys())):
        d = drives[k]; pred = preds[k]
        shade_gaps(ax, d['gaps'], color='#fff2cc',
                   label='Зона прогноза' if not legend_added else None)
        ax.plot(d['t_1hz'], d['dV_true'], 'b-', linewidth=1.3,
                label='$\\delta V$ истинная' if not legend_added else None)

        pred_tr, pred_gp = _split_pred_continuous(
            d['t_1hz'], pred, d['gap_mask'], d['gaps']
        )
        ax.plot(d['t_1hz'], pred_tr, 'r-', linewidth=1.1,
                alpha=0.9, label='МГУА (обучение)' if not legend_added else None)
        ax.plot(d['t_1hz'], pred_gp, color='darkorange', linewidth=2.3,
                label='МГУА (прогноз)' if not legend_added else None)
        ax.axhline(0, color='k', linewidth=0.4)
        ax.set_ylabel(f'Заезд {k}\n$\\delta V$, м/с')
        ax.set_title(f'Заезд {k}: ошибка ИНС и модель МГУА')
        ax.grid(True)
        if not legend_added:
            ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.28),
                      ncol=4, frameon=True, fontsize=11)
            legend_added = True

    axes[-1].set_xlabel('Время t, с')
    fig.suptitle('Математические модели ошибок ИНС методом МГУА — 5 заездов',
                 fontsize=14)
    plt.savefig(save_to, dpi=130, bbox_inches='tight')
    plt.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=str, default='.',
                        help='Папка с BINS_*.csv и GPS_*.xlsx')
    parser.add_argument('--out-dir', type=str, default='./out',
                        help='Куда сохранять результаты')
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    print("Подготовка данных:")
    drives = {}
    for k in range(1, 6):
        d = prepare_drive(k, data_dir)
        drives[k] = d
        print(f"  #{k}: T={d['t_1hz'][-1]:.0f} с,  "
              f"частота={d['rate']:.1f} Гц,  "
              f"bias={d['bias_x']:+.4f},  "
              f"пропуски: {d['gaps']}")

    print("\nИндивидуальные модели МГУА:")
    all_metrics = []
    preds = {}
    for k, d in drives.items():
        X = build_features(d)
        mu  = X[d['train_mask']].mean(axis=0)
        sig = X[d['train_mask']].std(axis=0) + 1e-12
        Xn  = (X - mu) / sig

        pred, crit, hist = gmdh_fit_predict(
            Xn[d['train_mask']], d['dV_true'][d['train_mask']], Xn,
            max_layers=3, keep=12, lam=5.0
        )
        if POSTFILTER_WINDOW > 1:
            pred = pd.Series(pred).rolling(
                POSTFILTER_WINDOW, center=True, min_periods=1
            ).mean().values

        m_tr = metrics(d['dV_true'][d['train_mask']],
                       pred[d['train_mask']])
        m_gp = metrics(d['dV_true'][d['gap_mask']],
                       pred[d['gap_mask']])
        all_metrics.append({
            'заезд': k,
            'RMSE_обуч':    m_tr['RMSE'], 'MAE_обуч':    m_tr['MAE'],
            'RMSE_прогноз': m_gp['RMSE'], 'MAE_прогноз': m_gp['MAE'],
        })
        preds[k] = pred
        plot_drive_panel(
            d, pred,
            save_to=out_dir / f'drive{k}.png',
            title_prefix=f'Заезд {k}',
            rmse_tr=m_tr['RMSE'], rmse_gp=m_gp['RMSE'],
        )
        print(f"  #{k}: RMSE обуч.= {m_tr['RMSE']:.3f},  "
              f"RMSE прогноз= {m_gp['RMSE']:.3f}")

    plot_summary(drives, preds, save_to=out_dir / 'summary.png')

    df = pd.DataFrame(all_metrics)
    df.to_csv(out_dir / 'metrics_summary.csv',
              index=False, encoding='utf-8-sig')
    print("\nСводная таблица метрик:")
    print(df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == '__main__':
    main()