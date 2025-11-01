import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import NearestNeighbors, LocalOutlierFactor
import matplotlib.pyplot as plt


def _ensure_dir_for(path: str):
    d = os.path.dirname(path)
    if d and not os.path.exists(d):
        os.makedirs(d, exist_ok=True)


def iqr_anomaly(df: pd.DataFrame, xcol: str, ycol: str, k: float = 1.5, fname_png: str = None, fname_csv: str = None) -> pd.DataFrame:
    # 使用 log-space 残差
    x = np.log1p(df[xcol].values).reshape(-1, 1)
    y = np.log1p(df[ycol].values)
    model = LinearRegression().fit(x, y)
    y_pred = model.predict(x)
    res = y - y_pred

    q1 = np.percentile(res, 25)
    q3 = np.percentile(res, 75)
    iqr = q3 - q1
    lower = q1 - k * iqr
    upper = q3 + k * iqr

    mask = (res < lower) | (res > upper)
    anomalies = df.loc[mask].copy().reset_index(drop=True)
    anomalies["residual"] = res[mask]
    anomalies["iqr_lower"] = lower
    anomalies["iqr_upper"] = upper

    if fname_csv:
        _ensure_dir_for(fname_csv)
        anomalies.to_csv(fname_csv, index=False, encoding="utf-8-sig")

    if fname_png:
        _ensure_dir_for(fname_png)
        plt.figure(figsize=(8, 6))
        plt.hexbin(df[xcol].values, df[ycol].values, gridsize=60, cmap="Blues")
        if anomalies.shape[0] > 0:
            plt.scatter(anomalies[xcol].values, anomalies[ycol].values, color="red", s=30, label="anomaly")
            plt.legend()
        plt.xlabel(xcol)
        plt.ylabel(ycol)
        plt.title(f"IQR Anomalies ({ycol} vs {xcol})")
        plt.tight_layout()
        plt.savefig(fname_png, dpi=160)
        plt.show()

    return anomalies


def knn_anomaly(df: pd.DataFrame, xcol: str, ycol: str, n_neighbors: int = 5, contamination: float = 0.01, fname_png: str = None, fname_csv: str = None) -> pd.DataFrame:
    # 在 log-space 上计算 kNN 距离
    X = np.vstack([np.log1p(df[xcol].values), np.log1p(df[ycol].values)]).T
    nbrs = NearestNeighbors(n_neighbors=n_neighbors + 1).fit(X)
    distances, indices = nbrs.kneighbors(X)
    # distances[:,0] == 0 (self), 用第 k+1 个邻居距离
    kth_dist = distances[:, -1]
    # 以距离为异常分数，选择最高的 contamination 比例为异常
    n_anom = max(1, int(len(df) * contamination))
    idx_sorted = np.argsort(kth_dist)[::-1]
    anom_idx = idx_sorted[:n_anom]
    mask = np.zeros(len(df), dtype=bool)
    mask[anom_idx] = True

    anomalies = df.loc[mask].copy().reset_index(drop=True)
    anomalies["knn_distance"] = kth_dist[mask]

    if fname_csv:
        _ensure_dir_for(fname_csv)
        anomalies.to_csv(fname_csv, index=False, encoding="utf-8-sig")

    if fname_png:
        _ensure_dir_for(fname_png)
        plt.figure(figsize=(8, 6))
        plt.hexbin(df[xcol].values, df[ycol].values, gridsize=60, cmap="Blues")
        if anomalies.shape[0] > 0:
            plt.scatter(anomalies[xcol].values, anomalies[ycol].values, color="red", s=30, label="anomaly")
            plt.legend()
        plt.xlabel(xcol)
        plt.ylabel(ycol)
        plt.title(f"kNN Anomalies ({ycol} vs {xcol})")
        plt.tight_layout()
        plt.savefig(fname_png, dpi=160)
        plt.show()

    return anomalies


def lof_anomaly(df: pd.DataFrame, xcol: str, ycol: str, n_neighbors: int = 20, contamination: float = 0.01, fname_png: str = None, fname_csv: str = None) -> pd.DataFrame:
    X = np.vstack([np.log1p(df[xcol].values), np.log1p(df[ycol].values)]).T
    # LOF (注意：scikit-learn LOF 需要负值较小表示异常)
    lof = LocalOutlierFactor(n_neighbors=n_neighbors, contamination=contamination)
    y_pred = lof.fit_predict(X)
    lof_scores = -lof.negative_outlier_factor_
    # select anomalies where predicted == -1
    mask = y_pred == -1
    anomalies = df.loc[mask].copy().reset_index(drop=True)
    anomalies["lof_score"] = lof_scores[mask]

    if fname_csv:
        _ensure_dir_for(fname_csv)
        anomalies.to_csv(fname_csv, index=False, encoding="utf-8-sig")

    if fname_png:
        _ensure_dir_for(fname_png)
        plt.figure(figsize=(8, 6))
        plt.hexbin(df[xcol].values, df[ycol].values, gridsize=60, cmap="Blues")
        if anomalies.shape[0] > 0:
            plt.scatter(anomalies[xcol].values, anomalies[ycol].values, color="red", s=30, label="anomaly")
            plt.legend()
        plt.xlabel(xcol)
        plt.ylabel(ycol)
        plt.title(f"LOF Anomalies ({ycol} vs {xcol})")
        plt.tight_layout()
        plt.savefig(fname_png, dpi=160)
        plt.show()

    return anomalies


__all__ = [
    "iqr_anomaly",
    "knn_anomaly",
    "lof_anomaly",
]
