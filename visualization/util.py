from matplotlib import pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression
import pandas as pd
import os


def scatter_hexbin(x, y, xlab, ylab, title, fname, logy=False, logx=False, gridsize=60):
    plt.figure(figsize=(8,6))
    if logx: 
        plt.xscale("log")
    if logy: 
        plt.yscale("log")
    hb = plt.hexbin(x, y, gridsize=gridsize)
    plt.xlabel(xlab)
    plt.ylabel(ylab)
    plt.title(title)
    plt.colorbar(hb, label="count")
    plt.tight_layout()
    plt.savefig(fname, dpi=160)
    plt.show(   )

def trend_by_bins(df, xcol, ycol, nbins, fname, logy=False):
    # 按 x 分箱，画中位数与 95 分位
    x = df[xcol].values
    y = df[ycol].values
    bins = np.linspace(x.min(), x.max(), nbins+1)
    mids, med, p95 = [], [], []
    for i in range(nbins):
        mask = (x >= bins[i]) & (x < bins[i+1])
        if mask.sum() == 0:
            continue
        mids.append((bins[i]+bins[i+1]) / 2)
        med.append(np.median(y[mask]))
        p95.append(np.percentile(y[mask], 95))
    plt.figure(figsize=(8,6))
    if logy:
        plt.yscale("log")
    plt.plot(mids, med, label="median")
    plt.plot(mids, p95, label="p95")
    plt.xlabel(xcol)
    plt.ylabel(ycol)
    plt.title(f"{ycol} by {xcol} bins (median/p95)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fname, dpi=160)
    plt.show()

def residual_hist(residual, fname, title="Residual (log-space)"):
    plt.figure(figsize=(8,6))
    plt.hist(residual, bins=80)
    plt.title(title)
    plt.xlabel("residual")
    plt.ylabel("count")
    plt.tight_layout()
    plt.savefig(fname, dpi=160)
    plt.show()

# ====== 幂律/对数关系的残差（为后续异常检测铺路） ======
def loglog_residual(df, xcol, ycol):
    # log(1+x) 线性拟合：log(y) ~ a*log(x) + b
    x = np.log1p(df[xcol].values).reshape(-1,1)
    y = np.log1p(df[ycol].values)
    model = LinearRegression().fit(x, y)
    y_pred = model.predict(x)
    res = y - y_pred
    return res, model


def detect_anomalies(df: pd.DataFrame, xcol: str, ycol: str, threshold_std: float = 3.0, fname_png: str = None, fname_csv: str = None):
    """基于 log-log 残差检测异常点。

    - 计算 log1p(x), log1p(y) 的线性拟合及残差
    - 计算残差的 z-score（基于样本均值和标准差）
    - 将 |z| > threshold_std 的点视为异常
    - 保存异常到 CSV（如果 fname_csv 提供）并绘图（如果 fname_png 提供），返回异常 DataFrame
    """
    if xcol not in df.columns or ycol not in df.columns:
        raise ValueError(f"DataFrame 缺少列: {xcol} 或 {ycol}")
    x = np.log1p(df[xcol].values).reshape(-1, 1)
    y = np.log1p(df[ycol].values)
    model = LinearRegression().fit(x, y)
    y_pred = model.predict(x)
    res = y - y_pred
    mu = np.mean(res)
    sigma = np.std(res)
    # 防止除以 0
    if sigma == 0:
        z = np.zeros_like(res)
    else:
        z = (res - mu) / sigma

    abs_z = np.abs(z)
    mask = abs_z > threshold_std

    anomalies = df.loc[mask].copy()
    anomalies = anomalies.reset_index(drop=True)
    # 添加诊断列
    anomalies["residual"] = res[mask]
    anomalies["zscore"] = z[mask]

    # 保存 CSV
    if fname_csv:
        d = os.path.dirname(fname_csv)
        if d and not os.path.exists(d):
            os.makedirs(d, exist_ok=True)
        anomalies.to_csv(fname_csv, index=False, encoding="utf-8-sig")

    # 绘图：原始散点 + 标注异常
    if fname_png:
        d = os.path.dirname(fname_png)
        if d and not os.path.exists(d):
            os.makedirs(d, exist_ok=True)
        plt.figure(figsize=(8, 6))
        plt.hexbin(df[xcol].values, df[ycol].values, gridsize=60, cmap="Blues")
        if anomalies.shape[0] > 0:
            plt.scatter(anomalies[xcol].values, anomalies[ycol].values, color="red", s=30, label="anomaly")
        plt.xlabel(xcol)
        plt.ylabel(ycol)
        plt.title(f"Anomalies ({ycol} vs {xcol})")
        if anomalies.shape[0] > 0:
            plt.legend()
        plt.tight_layout()
        plt.savefig(fname_png, dpi=160)
        plt.show()

    return anomalies
