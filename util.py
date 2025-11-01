import pandas as pd
from database.dal import SQLA
from common import ShowType, VisualizationType
from visualization.util import scatter_hexbin, trend_by_bins, residual_hist, loglog_residual
import importlib
import glob
import os
import numpy as np
from sklearn.preprocessing import StandardScaler

async def fetch_to_df(sqla: SQLA) -> pd.DataFrame:
    rusult = await sqla.get_all_user()
    df = pd.DataFrame(((r.viewer_id, r.total_power, r.princess_knight_rank_total_exp, r.fire_talent, r.water_talent, r.wind_talent, r.light_talent, r.dark_talent) for r in rusult), columns=[
        "viewer_id","total_power","pk_total_exp",
        "fire_talent","water_talent","wind_talent","light_talent","dark_talent"
    ])
    df = df.reset_index(drop=True)
    return df

async def visualization(df:pd.DataFrame, target:VisualizationType, show_type:ShowType, x_log:bool=False, y_log:bool=False):
    x = df["total_power"].values
    x_label = "Total Power"
    if target == VisualizationType.pk_total_exp:
        ycol = "pk_total_exp"
        y = df[ycol].values
        ylab = "Princess Knight Rank Total EXP"
        talbe_name = "pk_total_exp vs total_power"
    elif target == VisualizationType.fire_talent:
        ycol = "fire_talent"
        y = df[ycol].values
        ylab = "Fire Talent"
        talbe_name = "fire_talent vs total_power"
    elif target == VisualizationType.water_talent:
        ycol = "water_talent"
        y = df[ycol].values
        ylab = "Water Talent"
        talbe_name = "water_talent vs total_power"
    elif target == VisualizationType.wind_talent:
        ycol = "wind_talent"
        y = df[ycol].values
        ylab = "Wind Talent"
        talbe_name = "wind_talent vs total_power"
    elif target == VisualizationType.light_talent:
        ycol = "light_talent"
        y = df[ycol].values
        ylab = "Light Talent"
        talbe_name = "light_talent vs total_power"
    elif target == VisualizationType.dark_talent:
        ycol = "dark_talent"
        y = df[ycol].values
        ylab = "Dark Talent"
        talbe_name = "dark_talent vs total_power"
    
    if show_type == ShowType.scatter:
        scatter_hexbin(x, y, xlab=x_label, ylab=ylab, title=talbe_name, fname=f"output/{talbe_name}_scatter.png", logx=x_log, logy=y_log)
    if show_type == ShowType.trend:
        trend_by_bins(df, xcol="total_power", ycol=ycol, nbins=50, fname=f"output/{talbe_name}_trend.png", logy=y_log)
    if show_type == ShowType.residual_hist:
        res, model = loglog_residual(df, xcol="total_power", ycol=ycol)
        residual_hist(res, fname=f"output/{talbe_name}_residual_hist.png", title=f"{talbe_name} Residual (log-space)")
    if show_type == ShowType.loglog_residual:
        res, model = loglog_residual(df, xcol="total_power", ycol=ycol)
        scatter_hexbin(df["total_power"].values, res, xlab="Total Power", ylab="Residual (log-space)", title=f"{talbe_name} Log-Log Residual", fname=f"output/{talbe_name}_loglog_residual.png", logx=True, logy=False)
    

async def anomaly_analysis(df: pd.DataFrame, target: VisualizationType, methods=None, threshold_std: float = 3.0, out_dir: str = "output", direction: str = "high") -> dict:
    """运行 analysis 目录下的分析模块。

    - methods: 模块名列表或逗号分隔字符串（例如: "z_score,residual,knn,lof,iqr,isolation_forest"）
    - 返回 dict: { method_name: anomalies_df }
    """
    if methods is None:
        methods = ["z_score"]
    elif isinstance(methods, str):
        methods = [m.strip() for m in methods.split(",") if m.strip()]

    # map target -> ycol
    if target == VisualizationType.pk_total_exp:
        ycol = "pk_total_exp"
        table_name = "pk_total_exp vs total_power"
    elif target == VisualizationType.fire_talent:
        ycol = "fire_talent"
        table_name = "fire_talent vs total_power"
    elif target == VisualizationType.water_talent:
        ycol = "water_talent"
        table_name = "water_talent vs total_power"
    elif target == VisualizationType.wind_talent:
        ycol = "wind_talent"
        table_name = "wind_talent vs total_power"
    elif target == VisualizationType.light_talent:
        ycol = "light_talent"
        table_name = "light_talent vs total_power"
    elif target == VisualizationType.dark_talent:
        ycol = "dark_talent"
        table_name = "dark_talent vs total_power"
    else:
        raise ValueError(f"Unknown target: {target}")

    if not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)

    # prepare features (log-space) and scaled features for methods that need them
    x_log = np.log1p(df["total_power"].values)
    y_log = np.log1p(df[ycol].values)
    features = np.vstack([x_log, y_log]).T
    scaler = StandardScaler()
    try:
        features_scaled = scaler.fit_transform(features)
    except Exception:
        features_scaled = features

    # discover available analysis modules
    analysis_dir = os.path.join(os.path.dirname(__file__), "analysis")
    available = {os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(analysis_dir, "*.py"))}

    results = {}
    for m in methods:
        modname = m
        if modname not in available:
            if modname.lower() in available:
                modname = modname.lower()
            else:
                raise ValueError(f"Unknown analysis module: {m}. Available: {', '.join(sorted(available))}")

        csv_path = os.path.join(out_dir, f"{table_name}_anomalies_{modname}.csv")
        png_path = os.path.join(out_dir, f"{table_name}_anomalies_{modname}.png")

        module = importlib.import_module(f"analysis.{modname}")

        # 1) grouped flags functions (grouped_z_flags, grouped_iqr_flags)
        if hasattr(module, "grouped_z_flags") or hasattr(module, "grouped_iqr_flags"):
            tmp_col = "__all_group__"
            df[tmp_col] = 0
            # prefer to compute group-wise z-scores ourselves for directional filtering
            if hasattr(module, "grouped_z_flags"):
                # compute z-series per group
                def _zseries(s: pd.Series):
                    std = s.std(ddof=0)
                    if std == 0 or np.isnan(std):
                        return pd.Series([0] * len(s), index=s.index)
                    return (s - s.mean()) / std

                z_series = df.groupby(tmp_col)[ycol].transform(_zseries)
                if direction == "both":
                    mask = z_series.abs() > threshold_std
                elif direction == "high":
                    mask = z_series > threshold_std
                else:
                    mask = z_series < -threshold_std

                anomalies = df.loc[mask].copy().reset_index(drop=True)
                anomalies["zscore"] = z_series[mask].values
            else:
                # iqr based flags (non-parametric). compute flags then optionally filter by direction
                flags = module.grouped_iqr_flags(df, tmp_col, ycol, factor=3.0)
                mask = flags.astype(bool)
                if direction != "both":
                    group_median = df.groupby(tmp_col)[ycol].transform("median")
                    if direction == "high":
                        mask = mask & (df[ycol] > group_median)
                    else:
                        mask = mask & (df[ycol] < group_median)
                anomalies = df.loc[mask].copy().reset_index(drop=True)

            if tmp_col in anomalies.columns:
                anomalies = anomalies.drop(columns=[tmp_col])

        # 2) residual-style function that returns residuals
        elif hasattr(module, "loglog_residual"):
            # Some modules (e.g. RANSAC-based) may fail to find a consensus set.
            # Try the module's implementation first; on failure fall back to a simple linear regression residual.
            try:
                res, model = module.loglog_residual(df, xcol="total_power", ycol=ycol)
            except Exception:
                # fallback: use the simpler implementation from visualization.util which uses LinearRegression
                print(f"warning: loglog_residual in analysis.{modname} failed, falling back to simple linear regression")
                try:
                    from visualization.util import loglog_residual as _fallback_loglog_residual
                    res, model = _fallback_loglog_residual(df, xcol="total_power", ycol=ycol)
                except Exception:
                    # if fallback also fails, re-raise to surface the problem
                    raise
            mu = res.mean()
            sigma = res.std()
            if sigma == 0:
                z = np.zeros_like(res)
            else:
                z = (res - mu) / sigma
            if direction == "both":
                mask = np.abs(z) > threshold_std
            elif direction == "high":
                mask = z > threshold_std
            else:
                mask = z < -threshold_std
            anomalies = df.loc[mask].copy().reset_index(drop=True)
            anomalies["residual"] = res[mask]
            anomalies["zscore"] = z[mask]

        # 3) compute_* style functions that take features_scaled
        elif hasattr(module, "compute_knn_kdist"):
            kd, z = module.compute_knn_kdist(features_scaled, k=5)
            mask = z > threshold_std
            anomalies = df.loc[mask].copy().reset_index(drop=True)
            anomalies["knn_distance"] = kd[mask]

        elif hasattr(module, "compute_lof"):
            score, flag = module.compute_lof(features_scaled, contamination=0.01, n_neighbors=20)
            mask = flag.astype(bool)
            anomalies = df.loc[mask].copy().reset_index(drop=True)
            anomalies["lof_score"] = score[mask]

        elif hasattr(module, "compute_isolation_forest"):
            scores, flags, model = module.compute_isolation_forest(features_scaled, contamination=0.01)
            mask = flags.astype(bool)
            anomalies = df.loc[mask].copy().reset_index(drop=True)
            anomalies["if_score"] = scores[mask]

        else:
            raise ValueError(f"Analysis module {modname} has no recognizable interface")

        # save outputs
        if not os.path.exists(out_dir):
            os.makedirs(out_dir, exist_ok=True)
        anomalies.to_csv(csv_path, index=False, encoding="utf-8-sig")
        # simple plotting: base hexbin + red anomalies
        try:
            plt = importlib.import_module('matplotlib.pyplot')
            plt.figure(figsize=(8, 6))
            plt.hexbin(df["total_power"].values, df[ycol].values, gridsize=60, cmap="Blues")
            if not anomalies.empty:
                plt.scatter(anomalies["total_power"].values, anomalies[ycol].values, color="red", s=30, label="anomaly")
                plt.legend()
            plt.xlabel("total_power")
            plt.ylabel(ycol)
            plt.title(f"{modname} anomalies: {table_name}")
            plt.tight_layout()
            plt.savefig(png_path, dpi=160)
            plt.close()
        except Exception:
            # plotting is best-effort
            pass

        results[modname] = anomalies

    return results
    
        

    