import pandas as pd
import numpy as np


def grouped_z_flags(df, group_col, val_col, z_abs_th=4.0):
    """按分组计算 z-score 并返回 0/1 标记序列。

    - df: pandas DataFrame
    - group_col: 分组列名（临时列名也可）
    - val_col: 要计算 z 的值列名
    - z_abs_th: 绝对 z 值阈值，超过视为异常
    返回值为一个与 df 长度相同的整型 Series（0/1）
    """
    def _z(s: pd.Series):
        std = s.std(ddof=0)
        if std == 0 or np.isnan(std):
            return pd.Series([0] * len(s), index=s.index)
        z = (s - s.mean()) / std
        return (z.abs() > z_abs_th).astype(int)

    return df.groupby(group_col)[val_col].transform(_z)