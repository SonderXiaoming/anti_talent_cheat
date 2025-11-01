import pandas as pd


def grouped_iqr_flags(df, group_col, val_col, factor=3.0):
    def _flag(s: pd.Series):
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        up, lo = q3 + factor*iqr, q1 - factor*iqr
        return (s > up) | (s < lo)
    return df.groupby(group_col)[val_col].transform(_flag).astype(int)