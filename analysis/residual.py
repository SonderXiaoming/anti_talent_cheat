import numpy as np
from sklearn.linear_model import LinearRegression, RANSACRegressor


def loglog_residual(df, xcol, ycol):
    x = np.log1p(df[xcol].values).reshape(-1,1)
    y = np.log1p(df[ycol].values)
    ransac = RANSACRegressor(estimator=LinearRegression(), random_state=42, min_samples=0.5)
    ransac.fit(x, y)
    pred = ransac.predict(x)
    res = y - pred
    return res, ransac