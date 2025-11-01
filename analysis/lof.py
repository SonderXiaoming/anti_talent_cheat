from sklearn.neighbors import LocalOutlierFactor


def compute_lof(features_scaled, contamination, n_neighbors):
    lof = LocalOutlierFactor(n_neighbors=n_neighbors, contamination=contamination, novelty=False)
    pred = lof.fit_predict(features_scaled)              # -1 异常
    score = -lof.negative_outlier_factor_               # 越大越异常
    flag = (pred == -1).astype(int)
    return score, flag