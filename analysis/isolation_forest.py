from sklearn.ensemble import IsolationForest


def compute_isolation_forest(features_scaled, contamination):
    iso = IsolationForest(n_estimators=200, contamination=contamination, random_state=42)
    iso.fit(features_scaled)
    scores = -iso.decision_function(features_scaled)     # 越大越异常
    flags = (iso.predict(features_scaled) == -1).astype(int)
    return scores, flags, iso