from sklearn.neighbors import NearestNeighbors


def compute_knn_kdist(features_scaled, k):
    nn = NearestNeighbors(n_neighbors=k+1).fit(features_scaled)
    dists, _ = nn.kneighbors(features_scaled)
    kd = dists[:, -1]
    z = (kd - kd.mean()) / (kd.std() + 1e-9)
    return kd, z