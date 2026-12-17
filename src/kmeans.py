import numpy as np


class KMeans:
    def __init__(self, n_clusters=3, random_state=None, tol=0.0001, max_iter=100):
        if n_clusters <= 0:
            raise ValueError("n_clusters doit etre positif")
        if tol < 0:
            raise ValueError("tol doit etre un nombre positif")
        if max_iter <= 0:
            raise ValueError("max_iter doit etre positif")

        self.n_clusters = n_clusters
        self.random_state = random_state
        self.tol = tol
        self.max_iter = int(max_iter)
        self.centroids = None
        self.labels_ = None

    def _validate_data(self, X):
            X = np.asarray(X, dtype=float)
            if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
                raise ValueError("X doit contenir au moins une observation en 2D")
            if not np.isfinite(X).all():
                raise ValueError("X ne doit pas contenir NaN ou infinie")
            return X
    
    def _squared_distances(self, X):
            differences = X[:, np.newaxis, :] - self.centroids[np.newaxis, :, :]
            return np.sum(differences ** 2, axis=2)
        
           