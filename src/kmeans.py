import numpy as np


class KMeans:
    #j'ai initialisé tous les variables dont on en aura besoin  j'ai ajouter max_iter pour pouvoir eviter les iteration infinies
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

        # une fonction pour validder le dataset recu 

    def _validate_data(self, X):
            X = np.asarray(X, dtype=float)
            if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
                raise ValueError("X doit contenir au moins une observation en 2D")
            if not np.isfinite(X).all():
                raise ValueError("X ne doit pas contenir NaN ou infinie")
            return X
    # ensuite une focntion qui pêrmet de calculer la difference entre les points de notre matrices et les centroids 
    def _squared_distances(self, X):
            differences = X[:, np.newaxis, :] - self.centroids[np.newaxis, :, :]
            return np.sum(differences ** 2, axis=2)
    
    def fit(self, X):
            X = self._validate_data(X)
            if self.n_clusters > len(X):
                raise ValueError("n_clusters ne peut pas depasser le nombre de points")
    
            rng = np.random.RandomState(self.random_state)
            indices = rng.choice(len(X), size=self.n_clusters, replace=False)
            self.centroids = X[indices].copy()
    
            for _ in range(self.max_iter):
                old_centroids = self.centroids.copy()
                labels = np.argmin(self._squared_distances(X), axis=1)
    
                for cluster in range(self.n_clusters):
                    points = X[labels == cluster]
                    if len(points) > 0:
                        self.centroids[cluster] = points.mean(axis=0)
    
                movements = np.linalg.norm(self.centroids - old_centroids, axis=1)
                if np.all(movements < self.tol):
                    break
    
            self.labels_ = np.argmin(self._squared_distances(X), axis=1)
            return self

    
    def predict(self, X):
            X = self._validate_data(X)
            if self.centroids is None:
                raise RuntimeError("Il faut appeler fit() avant predict()")
            if X.shape[1] != self.centroids.shape[1]:
                raise ValueError("X doit avoir le meme nombre de caracteristiques")
    
            return np.argmin(self._squared_distances(X), axis=1)
                           
                