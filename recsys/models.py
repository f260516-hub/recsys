"""Recommendation models, from a popularity baseline to matrix factorisation and implicit ALS."""
import numpy as np


class Model:
    name = "model"

    def fit(self, train):
        raise NotImplementedError

    def predict(self, users, items):
        """Predicted ratings (explicit models) or scores (implicit models)."""
        raise NotImplementedError

    def scores(self, user):
        """Score every item for one user (used for top-N recommendation)."""
        return self.predict(np.full(self.n_items, user), np.arange(self.n_items))

    def recommend(self, user, train, k=10):
        s = self.scores(user).astype(float).copy()
        s[train.items[train.users == user]] = -np.inf  # don't recommend what they already rated
        top = np.argpartition(-s, min(k, len(s) - 1))[:k]
        return top[np.argsort(-s[top])]


class Popularity(Model):
    name = "Most popular"

    def fit(self, train):
        self.n_items = train.n_items
        counts = np.bincount(train.items, minlength=train.n_items).astype(float)
        sums = np.bincount(train.items, weights=train.values, minlength=train.n_items)
        mean = train.values.mean()
        # Damped mean: items with few ratings are pulled towards the global average.
        self.avg = (sums + 10 * mean) / (counts + 10)
        self.count = counts
        return self

    def predict(self, users, items):
        return self.avg[items]

    def scores(self, user):
        return self.count + 1e-6 * self.avg


class Baseline(Model):
    """r_ui ~ mu + b_u + b_i, with regularised biases fitted by alternating least squares (Koren 2008)."""
    name = "Global + user + item bias"

    def __init__(self, reg_u=10.0, reg_i=15.0, iters=10):
        self.reg_u, self.reg_i, self.iters = reg_u, reg_i, iters

    def fit(self, train):
        self.n_items = train.n_items
        self.mu = train.values.mean()
        self.bu = np.zeros(train.n_users); self.bi = np.zeros(train.n_items)
        cu = np.bincount(train.users, minlength=train.n_users); ci = np.bincount(train.items, minlength=train.n_items)
        for _ in range(self.iters):
            r = train.values - self.mu - self.bu[train.users]
            self.bi = np.bincount(train.items, weights=r, minlength=train.n_items) / (ci + self.reg_i)
            r = train.values - self.mu - self.bi[train.items]
            self.bu = np.bincount(train.users, weights=r, minlength=train.n_users) / (cu + self.reg_u)
        return self

    def predict(self, users, items):
        return np.clip(self.mu + self.bu[users] + self.bi[items], 0.5, 5)


class ItemKNN(Model):
    """Item-based collaborative filtering with shrunk adjusted-cosine similarity (Sarwar et al. 2001)."""
    name = "Item k-nearest neighbours"

    def __init__(self, k=30, shrink=25.0):
        self.k, self.shrink = k, shrink

    def fit(self, train):
        self.base = Baseline().fit(train)
        self.n_items = train.n_items
        R = np.zeros((train.n_users, train.n_items))
        M = np.zeros_like(R)
        resid = train.values - self.base.predict(train.users, train.items)
        R[train.users, train.items] = resid
        M[train.users, train.items] = 1
        num = R.T @ R
        norms = np.sqrt((R ** 2).T @ M) * np.sqrt(M.T @ (R ** 2))
        co = M.T @ M  # how many users rated both items
        with np.errstate(divide="ignore", invalid="ignore"):
            sim = np.where(norms > 0, num / norms, 0.0)
        sim *= co / (co + self.shrink)  # trust similarities backed by more co-ratings
        np.fill_diagonal(sim, 0)
        self.sim, self.R, self.M = sim, R, M
        return self

    def predict(self, users, items):
        out = np.empty(len(users))
        for n, (u, i) in enumerate(zip(users, items)):
            rated = np.nonzero(self.M[u])[0]
            s = self.sim[i, rated]
            if len(s) > self.k:
                top = np.argpartition(-np.abs(s), self.k)[: self.k]
                rated, s = rated[top], s[top]
            den = np.abs(s).sum()
            adj = (s @ self.R[u, rated]) / den if den > 0 else 0.0
            out[n] = self.base.predict(np.array([u]), np.array([i]))[0] + adj
        return np.clip(out, 0.5, 5)

    def scores(self, user):
        return self.predict(np.full(self.n_items, user), np.arange(self.n_items))

    def explain(self, user, item, names=None, top=3):
        """Which of the user's items most influenced this recommendation."""
        rated = np.nonzero(self.M[user])[0]
        contrib = self.sim[item, rated] * self.R[user, rated]
        best = rated[np.argsort(-contrib)[:top]]
        return [names[j] if names else int(j) for j in best]


class FunkSVD(Model):
    """Biased matrix factorisation trained by stochastic gradient descent (Funk 2006; Koren, Bell & Volinsky 2009)."""
    name = "Matrix factorisation (SGD)"

    def __init__(self, factors=10, lr=0.01, reg=0.1, epochs=30, seed=0):
        self.factors, self.lr, self.reg, self.epochs, self.seed = factors, lr, reg, epochs, seed

    def fit(self, train, valid=None):
        rng = np.random.default_rng(self.seed)
        self.n_items = train.n_items
        self.mu = train.values.mean()
        self.bu = np.zeros(train.n_users); self.bi = np.zeros(train.n_items)
        self.P = rng.normal(0, 0.1, (train.n_users, self.factors)); self.Q = rng.normal(0, 0.1, (train.n_items, self.factors))
        self.history = []
        u_all, i_all, r_all = train.users, train.items, train.values
        for epoch in range(self.epochs):
            for idx in rng.permutation(len(r_all)):
                u, i, r = u_all[idx], i_all[idx], r_all[idx]
                pu, qi = self.P[u], self.Q[i]
                e = r - (self.mu + self.bu[u] + self.bi[i] + pu @ qi)
                self.bu[u] += self.lr * (e - self.reg * self.bu[u])
                self.bi[i] += self.lr * (e - self.reg * self.bi[i])
                self.P[u], self.Q[i] = pu + self.lr * (e * qi - self.reg * pu), qi + self.lr * (e * pu - self.reg * qi)
            if valid is not None:
                self.history.append(float(np.sqrt(np.mean((self.predict(valid.users, valid.items) - valid.values) ** 2))))
        return self

    def predict(self, users, items):
        return np.clip(self.mu + self.bu[users] + self.bi[items] + np.einsum("ij,ij->i", self.P[users], self.Q[items]), 0.5, 5)


class ImplicitALS(Model):
    """Alternating least squares for implicit feedback with confidence weights (Hu, Koren & Volinsky 2008).

    Every rating counts as a positive signal with confidence 1 + alpha * rating; everything unrated is a
    weak negative. Each alternation solves a ridge regression per user and per item in closed form."""
    name = "Implicit ALS"

    def __init__(self, factors=10, reg=1.0, alpha=5.0, iters=12, seed=0):
        self.factors, self.reg, self.alpha, self.iters, self.seed = factors, reg, alpha, iters, seed

    def fit(self, train):
        rng = np.random.default_rng(self.seed)
        nu, ni, f = train.n_users, train.n_items, self.factors
        self.n_items = ni
        C = np.zeros((nu, ni))
        C[train.users, train.items] = self.alpha * train.values  # C - 1, nonzero only where observed
        Pref = (C > 0).astype(float)
        X = rng.normal(0, 0.01, (nu, f)); Y = rng.normal(0, 0.01, (ni, f))
        I = np.eye(f)
        def solve(fixed, Cm, Pm, out):
            FtF = fixed.T @ fixed
            for a in range(Cm.shape[0]):
                nz = np.nonzero(Cm[a])[0]
                if not len(nz):
                    out[a] = 0; continue
                Fn = fixed[nz]
                A = FtF + (Fn.T * Cm[a, nz]) @ Fn + self.reg * I      # Y^T C_u Y + reg I, using the sparsity trick
                b = (Fn.T * (1 + Cm[a, nz])) @ Pm[a, nz]
                out[a] = np.linalg.solve(A, b)
        for _ in range(self.iters):
            solve(Y, C, Pref, X)
            solve(X, C.T, Pref.T, Y)
        self.X, self.Y = X, Y
        return self

    def predict(self, users, items):
        return np.einsum("ij,ij->i", self.X[users], self.Y[items])

    def scores(self, user):
        return self.Y @ self.X[user]


ALL = [Popularity, Baseline, ItemKNN, FunkSVD, ImplicitALS]
