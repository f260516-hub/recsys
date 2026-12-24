"""Ratings data: a synthetic generator with real-world structure, loaders and train/test splits."""
from dataclasses import dataclass

import numpy as np

GENRES = ["Action", "Comedy", "Drama", "Sci-Fi", "Romance", "Thriller", "Animation", "Documentary"]


@dataclass
class Ratings:
    users: np.ndarray      # int user index per rating
    items: np.ndarray      # int item index per rating
    values: np.ndarray     # float rating
    n_users: int
    n_items: int
    item_names: list = None

    def __len__(self):
        return len(self.values)

    def matrix(self):
        """Dense users x items matrix with NaN for unknown ratings (fine for the sizes used here)."""
        m = np.full((self.n_users, self.n_items), np.nan)
        m[self.users, self.items] = self.values
        return m

    def subset(self, mask):
        return Ratings(self.users[mask], self.items[mask], self.values[mask], self.n_users, self.n_items, self.item_names)


def synthetic(n_users=600, n_items=400, density=0.08, factors=6, noise=0.4, seed=0):
    """Ratings from hidden user tastes and item traits, with popularity skew and per-user rating habits.

    Items belong to genres; users like some genres. Who rates what is not random: popular items and
    items a user would like are more likely to be rated, as in real data (missing not at random)."""
    rng = np.random.default_rng(seed)
    item_genre = rng.integers(0, len(GENRES), n_items)
    genre_vecs = rng.normal(0, 1, (len(GENRES), factors))
    Q = genre_vecs[item_genre] + rng.normal(0, 0.5, (n_items, factors))
    P = rng.normal(0, 1, (n_users, factors)) / np.sqrt(factors)
    user_bias = rng.normal(0, 0.4, n_users)
    item_bias = rng.normal(0, 0.5, n_items)
    affinity = P @ Q.T
    popularity = rng.zipf(1.6, n_items).astype(float)
    popularity = np.log1p(popularity) / np.log1p(popularity).max()
    users, items = [], []
    for u in range(n_users):
        k = max(5, int(rng.poisson(density * n_items)))
        logits = 2.0 * popularity + 0.6 * affinity[u]
        p = np.exp(logits - logits.max()); p /= p.sum()
        chosen = rng.choice(n_items, size=min(k, n_items), replace=False, p=p)
        users += [u] * len(chosen); items += list(chosen)
    users, items = np.array(users), np.array(items)
    raw = 3.4 + user_bias[users] + item_bias[items] + 1.2 * affinity[users, items] + rng.normal(0, noise, len(users))
    values = np.clip(np.round(raw * 2) / 2, 0.5, 5.0)  # half-star ratings like MovieLens
    names = [f"{GENRES[g]} title {i}" for i, g in enumerate(item_genre)]
    return Ratings(users, items, values, n_users, n_items, names)


def load_movielens(path, sep="\t"):
    """Load a MovieLens-style file (user, item, rating[, timestamp]) with arbitrary ids."""
    raw = np.loadtxt(path, delimiter=sep if sep != " " else None, usecols=(0, 1, 2))
    uids, users = np.unique(raw[:, 0], return_inverse=True)
    iids, items = np.unique(raw[:, 1], return_inverse=True)
    return Ratings(users, items, raw[:, 2], len(uids), len(iids))


def split(data, test_per_user=5, min_train=3, seed=0):
    """Hold out up to `test_per_user` random ratings per user, keeping at least `min_train` for training."""
    rng = np.random.default_rng(seed)
    test = np.zeros(len(data), dtype=bool)
    order = np.argsort(data.users, kind="stable")
    starts = np.searchsorted(data.users[order], np.arange(data.n_users))
    ends = np.append(starts[1:], len(order))
    for u in range(data.n_users):
        idx = order[starts[u]:ends[u]]
        k = min(test_per_user, max(0, len(idx) - min_train))
        if k:
            test[rng.choice(idx, k, replace=False)] = True
    return data.subset(~test), data.subset(test)
