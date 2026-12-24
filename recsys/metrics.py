"""Accuracy and ranking metrics."""
import numpy as np


def rmse(pred, true):
    return float(np.sqrt(np.mean((np.asarray(pred) - np.asarray(true)) ** 2)))


def mae(pred, true):
    return float(np.mean(np.abs(np.asarray(pred) - np.asarray(true))))


def precision_recall_ndcg(recommended, relevant, k):
    """For one user: precision@k, recall@k and NDCG@k given a ranked list and a set of relevant items."""
    rec = list(recommended)[:k]
    hits = [1.0 if i in relevant else 0.0 for i in rec]
    p = sum(hits) / k
    r = sum(hits) / len(relevant) if relevant else 0.0
    dcg = sum(h / np.log2(n + 2) for n, h in enumerate(hits))
    idcg = sum(1 / np.log2(n + 2) for n in range(min(k, len(relevant))))
    return p, r, (dcg / idcg if idcg else 0.0)


def evaluate_ranking(model, train, test, k=10, like_threshold=4.0):
    """Average ranking quality over users who have at least one liked item in the test set."""
    ps, rs, ns, covered = [], [], [], set()
    for u in np.unique(test.users):
        mask = test.users == u
        relevant = set(test.items[mask & (test.values >= like_threshold)].tolist())
        if not relevant:
            continue
        recs = model.recommend(u, train, k)
        covered.update(recs.tolist())
        p, r, n = precision_recall_ndcg(recs, relevant, k)
        ps.append(p); rs.append(r); ns.append(n)
    return {"precision": float(np.mean(ps)), "recall": float(np.mean(rs)), "ndcg": float(np.mean(ns)),
            "coverage": len(covered) / train.n_items, "users": len(ps)}
