"""Compare every model, or get recommendations with explanations.

    python -m recsys compare                 synthetic data (or --data u.data for MovieLens)
    python -m recsys recommend --user 7
"""
import argparse
import time

import numpy as np

from . import ALL, ItemKNN, evaluate_ranking, load_movielens, mae, rmse, split, synthetic


def main(argv=None):
    ap = argparse.ArgumentParser(prog="recsys")
    ap.add_argument("command", choices=["compare", "recommend"])
    ap.add_argument("--data", help="MovieLens-style ratings file (user item rating [timestamp])")
    ap.add_argument("--sep", default="\t")
    ap.add_argument("--user", type=int, default=0)
    ap.add_argument("-k", type=int, default=10)
    a = ap.parse_args(argv)
    data = load_movielens(a.data, a.sep) if a.data else synthetic()
    train, test = split(data)
    print(f"{data.n_users} users, {data.n_items} items, {len(data)} ratings "
          f"({100 * len(data) / (data.n_users * data.n_items):.1f}% filled); {len(test)} held out for testing\n")
    if a.command == "compare":
        print(f"{'model':<30}{'RMSE':>7}{'MAE':>7}{'P@10':>7}{'R@10':>7}{'NDCG':>7}{'cover':>7}{'secs':>7}")
        for cls in ALL:
            t = time.time()
            m = cls().fit(train)
            explicit = cls.name != "Implicit ALS"
            pred = m.predict(test.users, test.items) if explicit else None
            rk = evaluate_ranking(m, train, test, a.k)
            print(f"{cls.name:<30}{rmse(pred, test.values) if explicit else float('nan'):>7.3f}{mae(pred, test.values) if explicit else float('nan'):>7.3f}"
                  f"{rk['precision']:>7.3f}{rk['recall']:>7.3f}{rk['ndcg']:>7.3f}{rk['coverage']:>7.2f}{time.time() - t:>7.1f}")
        print("\nRMSE/MAE: rating prediction error (lower is better). P/R/NDCG@10: how well the top 10 finds items the user rated 4+ (higher is better).")
    else:
        m = ItemKNN().fit(train)
        u = a.user
        liked = train.items[(train.users == u) & (train.values >= 4)]
        names = data.item_names or [str(i) for i in range(data.n_items)]
        print(f"User {u} liked: " + ", ".join(names[i] for i in liked[:8]) + ("…" if len(liked) > 8 else ""))
        print("\nRecommended:")
        for i in m.recommend(u, train, a.k):
            why = ", ".join(m.explain(u, i, names, 2))
            print(f"  {names[i]:<28} predicted {m.predict(np.array([u]), np.array([i]))[0]:.1f} stars, because you liked {why}")


if __name__ == "__main__":
    main()
