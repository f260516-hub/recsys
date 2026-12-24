"""recsys: recommendation algorithms from first principles, with honest evaluation."""
from .data import Ratings, load_movielens, split, synthetic
from .metrics import evaluate_ranking, mae, precision_recall_ndcg, rmse
from .models import ALL, Baseline, FunkSVD, ImplicitALS, ItemKNN, Popularity

__version__ = "1.0.0"
