# recsys

**Recommendation algorithms built from first principles in Python and NumPy**, from a popularity baseline to item-based collaborative filtering, matrix factorisation and implicit-feedback ALS, with honest evaluation on held-out data and recommendations that explain themselves.

```
$ python -m recsys compare
600 users, 400 items, 19453 ratings (8.1% filled); 3000 held out for testing

model                            RMSE    MAE   P@10   R@10   NDCG  cover   secs
Most popular                    1.060  0.861  0.020  0.064  0.051   0.05    0.0
Global + user + item bias       0.985  0.779  0.017  0.052  0.033   0.06    0.0
Item k-nearest neighbours       0.845  0.610  0.033  0.098  0.066   0.55    3.7
Matrix factorisation (SGD)      0.921  0.705  0.021  0.064  0.045   0.32    4.3
Implicit ALS                      nan    nan  0.034  0.105  0.074   0.99    0.4

$ python -m recsys recommend --user 7 -k 3
Recommended:
  Documentary title 155   predicted 5.0 stars, because you liked Documentary title 130, Action title 293
  ...
```

## Models

| Model | Idea |
|---|---|
| **Most popular** | Recommend what most people rated; predict a damped item average. The baseline everything must beat. |
| **Biases** | Rating ≈ global mean + user bias + item bias, regularised and fitted by alternating least squares (Koren 2008). Captures "this user rates high" and "this film is loved". |
| **Item k-nearest neighbours** | Item-based collaborative filtering (Sarwar et al. 2001): adjusted-cosine similarity on bias-removed ratings, **shrunk by the number of co-raters** so similarities from two shared users don't dominate; predictions from the k most similar items the user rated, with explanations ("because you liked…"). |
| **Matrix factorisation** | Biased Funk SVD trained by stochastic gradient descent (Koren, Bell & Volinsky 2009): users and items get learned taste vectors. |
| **Implicit ALS** | Hu, Koren & Volinsky (2008): treats every rating as a signal of interest with confidence 1 + α·rating and everything else as a weak negative, then alternates closed-form ridge regressions for users and items. Built for "watched / bought" data. |

## Evaluation done properly

- Each user's held-out ratings are hidden during training (`split`), with every user kept in the training set
- **Rating accuracy:** RMSE and MAE on held-out ratings
- **Ranking quality:** precision, recall and **NDCG at 10** for items the user rated 4 stars or more, never recommending what they already rated
- **Catalogue coverage:** how much of the catalogue ever gets recommended (popularity covers 5%; ALS covers 99%)

## Data

`synthetic()` generates MovieLens-like data with structure that real data has: hidden user tastes and genre-driven item traits, user and item biases, half-star ratings, a long-tail popularity distribution, and **missing-not-at-random** selection (people rate popular things and things they expect to like). To use the real MovieLens 100K dataset, download it from GroupLens and run `python -m recsys compare --data ml-100k/u.data`.

On this synthetic data, item-kNN predicts ratings best and implicit ALS ranks best; the test suite checks those relationships rather than hand-picked numbers.

## Tests

`python -m unittest discover -s tests` runs 10 tests: reproducible, long-tailed synthetic data; a split that keeps every user and never leaks a rating into both sets; MovieLens loading with id remapping; precision/recall/NDCG on a hand-checked case; personalised models beating popularity on RMSE and learned tastes beating biases alone; ALS beating popularity on NDCG by 20%+ with far wider coverage; recommendations never repeating rated items; symmetric kNN similarities and explanations drawn from the user's own history; SGD reducing validation error; predictions within the rating scale.

## Built with AI

This project was built openly with AI.

- **Aoun** chose the project, set the goals (real recommendation algorithms, honest offline evaluation, explanations) and directs the work.
- **Claude** (Anthropic's AI assistant) wrote the code, the tests and this README.
- Tests run on every push with GitHub Actions.

## License

MIT
