import numpy as np
from sklearn.linear_model import LogisticRegression


def prepare(d, cols):
    x = d.reindex(columns=cols).to_numpy(float)
    q = np.nanpercentile(x, [25, 50, 75], axis=0)
    m = np.nan_to_num(q[1])
    s = np.nan_to_num(q[2] - q[0], nan=1.0)
    return m, np.where(s > 1e-4, s, 1.0)


def design(d, c, m, s):
    return np.clip(np.nan_to_num((d.reindex(columns=c).to_numpy(float) - m) / s), -3, 3)


def fit(d, cols):
    train = d[d.activity == "Resting"]
    m, s = prepare(train, cols)
    z = design(train, cols, m, s)
    w = (1 / train.groupby("person").recording.transform("size")).to_numpy()
    fits = []
    for threshold in [92, 95]:
        y = train.target.to_numpy() <= threshold
        if not (y.any() and (~y).any()):
            continue
        model = LogisticRegression(C=0.018, max_iter=400).fit(z, y, sample_weight=w)
        fits.append((model, float(np.average(y, weights=w))))
    return dict(cols=cols, m=m, s=s, fits=fits)


def score(model, d):
    x = design(d, model["cols"], model["m"], model["s"])
    return np.mean(
        [clf.decision_function(x) - np.log(p / (1 - p)) for clf, p in model["fits"]], axis=0
    )
