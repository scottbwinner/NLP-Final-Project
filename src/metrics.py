import numpy as np
import sklearn
from sklearn.metrics import roc_auc_score

def clean(conf, correct):
    conf = np.asarray(conf, dtype=float)
    correct = np.asarray(correct, dtype=float)
    keep = ~np.isnan(conf)
    return conf[keep], correct[keep]

def ece(conf, correct, n_bins=10, strategy="uniform"):
    # When the model says its x% confident, is it right x% of the time?

    conf, correct = clean(conf, correct)

    if strategy == "uniform":
        edges = np.linspace(0, 1, n_bins + 1)

    elif strategy == "quantile":
        edges = np.quantile(conf, np.linspace(0, 1, n_bins + 1))

    else:
        raise ValueError(strategy)


    conf_bin_placements = np.digitize(conf, edges[1:-1], right=True)
    
    unique_vals, counts = np.unique(conf_bin_placements, return_counts=True)
    percentages = dict(zip(unique_vals, (counts / len(conf_bin_placements))))

    bin_conf = {}
    bin_correct = {}
    for i, bin in enumerate(conf_bin_placements):
        if bin in bin_conf:
            bin_conf[bin].append(conf[i])
        else:
            bin_conf[bin] = [conf[i]]
        if bin in bin_correct:
            bin_correct[bin].append(correct[i])
        else:
            bin_correct[bin] = [correct[i]]

    ece = 0
    for bin in unique_vals:
        mean_conf = sum(bin_conf[bin]) / len(bin_conf[bin])
        mean_acc = sum(bin_correct[bin]) / len(bin_correct[bin])
        ece += percentages[bin] * abs(mean_conf - mean_acc)
    
    return ece


def brier(conf, correct):
    # How close is confidence to the outcome?
    conf, correct = clean(conf, correct)
    return np.mean((conf - correct) ** 2)


def auroc(conf, correct):
    # Does the model give higher confidence to right answers than to wrong ones?
    conf, correct = clean(conf, correct)
    if len(set(correct)) == 1:
        return np.nan
    return sklearn.metrics.roc_auc_score(correct, conf)


def risk_coverage(conf, correct):
    # If we only accept the answers the model is most confident about, how accurate are they?
    conf, correct = clean(conf, correct)

    idx = np.argsort(-conf, kind="stable")

    sorted_correct = correct[idx]

    n = len(conf)

    cum_correct = np.cumsum(sorted_correct) # correct answers among the top 1, top 2, top 3, …
    k = np.arange(1, n + 1) # how many answers kept
    accuracy = cum_correct / k # accuracy of the top k
    coverage = k / n
    aurc = np.mean(1 - accuracy) # average error across all coverage levels
    return coverage, accuracy, aurc




def bootstrap_ci(metric_fn, conf, correct, n_boot=1000, seed=0):
    # How much would this number change with a different set of questions?
    conf, correct = clean(conf, correct)
    point = metric_fn(conf, correct)
    n = len(conf)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n) # n positions, with replacement
        values.append(metric_fn(conf[idx], correct[idx])) # SAME idx for both → pairs stay together

    low, high = np.nanpercentile(values, [2.5, 97.5])
    return point, low, high
