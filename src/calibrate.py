import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from metrics import clean
from sklearn.isotonic import IsotonicRegression
from sklearn.preprocessing import StandardScaler

# -------------------- TEMP SCALING --------------------

def temp_scale(probs, T):
    """probs: array [n, 4] → temperature-scaled probabilities [n, 4]"""
    logp = np.log(np.clip(probs, 1e-12, 1.0)) # Replace anything smaller than 1e-12 with 1e-12 (because log(0) = -inf)
    return softmax(logp / T, axis=1)

def fit_temperature(probs, answer_idx):
    """Find T minimizing the NLL of the correct answer. probs: [n, 4]; answer_idx: [n] in 0..3"""
    probs = np.asarray(probs, dtype=float)
    answer_idx = np.asarray(answer_idx, dtype=int)

    def nll(T):
        scaled = temp_scale(probs, T)
        p_correct = scaled[np.arange(probs.shape[0]), answer_idx] # the scaled probability of each question's correct letter
        return -1 * np.mean(np.log(np.clip(p_correct, 1e-12, 1.0))) # −mean of log(p_correct)

    result = minimize_scalar(nll, bounds=(0.05, 20), method="bounded") # Find local minimum for nll, testing temperatures between 0.05 and 20.
    return result.x

def apply_temp_scaling(probs, T):
    """Returns the calibrated confidence: max scaled probability per question."""
    scaled_probs = temp_scale(probs, T)
    return scaled_probs.max(axis=1)



# -------------------- PLATT SCALING --------------------

def logit(conf):
    # Turns confidence probabilities to confidence log probabilities.
    conf = np.clip(np.asarray(conf, dtype=float), 1e-6, 1 - 1e-6) # 0 and 1 would give -infinity and infinity
    return np.log(conf / (1 - conf))

def fit_platt(conf, correct):
    conf, correct = clean(conf, correct) # Drop NaN rows
    X = logit(conf).reshape(-1, 1) # Turn confidence probabilities into confidence log probabilities.
    model = LogisticRegression(C=1e6).fit(X, correct) # learns parameters a and b in Logistic Regression (aX + b) by minimizing NLL (C=1e6: no regularization)
    return model

def apply_platt_scaling(model, conf):
    conf = np.asarray(conf, dtype=float)

    scaled_conf = np.full(len(conf), np.nan) # Start with empty conf array
    not_nan = ~np.isnan(conf) # Rows that have a confidence

    X = logit(conf[not_nan]).reshape(-1, 1) # Turn confidence probabilties into confidence log probabilities
    
    scaled_conf[not_nan] = model.predict_proba(X)[:, 1]
    return scaled_conf


# -------------------- ISOTONIC REGRESSION --------------------

def fit_isotonic(conf, correct):
    conf, correct = clean(conf, correct)
    model = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
    model.fit(conf, correct)
    return model

def apply_isotonic(model, conf):
    conf = np.asarray(conf, dtype=float)

    scaled_conf = np.full(len(conf), np.nan) # Start with empty conf array
    not_nan = ~np.isnan(conf) # Rows that have a confidence

    X = conf[not_nan]
    
    scaled_conf[not_nan] = model.predict(X)
    return scaled_conf


# -------------------- COMBINATION --------------------

def fit_combiner(tbl, cols):
    sub = tbl.dropna(subset=cols) # Drop rows missing any feature
    X = np.column_stack([logit(sub[c]) for c in cols]) # Get table of confidence log probabilities
    scaler = StandardScaler().fit(X)
    model = LogisticRegression().fit(scaler.transform(X), sub["correct"])
    comb = {"cols": cols, "scaler": scaler, "model": model}
    return comb

def apply_combiner(comb, tbl):
    # Apply Logistic Regression model on combination of confidence features

    cols = comb["cols"]
    scaler = comb["scaler"]
    model = comb["model"]

    out = np.full(len(tbl), np.nan)
    ok = tbl[cols].notna().all(axis=1).to_numpy() # rows with every feature present
    X = np.column_stack([logit(tbl.loc[ok, c]) for c in cols])
    out[ok] = model.predict_proba(scaler.transform(X))[:, 1]
    return out