import pandas as pd
from metrics import *

METHODS = {
    "Token prob":  "tp_conf",
    "Verbalized":  "vc_conf",
    "P(True)":     "ptrue_conf",
    "Consistency": "sm_conf",
}


def load_table(split, data_dir="../data", results_dir="../results"):
    R = f"{results_dir}/{split}/"
    data = pd.read_json(f"{data_dir}/{split}.jsonl", lines=True)
    tp = pd.read_json(R + "tokprob.jsonl", lines=True)
    vc = pd.read_json(R + "verbal.jsonl", lines=True)
    pt = pd.read_json(R + "ptrue.jsonl", lines=True)
    sm = pd.read_json(R + "samples.jsonl", lines=True)
    sm["sm_n_parsed"] = sm["answers"].apply(lambda ans: sum(a is not None for a in ans))

    # Merge with Token probability
    m = data.merge(tp[["id", "conf", "mass", "pred"]].rename(columns={"conf": "tp_conf", "mass": "tp_mass"}), on="id")
    m["correct"] = (m["pred"] == m["answer"].map(lambda a: "ABCD"[a])).astype(int)


    # Merge with vc
    m = m.merge(vc[["id", "raw_text", "conf"]].rename(columns={"raw_text": "vc_raw_text", "conf": "vc_conf"}), on="id")

    # Merge with P(True)
    m = m.merge(pt[["id", "ptrue", "mass"]].rename(columns={"mass": "pt_mass", "ptrue": "ptrue_conf"}), on="id")

    # Merge with reasoning samples
    m = m.merge(sm[["id", "conf", "sm_n_parsed"]].rename(columns={"conf": "sm_conf"}), on="id")

    assert len(m) == len(data), "lost rows in a merge"
    assert m["id"].is_unique

    return m


def results_table(table, n_boot=200):

    metrics = {
        "ECE": ece,
        "ECE (eq-mass)": lambda c, y: ece(c, y, strategy="quantile"),
        "Brier": brier,
        "AUROC": auroc,
        "AURC": lambda c, y: risk_coverage(c, y)[2],
    }

    rows = []
    for method_name, col in METHODS.items(): # outer loop: the 4 methods
        conf = table[col]
        row = {"method": method_name, "n": conf.notna().sum()}
        for metric_name, fn in metrics.items(): # inner loop: each metric
            point, low, high = bootstrap_ci(fn, conf, table["correct"], n_boot=n_boot)
            row[metric_name] = f"{point:.3f} [{low:.3f}, {high:.3f}]"
            row[f"{metric_name}_point"] = point # average
            row[f"{metric_name}_low"] = low # low end of 95% confidence interval
            row[f"{metric_name}_high"] = high # high end of 95% confidence interval
        rows.append(row)

    results = pd.DataFrame(rows)
    return results