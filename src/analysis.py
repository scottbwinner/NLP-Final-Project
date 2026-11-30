import pandas as pd
from metrics import *
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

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
    m = data.merge(tp[["id", "conf", "mass", "pred", "probs"]].rename(columns={"conf": "tp_conf", "mass": "tp_mass"}), on="id")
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


def results_table(table, methods=METHODS, n_boot=200):
    metrics = {
        "ECE": ece,
        "ECE (eq-mass)": lambda c, y: ece(c, y, strategy="quantile"),
        "Brier": brier,
        "AUROC": auroc,
        "AURC": lambda c, y: risk_coverage(c, y)[2],
    }

    rows = []
    for method_name, col in methods.items(): # outer loop: the 4 methods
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


def plot_reliability(tbl, methods=METHODS, n_bins=10, strategy="quantile",
                     title=None, path=None):
    """Reliability diagram (top) + confidence histogram (bottom) for each method."""
    fig, axes = plt.subplots(2, len(methods), figsize=(4 * len(methods), 6.5),
                             sharex=True, gridspec_kw={"height_ratios": [3, 1]})

    for j, (name, col) in enumerate(methods.items()):
        conf, correct = clean(tbl[col], tbl["correct"])
        mc, acc, cnt = bin_stats(conf, correct, n_bins, strategy)
        e = ece(conf, correct, n_bins, strategy)

        # Top: reliability diagram
        ax = axes[0, j]
        ax.plot([0, 1], [0, 1], "--", color="gray", lw=1, label="Perfect calibration")
        ax.plot(mc, acc, "-", color="C0", lw=1.5)
        ax.scatter(mc, acc, s=20 + 200 * cnt / cnt.max(), color="C0", zorder=3,
                   label="Bins (size = # answers)")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_title(f"{name}\nECE = {e:.3f}  (n = {len(conf)})", fontsize=11)
        if j == 0:
            ax.set_ylabel("Accuracy")
            ax.legend(loc="upper left", fontsize=8)
        ax.grid(alpha=0.3)
        ax.set_xlabel("Confidence")
        ax.tick_params(labelbottom=True)

        # Bottom: histogram of confidences (log scale)
        hx = axes[1, j]
        hx.hist(conf, bins=20, range=(0, 1), color="C0", alpha=0.7)
        hx.set_yscale("log")
        hx.yaxis.set_minor_formatter(NullFormatter()) # hide cluttered minor tick labels
        hx.set_xlabel("Confidence")
        if j == 0:
            hx.set_ylabel("# answers")
        hx.grid(alpha=0.3)

    if title:
        fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    if path:
        fig.savefig(path + ".pdf")
        fig.savefig(path + ".png", dpi=200)
    return fig


def coverage_table(tbl, methods=METHODS, targets=(1.0, 0.9, 0.8, 0.5), n_boot=200):
    rows = []
    for name, col in methods.items():
        row = {"method": name}
        for t in targets:
            point, low, high = bootstrap_ci(lambda c, y: accuracy_at_coverage(c, y, t),
                                            tbl[col], tbl["correct"], n_boot=n_boot)
            row[f"{int(t*100)}%"] = f"{point:.3f} [{low:.3f}, {high:.3f}]"
        rows.append(row)
    return pd.DataFrame(rows)



def plot_risk_coverage(tbl, methods=METHODS, path=None):
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for name, col in methods.items():
        cov_, acc, aurc = risk_coverage(tbl[col], tbl["correct"])
        ax.plot(cov_, acc, label=f"{name} (AURC {aurc:.3f})")
    ax.axhline(tbl["correct"].mean(), color="gray", ls="--", lw=1, label="Accept everything")
    ax.set_xlabel("Coverage (fraction of answers accepted)")
    ax.set_ylabel("Accuracy of accepted answers")
    ax.set_xlim(0, 1); ax.set_ylim(0.6, 1.01)
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout()
    if path:
        fig.savefig(path + ".pdf"); fig.savefig(path + ".png", dpi=200)
    return fig