# AI assistance disclosure: An AI assistant (Gemini) was used to help structure,
# refine, and verify parts of this Python script, experimental workflow, and paper draft.


import csv
from collections import Counter
from pathlib import Path

# Optional plotting support; if matplotlib is not installed, text outputs still run.
try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

COLUMNS = ["buying", "maint", "doors", "persons", "lug_boot", "safety", "class"]
CLASSES = ["unacc", "acc", "good", "vgood"]


def load_car_data(filepath: Path) -> list[dict[str, str]]:
    """Load car.data (comma-separated, no header row)."""
    rows: list[dict[str, str]] = []
    with filepath.open("r", encoding="utf-8") as f:
        reader = csv.reader(f)
        for raw in reader:
            cleaned = [cell.strip() for cell in raw if cell.strip() != ""]
            if len(cleaned) == len(COLUMNS):
                rows.append(dict(zip(COLUMNS, cleaned)))
    if not rows:
        raise ValueError(f"No valid rows found in {filepath}")
    return rows


def algorithm_1_hierarchical_rules(row: dict[str, str]) -> str:
    """
    Algorithm 1: Deterministic hierarchical (safety- and capacity-first) rule set.
    Applies hard elimination/veto rules before evaluating cost, comfort, and boot size.
    """
    buying = row["buying"]
    maint = row["maint"]
    persons = row["persons"]
    lug_boot = row["lug_boot"]
    safety = row["safety"]

    # Rule 1: Insufficient capacity or low safety is unacceptable.
    if persons == "2" or safety == "low":
        return "unacc"

    # Rule 2: Medium safety allows only 'acc' under controlled cost/capacity.
    if safety == "med":
        if buying in {"vhigh", "high"} and maint in {"vhigh", "high"}:
            return "unacc"
        return "acc"

    # Rule 3: High safety branch.
    # High cost + high maintenance restricts outcome to 'acc' or 'unacc'.
    if buying == "vhigh" or maint == "vhigh":
        if buying == "vhigh" and maint == "vhigh":
            return "unacc"
        return "acc"

    # For low/medium buying and maintenance with high safety:
    if lug_boot == "big" and persons == "more" and buying in {"low", "med"} and maint in {"low", "med"}:
        return "vgood"

    if lug_boot in {"med", "big"} and maint != "high":
        return "good"

    return "acc"


def algorithm_2_weighted_scoring_rules(row: dict[str, str]) -> str:
    """
    Algorithm 2: Weighted scoring rule system with a safety/capacity veto rule.
    Converts categorical features into domain scores and maps total score to thresholds.
    """
    # Hard domain veto (mirrors strict safety/capacity requirement).
    if row["persons"] == "2" or row["safety"] == "low":
        return "unacc"

    buying_scores = {"low": 3, "med": 2, "high": 1, "vhigh": 0}
    maint_scores = {"low": 3, "med": 2, "high": 1, "vhigh": 0}
    doors_scores = {"2": 0, "3": 1, "4": 2, "5more": 2}
    persons_scores = {"2": -10, "4": 2, "more": 3}
    boot_scores = {"small": 0, "med": 1, "big": 2}
    safety_scores = {"low": -10, "med": 2, "high": 4}

    score = (
        buying_scores[row["buying"]]
        + maint_scores[row["maint"]]
        + doors_scores[row["doors"]]
        + persons_scores[row["persons"]]
        + boot_scores[row["lug_boot"]]
        + safety_scores[row["safety"]]
    )

    # Threshold rules mapping aggregate score to acceptability classes.
    if score >= 11:
        return "vgood"
    if score >= 9:
        return "good"
    if score >= 5:
        return "acc"
    return "unacc"


def compute_metrics(y_true: list[str], y_pred: list[str]) -> dict[str, object]:
    """Compute overall accuracy, macro precision/recall/F1, and per-class metrics."""
    total = len(y_true)
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    accuracy = correct / total if total else 0.0

    per_class: dict[str, dict[str, float]] = {}
    precisions, recalls, f1s = [], [], []

    for cls in CLASSES:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p == cls)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != cls and p == cls)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p != cls)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        per_class[cls] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": float(sum(1 for t in y_true if t == cls)),
        }
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)

    return {
        "accuracy": accuracy,
        "macro_precision": sum(precisions) / len(precisions),
        "macro_recall": sum(recalls) / len(recalls),
        "macro_f1": sum(f1s) / len(f1s),
        "per_class": per_class,
        "pred_counts": Counter(y_pred),
    }


def save_chart(metrics_a1: dict[str, object], metrics_a2: dict[str, object], out_path: Path) -> None:
    """Save a comparison chart if matplotlib is available."""
    if not HAS_MATPLOTLIB:
        print("Note: matplotlib not installed; skipping PNG chart generation.")
        return

    labels = ["Accuracy", "Macro Precision", "Macro Recall", "Macro F1"]
    a1_vals = [
        metrics_a1["accuracy"],
        metrics_a1["macro_precision"],
        metrics_a1["macro_recall"],
        metrics_a1["macro_f1"],
    ]
    a2_vals = [
        metrics_a2["accuracy"],
        metrics_a2["macro_precision"],
        metrics_a2["macro_recall"],
        metrics_a2["macro_f1"],
    ]

    x = range(len(labels))
    width = 0.36

    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars1 = ax.bar([i - width / 2 for i in x], a1_vals, width, label="Algorithm 1: Hierarchical Rules")
    bars2 = ax.bar([i + width / 2 for i in x], a2_vals, width, label="Algorithm 2: Weighted Scoring Rules")

    ax.set_ylabel("Score (0.0 - 1.0)")
    ax.set_title("Rule-Based AI Comparison on Car Evaluation Dataset")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    for bar in list(bars1) + list(bars2):
        h = bar.get_height()
        ax.annotate(
            f"{h:.2f}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    print(f"Saved chart to: {out_path.resolve()}")


def main() -> None:
    data_path = Path("car.data")
    if not data_path.exists():
        raise FileNotFoundError("car.data was not found in the current working directory.")

    rows = load_car_data(data_path)
    y_true = [r["class"] for r in rows]

    y_pred_a1 = [algorithm_1_hierarchical_rules(r) for r in rows]
    y_pred_a2 = [algorithm_2_weighted_scoring_rules(r) for r in rows]

    m1 = compute_metrics(y_true, y_pred_a1)
    m2 = compute_metrics(y_true, y_pred_a2)

    print(f"Total records evaluated: {len(rows)}")
    print(f"True class counts: {dict(Counter(y_true))}\n")

    for name, m in [("Algorithm 1 (Hierarchical Rules)", m1), ("Algorithm 2 (Weighted Scoring Rules)", m2)]:
        print(f"=== {name} ===")
        print(f"Accuracy       : {m['accuracy']:.4f}")
        print(f"Macro Precision: {m['macro_precision']:.4f}")
        print(f"Macro Recall   : {m['macro_recall']:.4f}")
        print(f"Macro F1-Score : {m['macro_f1']:.4f}")
        print(f"Predicted class counts: {dict(m['pred_counts'])}")
        for cls, vals in m["per_class"].items():
            print(
                f"  Class '{cls:5s}' -> P: {vals['precision']:.3f}, "
                f"R: {vals['recall']:.3f}, F1: {vals['f1']:.3f} (n={int(vals['support'])})"
            )
        print()

    save_chart(m1, m2, Path("rule_comparison.png"))


if __name__ == "__main__":
    main()