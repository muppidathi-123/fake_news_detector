"""Turn executed classical-model metrics into a readable comparison report."""

import argparse
import json
from pathlib import Path


def write_comparison_report(
    metrics_path="reports/generated/classical_comparison.json",
    report_path="reports/ml_comparison.md",
    transformer_metrics_path="reports/generated/transformer_test_metrics.json",
    transformer_validation_path="models/transformer/validation_metrics.json",
):
    source = Path(metrics_path)
    metrics = json.loads(source.read_text(encoding="utf-8")) if source.exists() else {}
    transformer_test = Path(transformer_metrics_path)
    transformer_validation = Path(transformer_validation_path)
    has_transformer = transformer_test.exists() and transformer_validation.exists()
    if not metrics and not has_transformer:
        raise FileNotFoundError("No generated metrics found. Train or evaluate a model first.")
    lines = [
        "# Model comparison",
        "",
        "These metrics were generated from the executed training run. The test split must not be used for tuning.",
        "",
    ]
    if metrics:
        lines.extend([
            "## Classical models",
            "",
            "| Model | Validation F1 | Test F1 | Validation ROC-AUC | Test ROC-AUC |",
            "|---|---:|---:|---:|---:|",
        ])
        for name, values in metrics.items():
            validation, test = values["validation"], values["test"]
            lines.append(f"| {name} | {validation['f1_macro']:.4f} | {test['f1_macro']:.4f} | {validation['roc_auc']:.4f} | {test['roc_auc']:.4f} |")
    if has_transformer:
        test_values = json.loads(transformer_test.read_text(encoding="utf-8"))
        validation_values = json.loads(transformer_validation.read_text(encoding="utf-8"))
        lines.extend([
            "",
            "## Transformer comparison",
            "",
            "These transformer metrics are included only when the transformer has been trained and evaluated separately.",
            "",
            "| Model | Validation F1 | Test F1 | Test ROC-AUC |",
            "|---|---:|---:|---:|",
            f"| transformer | {validation_values.get('eval_f1_macro', 0.0):.4f} | {test_values['f1']:.4f} | {test_values['roc_auc']:.4f} |",
        ])
    lines.extend([
        "",
        "## Interpretation rules",
        "",
        "- Select the production candidate using validation performance and operational constraints.",
        "- Use the test metrics once for final reporting; do not tune against them.",
        "- The API uses `inconclusive` when the highest class probability is between 0.50 and 0.60. This is a starting policy and must be calibrated using validation coverage and error analysis.",
        "- High ISOT scores may reflect publisher and formatting leakage; they are not real-world truth accuracy.",
    ])
    output = Path(report_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", default="reports/generated/classical_comparison.json")
    parser.add_argument("--report", default="reports/ml_comparison.md")
    parser.add_argument("--transformer-metrics", default="reports/generated/transformer_test_metrics.json")
    parser.add_argument("--transformer-validation", default="models/transformer/validation_metrics.json")
    args = parser.parse_args()
    write_comparison_report(args.metrics, args.report, args.transformer_metrics, args.transformer_validation)
    print(f"Comparison report written to {args.report}")

