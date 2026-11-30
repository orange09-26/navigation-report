from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

import pilot
import ensemble_selector_pilot as selector


def hydrate_cases(raw: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cases = []
    for case in raw:
        item = dict(case)
        item["features"] = np.asarray(case["features"], dtype=np.float64)
        item["branch_count"] = len(case["method_scores"]["no_prediction"])
        item["best_method"] = min(
            case["method_regrets"],
            key=lambda method: (
                case["method_regrets"][method],
                {"logistic": 0, "unet": 1, "no_prediction": 2}[method],
            ),
        )
        cases.append(item)
    return cases


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cases",
        default="results/ensemble_selector_v2_gain/selector_cases.json",
    )
    parser.add_argument(
        "--out",
        default="results/ensemble_selector_v2_gain",
    )
    args = parser.parse_args()

    root = Path(__file__).parent
    raw = json.loads((root / args.cases).read_text(encoding="utf-8"))
    train_cases = hydrate_cases(raw["selector_train"])
    validation_cases = hydrate_cases(raw["selector_validation"])
    test_cases = hydrate_cases(raw["selector_test"])

    train_x = np.stack([case["features"] for case in train_cases])
    train_y = np.asarray([case["best_method"] for case in train_cases])
    selector_validation = []
    selector_models = {}
    for candidate in selector.selector_candidates():
        model = candidate["factory"]()
        model.fit(train_x, train_y)
        result = selector.evaluate_selector(model, validation_cases)
        result["name"] = candidate["name"]
        selector_validation.append(result)
        selector_models[candidate["name"]] = model
    best_selector = min(
        selector_validation,
        key=lambda row: (row["mean_regret"], -row["branch_top1_accuracy"]),
    )
    best_selector_model = selector_models[best_selector["name"]]

    gain_x = np.stack([case["features"] for case in train_cases])
    gain_y = np.asarray(
        [
            case["method_regrets"]["no_prediction"]
            - case["method_regrets"]["logistic"]
            for case in train_cases
        ],
        dtype=np.float64,
    )
    gain_validation = []
    gain_models = {}
    for candidate in selector.regression_candidates():
        regressor = candidate["factory"]()
        regressor.fit(gain_x, gain_y)
        gain_models[candidate["name"]] = regressor
        for threshold in (-0.5, 0.0, 0.25, 0.5, 1.0):
            result = selector.evaluate_gate(
                validation_cases, regressor, threshold
            )
            result["name"] = candidate["name"]
            result["threshold"] = threshold
            gain_validation.append(result)
    best_gain = min(
        gain_validation,
        key=lambda row: (
            row["mean_regret"],
            row["p95_regret"],
            row["logistic_rate"],
            -row["branch_top1_accuracy"],
        ),
    )
    best_gain_model = gain_models[best_gain["name"]]

    summary = []
    for method in ("logistic", "unet", "no_prediction"):
        row = selector.fixed_method_summary(test_cases, method)
        row["method"] = method
        summary.append(row)
    selector_result = selector.evaluate_selector(
        best_selector_model, test_cases
    )
    selector_result["method"] = f"selector_{best_selector['name']}"
    summary.append(selector_result)
    gain_result = selector.evaluate_gate(
        test_cases,
        best_gain_model,
        float(best_gain["threshold"]),
    )
    gain_result["method"] = (
        f"gain_gate_{best_gain['name']}_t{best_gain['threshold']}"
    )
    summary.append(gain_result)

    rows = []
    for case in test_cases:
        selector_choice = str(
            best_selector_model.predict(case["features"][None, :])[0]
        )
        selector_regret = case["method_regrets"][selector_choice]
        rows.append(
            {
                "map_id": case["map_id"],
                "episode": case["episode"],
                "step": case["step"],
                "method": f"selector_{best_selector['name']}",
                "selected_source": selector_choice,
                "branch_count": case["branch_count"],
                "top1_correct": int(abs(selector_regret) < 1e-9),
                "regret": selector_regret,
                "regret_clipped": min(selector_regret, 50.0),
                "best_second_gap": case["best_second_gap"],
                **case["map_metrics"],
            }
        )
        gain = float(
            best_gain_model.predict(case["features"][None, :])[0]
        )
        gain_choice = (
            "logistic" if gain > float(best_gain["threshold"])
            else "no_prediction"
        )
        gain_regret = case["method_regrets"][gain_choice]
        rows.append(
            {
                "map_id": case["map_id"],
                "episode": case["episode"],
                "step": case["step"],
                "method": (
                    f"gain_gate_{best_gain['name']}_"
                    f"t{best_gain['threshold']}"
                ),
                "selected_source": gain_choice,
                "branch_count": case["branch_count"],
                "top1_correct": int(abs(gain_regret) < 1e-9),
                "regret": gain_regret,
                "regret_clipped": min(gain_regret, 50.0),
                "best_second_gap": case["best_second_gap"],
                **case["map_metrics"],
            }
        )

    out_dir = (root / args.out).resolve()
    pilot.write_outputs(
        out_dir,
        rows,
        summary,
        {
            "selector_train_cases": len(train_cases),
            "selector_validation_cases": len(validation_cases),
            "selector_test_cases": len(test_cases),
            "selected_selector": best_selector,
            "selector_validation": selector_validation,
            "selected_gain_gate": best_gain,
            "gain_validation": gain_validation,
            "note": (
                "Post-analysis of saved map-disjoint selector cases. "
                "Gain gate predicts regret improvement over known-map fallback."
            ),
        },
    )
    for row in summary:
        print(
            f"{row['method']}: top1={row['branch_top1_accuracy']:.4f} "
            f"regret={row['mean_regret']:.3f} p95={row['p95_regret']:.3f}"
        )
    print(f"selected_selector={best_selector['name']}")
    print(f"selected_gain={best_gain}")
    print(f"results={out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
