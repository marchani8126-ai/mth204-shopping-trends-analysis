"""Compare a local LLM against ordinary linear regression.

Trains a LinearRegression on Age -> Purchase Amount (USD) using all but 20
randomly chosen rows, then asks a local Ollama model to predict the same 20
rows from age alone, and reports the Mean Absolute Error of both.

Usage:
    python llm_vs_regression.py

Notes:
  * The brief says to use the "llama3" model. The tag installed on this machine
    is "llama3.1:8b", so that is what MODEL points at.
  * The Ollama server must be running (`ollama serve`).
"""

import json
import re
import sys

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

try:
    import ollama
except ImportError:
    sys.exit(
        "The 'ollama' package is not installed. Install it with:\n"
        f"    {sys.executable} -m pip install ollama"
    )

CSV_PATH = "shopping_trends.csv"
RESULTS_PATH = "llm_vs_regression_results.json"
MODEL = "llama3.1:8b"
N_TEST = 20
SEED = 42
FEATURE = "Age"
TARGET = "Purchase Amount (USD)"

PROMPT_TEMPLATE = (
    "You are a predictive model. Based on a customer's Age of {age}, what is "
    "their Purchase Amount in USD? Respond with ONLY an integer number and "
    "nothing else."
)


def parse_integer(text):
    """Pull the first integer out of the model's reply, or return None."""
    if not text:
        return None
    match = re.search(r"-?\d+", text.replace(",", ""))
    return int(match.group()) if match else None


def split_data(df):
    """Hold out N_TEST rows at random; everything else becomes the training set."""
    test = df.sample(n=N_TEST, random_state=SEED)
    train = df.drop(test.index)
    return train, test


def fit_linear_regression(train, test):
    """Fit Age -> Purchase Amount and return the test-set predictions."""
    model = LinearRegression()
    model.fit(train[[FEATURE]].to_numpy(), train[TARGET].to_numpy())
    predictions = model.predict(test[[FEATURE]].to_numpy())
    return model, predictions


def check_server():
    """Fail early with a useful message if Ollama is not reachable."""
    try:
        ollama.list()
    except Exception as exc:
        sys.exit(
            f"Cannot reach the Ollama server ({exc}).\n"
            "Start it with:  ollama serve"
        )


def predict_with_llm(ages):
    """Ask the local model for a purchase amount for each age.

    Returns a list of (raw_response, parsed_or_None) pairs.
    """
    results = []
    for position, age in enumerate(ages, start=1):
        prompt = PROMPT_TEMPLATE.format(age=age)
        try:
            response = ollama.generate(
                model=MODEL,
                prompt=prompt,
                options={"temperature": 0, "num_predict": 16},
            )
            raw = (response.get("response") or "").strip()
            value = parse_integer(raw)
        except Exception as exc:
            raw = f"<error: {exc}>"
            value = None

        flag = "" if value is not None else "  <- could not parse a number"
        print(f"  [{position:2d}/{len(ages)}] age={age:<3} -> {raw!r}{flag}")
        results.append((raw, value))
    return results


def main():
    df = pd.read_csv(CSV_PATH)
    print(f"Loaded {len(df):,} rows from {CSV_PATH}")

    train, test = split_data(df)
    print(
        f"Train rows: {len(train):,} | Test rows: {len(test):,} "
        f"(random_state={SEED})\n"
    )

    print("--- Linear Regression ---")
    model, lr_predictions = fit_linear_regression(train, test)
    mae_lr = mean_absolute_error(test[TARGET].to_numpy(), lr_predictions)
    print(f"  slope={model.coef_[0]:.4f}  intercept={model.intercept_:.4f}")
    print(f"  MAE = {mae_lr:.2f} USD\n")

    print(f"--- Local LLM ({MODEL}) ---")
    check_server()
    ages = test[FEATURE].tolist()
    llm_results = predict_with_llm(ages)
    print()

    llm_predictions = [value for _, value in llm_results if value is not None]
    parse_errors = len(llm_results) - len(llm_predictions)
    actual = test[TARGET].to_numpy()

    if llm_predictions:
        # Keep the actuals aligned with the rows that produced valid numbers.
        pairs = [
            (row_actual, value)
            for row_actual, (_, value) in zip(actual, llm_results)
            if value is not None
        ]
        mae_llm = mean_absolute_error(
            [a for a, _ in pairs], [v for _, v in pairs]
        )
    else:
        mae_llm = None

    print("=" * 62)
    print(f"{'Model':<28}{'MAE (USD)':>14}{'Notes':>20}")
    print("-" * 62)
    print(f"{'Linear Regression':<28}{mae_lr:>14.2f}{'':>20}")
    if mae_llm is None:
        print(f"{'Local LLM':<28}{'n/a':>14}{'no valid output':>20}")
    else:
        note = f"{len(llm_predictions)}/{N_TEST} parsed"
        print(f"{f'Local LLM ({MODEL})':<28}{mae_llm:>14.2f}{note:>20}")
    print("=" * 62)

    print(f"\nLLM parse errors: {parse_errors} of {N_TEST}")
    if mae_llm is not None:
        difference = mae_llm - mae_lr
        winner = "Linear Regression" if mae_lr < mae_llm else "Local LLM"
        print(f"Better model: {winner} (by {abs(difference):.2f} USD MAE)")

    print("\nPer-row detail:")
    print(f"  {'Age':>4} {'Actual':>7} {'LinReg':>7} {'LLM':>7}")
    for age, row_actual, lr_value, (_, llm_value) in zip(
        test[FEATURE], test[TARGET], lr_predictions, llm_results
    ):
        llm_display = "err" if llm_value is None else str(llm_value)
        print(f"  {age:>4} {row_actual:>7} {lr_value:>7.1f} {llm_display:>7}")

    summary = {
        "model": MODEL,
        "n_test": N_TEST,
        "seed": SEED,
        "lr_mae": round(float(mae_lr), 4),
        "llm_mae": None if mae_llm is None else round(float(mae_llm), 4),
        "llm_parse_errors": parse_errors,
        "lr_slope": round(float(model.coef_[0]), 6),
        "lr_intercept": round(float(model.intercept_), 4),
        "examples": [
            {"age": int(age), "actual": int(actual_value), "llm": int(value)}
            for age, actual_value, (_, value) in zip(ages, actual, llm_results)
            if value is not None
        ][:3],
    }
    with open(RESULTS_PATH, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(f"\nResults written to {RESULTS_PATH}")


if __name__ == "__main__":
    main()