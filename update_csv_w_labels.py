from pathlib import Path

import pandas as pd


PREDICTION_PATH = Path(
    "/mnt/data/youngsook/AsymMirai/"
    "preds/asymmirai_all_predictions_5_year.csv"
)

results = pd.read_csv(PREDICTION_PATH)

metadata = pd.read_csv(
    "/mnt/data/youngsook/AsymMirai/"
    "EMBED_filelist_1.csv"
)

exam_ground_truth = (
    metadata.groupby("exam_id", as_index=False)
    .agg(
        patient_id=("patient_id", "first"),
        years_to_cancer=(
            "years_to_cancer",
            "min",
        ),
        years_to_last_followup=(
            "years_to_last_followup",
            "max",
        ),
    )
)

# exam_ground_truth["dataset_label"] = (
#     exam_ground_truth["years_to_cancer"] < 15
# ).astype(int)

exam_ground_truth["label_4yr"] = (
    exam_ground_truth["years_to_cancer"] < 5
).astype(int)

results = results.merge(
    exam_ground_truth,
    on="exam_id",
    how="left",
    validate="one_to_one",
)

results["predicted_class"] = (
    results[
        ["prediction_neg", "prediction_pos"]
    ]
    .to_numpy()
    .argmax(axis=1)
)

# results["correct_dataset_label"] = (
#     results["predicted_class"]
#     == results["dataset_label"]
# ).astype(int)

results["correct_4yr"] = (
    results["predicted_class"]
    == results["label_4yr"]
).astype(int)

results.to_csv(
    PREDICTION_PATH,
    index=False,
)

print(results.head())
print(
    "Four-year accuracy:",
    results["correct_4yr"].mean(),
)