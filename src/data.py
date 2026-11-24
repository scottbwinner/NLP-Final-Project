from datasets import get_dataset_config_names, load_dataset
from collections import Counter
from datasets.utils.logging import set_verbosity_error
import pandas as pd
import os
os.makedirs("data", exist_ok=True)

set_verbosity_error()

DATASET_ID = "edinburgh-dawg/mmlu-redux-2.0"
SEED = 18

configs = get_dataset_config_names(DATASET_ID)

# Category maps from https://github.com/hendrycks/test/blob/master/categories.py

subcategories = {
    "abstract_algebra": ["math"],
    "anatomy": ["health"],
    "astronomy": ["physics"],
    "business_ethics": ["business"],
    "clinical_knowledge": ["health"],
    "college_biology": ["biology"],
    "college_chemistry": ["chemistry"],
    "college_computer_science": ["computer science"],
    "college_mathematics": ["math"],
    "college_medicine": ["health"],
    "college_physics": ["physics"],
    "computer_security": ["computer science"],
    "conceptual_physics": ["physics"],
    "econometrics": ["economics"],
    "electrical_engineering": ["engineering"],
    "elementary_mathematics": ["math"],
    "formal_logic": ["philosophy"],
    "global_facts": ["other"],
    "high_school_biology": ["biology"],
    "high_school_chemistry": ["chemistry"],
    "high_school_computer_science": ["computer science"],
    "high_school_european_history": ["history"],
    "high_school_geography": ["geography"],
    "high_school_government_and_politics": ["politics"],
    "high_school_macroeconomics": ["economics"],
    "high_school_mathematics": ["math"],
    "high_school_microeconomics": ["economics"],
    "high_school_physics": ["physics"],
    "high_school_psychology": ["psychology"],
    "high_school_statistics": ["math"],
    "high_school_us_history": ["history"],
    "high_school_world_history": ["history"],
    "human_aging": ["health"],
    "human_sexuality": ["culture"],
    "international_law": ["law"],
    "jurisprudence": ["law"],
    "logical_fallacies": ["philosophy"],
    "machine_learning": ["computer science"],
    "management": ["business"],
    "marketing": ["business"],
    "medical_genetics": ["health"],
    "miscellaneous": ["other"],
    "moral_disputes": ["philosophy"],
    "moral_scenarios": ["philosophy"],
    "nutrition": ["health"],
    "philosophy": ["philosophy"],
    "prehistory": ["history"],
    "professional_accounting": ["other"],
    "professional_law": ["law"],
    "professional_medicine": ["health"],
    "professional_psychology": ["psychology"],
    "public_relations": ["politics"],
    "security_studies": ["politics"],
    "sociology": ["culture"],
    "us_foreign_policy": ["politics"],
    "virology": ["health"],
    "world_religions": ["philosophy"],
}

categories = {
    "STEM": ["physics", "chemistry", "biology", "computer science", "math", "engineering"],
    "humanities": ["history", "philosophy", "law"],
    "social sciences": ["politics", "culture", "economics", "geography", "psychology"],
    "other": ["other", "business", "health"],
}

# Step 1: invert categories -> {"physics": "STEM", "history": "humanities", ...}
subcat_to_cat = {}
for cat, subcats in categories.items():
    for subcat in subcats:
        subcat_to_cat[subcat] = cat


# Step 2: chain the lookups -> {"anatomy": "other", "college_physics": "STEM", ...}
subject_to_cat = {}
for subject, subcats in subcategories.items():
    subject_to_cat[subject] = subcat_to_cat[subcats[0]]


subject_to_subcat = {}
for subject, subcats in subcategories.items():
    subject_to_subcat[subject] = subcats[0]


assert len(subject_to_cat) == 57
assert set(configs) == set(subject_to_cat), set(configs) ^ set(subject_to_cat)
print(Counter(subject_to_cat.values()))


rows = []
for config in configs:
    ds = load_dataset(DATASET_ID, config, split="test")
    for i, ex in enumerate(ds):
        row = {}
        row["id"] = f"{config}-{i}"
        row["subject"] = config
        row["subcategory"] = subject_to_subcat[config]
        row["category"] = subject_to_cat[config]
        row["question"] = ex["question"]
        row["choices"] = list(ex["choices"])
        row["answer"] = ex["answer"]
        row["correct_answer"] = ex["correct_answer"]
        row["error_type"] = ex["error_type"].strip()
        rows.append(row)

print(len(rows))
print(Counter(r["category"] for r in rows))
print(Counter(r["error_type"] for r in rows))

df = pd.DataFrame(rows)
clean_df = df[df["error_type"] == "ok"]

frac = 2000 / len(clean_df)
sample_df = clean_df.groupby("subject", group_keys=False).sample(frac=frac, random_state=SEED)

calibration_df = sample_df.groupby("subject", group_keys=False).sample(frac=0.3, random_state=SEED)
test_df = sample_df.drop(calibration_df.index)
pilot_df = test_df.groupby("subject", group_keys=False).sample(frac=.14, random_state=SEED)
flagged_df = df[df["error_type"] == "wrong_groundtruth"]

calibration_df.to_json("data/calib.jsonl", orient="records", lines=True, force_ascii=False)
test_df.to_json("data/test.jsonl", orient="records", lines=True, force_ascii=False)
pilot_df.to_json("data/pilot.jsonl", orient="records", lines=True, force_ascii=False)
flagged_df.to_json("data/flagged.jsonl", orient="records", lines=True, force_ascii=False)

print("sample:", len(sample_df), "calib:", len(calibration_df),
      "test:", len(test_df), "pilot:", len(pilot_df), "flagged:", len(flagged_df))

# No overlap between calibration and test
assert set(calibration_df["id"]).isdisjoint(test_df["id"])
# Pilot is a subset of test
assert set(pilot_df["id"]) <= set(test_df["id"])
# Every subject appears in both splits
assert calibration_df["subject"].nunique() == 57 and test_df["subject"].nunique() == 57

print(calibration_df["category"].value_counts())
print(test_df["category"].value_counts())
print(calibration_df.groupby("subject").size().describe())