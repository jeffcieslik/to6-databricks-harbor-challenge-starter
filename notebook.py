# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# dependencies = [
#   "shap==0.49.1",
# ]
# ///
# MAGIC %md
# MAGIC # The Harbor group's list
# MAGIC Follow CHALLENGE.md. These headings are a starting point; implement and check each stage yourself.
# MAGIC
# MAGIC Use the assigned serverless Python 3.12 environment. It supplies Spark, MLflow and scikit-learn.
# MAGIC Check the runtime, install SHAP, then restart Python before setup.

# COMMAND ----------

import sys

if sys.version_info[:2] != (3, 12):
    raise RuntimeError(f"Select the assigned serverless Python 3.12 environment, then rerun. Current: {sys.version}")

# COMMAND ----------

# MAGIC %pip install shap==0.49.1

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# Given browser setup
import hashlib
from pathlib import Path

INPUT_SCHEMA = "training.to6_challenge4_inputs"
CLOSED_TABLE = f"{INPUT_SCHEMA}.closed_returns"
NEW_TABLE = f"{INPUT_SCHEMA}.new_returns"
workspace_user = spark.sql("SELECT current_user() AS username").first()["username"]
EXPERIMENT = f"/Users/{workspace_user}/week-04-challenge"  # your MLflow experiment for this task
OUTPUT_SCHEMA = "training.to6_c4_" + hashlib.sha256(workspace_user.encode("utf-8")).hexdigest()[:12]  # if you save tables
# This notebook's own folder, found when the cell runs: no path is typed into this file, so none is pushed.
_notebook_path = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
TASK_ROOT = Path("/Workspace" + _notebook_path).parent
OUTPUTS = TASK_ROOT / "outputs"  # your exports go here
print({"closed": CLOSED_TABLE, "new": NEW_TABLE, "output_schema": OUTPUT_SCHEMA,
       "outputs": "outputs/ beside this notebook"})

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Know the group's result
# MAGIC See CHALLENGE.md, outcome 1, and rule 4.

# COMMAND ----------

# Your work here.

# Outcome 1: Know the group's result. Say what the label records. Count its values before training, and set the accuracy every candidate must beat.

# Rule 4: A result is only a closed examination's result. An empty exam_result is neither outcome.

columns = spark.table("training.to6_challenge4_inputs.closed_returns").columns
print(len(columns), "columns:", ", ".join(columns))

# find the label
from pyspark.sql import functions as F

closed = spark.table(CLOSED_TABLE)

print("Label: exam_result records the group's result for a closed examination: 'change' (the examination changed\n"
      "the tax as filed) or 'no change'. It is written by the case records when the examination closes, so it is\n"
      "only a target, never a feature. An empty exam_result means the examination had not closed: it is neither\n"
      "outcome, so those rows are dropped (rule 4), not counted as 'no change'.")

# Count every value, including empty, overall and by tax year, before any training.
result = F.coalesce(F.trim(F.col("exam_result")), F.lit(""))
counted = closed.withColumn("result", F.when(result == "", F.lit("(empty)")).otherwise(result))
counted.groupBy("result").count().orderBy("result").show()
counted.groupBy("tax_year").pivot("result").count().orderBy("tax_year").show()

# Rule 4: keep only closed results, with a 1/0 label (1 = change).
labeled = (closed.filter(F.col("exam_result").isin("change", "no change"))
                 .withColumn("label", (F.col("exam_result") == "change").cast("int")))
unexpected = closed.filter(F.col("exam_result").isNotNull() & ~F.col("exam_result").isin("change", "no change")).count()
assert unexpected == 0, f"{unexpected} rows hold a result other than change / no change"

train_lab = labeled.filter(F.col("tax_year").between(2020, 2022))
hold_lab = labeled.filter(F.col("tax_year") == 2023)

# Baseline: always predict the training years' majority class, judged on the 2023 closed results (rule 5).
train_change_rate = train_lab.agg(F.avg("label")).first()[0]
majority = 1 if train_change_rate > 0.5 else 0
hold_n = hold_lab.count()
hold_change = hold_lab.filter("label = 1").count()
BASELINE_ACCURACY = (hold_change if majority == 1 else hold_n - hold_change) / hold_n

print(f"Closed results 2020-2022: {train_lab.count()}, change rate {train_change_rate:.3f}; majority = "
      f"{'change' if majority else 'no change'}")
print(f"2023 closed results: {hold_n} ({hold_change} change, {hold_n - hold_change} no change)")
print(f"Accuracy every candidate must beat on 2023 (always '{'change' if majority else 'no change'}'): {BASELINE_ACCURACY:.4f}")
print("Because about 9 in 10 closed examinations end with no change, accuracy alone rewards a model that never\n"
      "flags a return; the candidates are also judged on precision and recall for 'change'.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Choose what the model may learn from
# MAGIC See CHALLENGE.md, outcome 2, and rules 1 to 3.

# COMMAND ----------

# Your work here.
# Outcome 2: Choose what the model may learn from. Defend each feature you keep by its source field, its reason and its timing; name the columns you leave out, in one line. Handle empty amounts so that a missing amount and a true zero stay different.

# Rule 1: Learn only from what is known when a new return is scored, before anyone selects it.

# Rule 3: synthetic_group is for the question about groups only; it is never a feature.


import pandas as pd

# Empty and zero counts for every amount: only withholding_amt has empties, and a true 0 is a different value.
for amount in ["wages_amt", "wages_prior_year_amt", "agi_amt", "deduction_amt", "total_tax_amt", "withholding_amt"]:
    spark.sql(f"select '{amount}' as amount, count(*) as returns, count({amount}) as filled, "
              f"count(*) - count({amount}) as empty, count_if({amount} = 0) as true_zero "
              f"from {CLOSED_TABLE}").show()



print("When withholding_amt is null we do not know what the data is.  When it is 0 we know the withholding_amt is 0.")


feature_record = pd.DataFrame([
    # feature, source field, reason, timing
    ("deduction_amt", "Form 1040 body, when filed",
     "a deduction large for the income reported is a common place for an examination to change the tax",
     "known when scored: on the return as filed"),
    ("prior_year_amended", "the group's filing records, before this year's return is filed",
     "a filer who corrected last year's return may have more to correct this year",
     "known when scored: recorded before this return arrives"),
    ("wages_amt", "Form 1040 body, when filed",
     "wages to agi ratio could indicate an issue.",  # your reason
     "known when scored: on the return as filed"),
    ("wages_prior_year_amt", "the previous year's Form 1040 body",
     "A large change in wages may change tax amount",  # your reason
     "known when scored: filed a year earlier"),
    ("agi_amt", "Form 1040 body, when filed",
     "a large agi with small tax could indicate issues.",  # your reason
     "known when scored: on the return as filed"),
    ("total_tax_amt", "Form 1040 body, when filed",
     "a low tax to agi ratio could indicate issues.",  # your reason
     "known when scored: on the return as filed"),
    ("withholding_amt", "Form 1040 body, when filed; empty where the extract holds no amount",
     "the withholding amount can indicate problems if the taxpayer is not withholding enough tax.",  # your reason
     "known when scored: on the return as filed"),
    ("withholding_missing", "withholding_amt, empty or not (1 = empty, 0 = an amount, including a true 0)",
     "keeps a missing withholding amount apart from a true 0 after the empty amount is filled with 0",
     "known when scored: whether the amount is empty shows on the return as filed"),
], columns=["feature", "source_field", "reason", "timing"])
display(feature_record)

still_blank = feature_record.loc[feature_record["reason"].str.strip() == "", "feature"].tolist()
if still_blank:
    print("Write a reason for:", ", ".join(still_blank))

print("Empty amounts: the training cell adds withholding_missing (1 when withholding_amt is empty) and then fills "
      "the empty amount with 0, so a missing amount and a true 0 stay different.")

print("Left out: return_id (identifies the return), filer_zip (where the filer lives, rule 2), "
      "synthetic_group (rule 3), posted_adjustment_amt and exam_result (written when a case closes, rule 1), "
      "tax_year (it doesn't vary within a list year).")




# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Train and record two candidates
# MAGIC See CHALLENGE.md, outcome 3, and rules 5 and 6.
# MAGIC Record each candidate as its own run in `EXPERIMENT`. Call the helper below after logging both final runs' metrics.

# COMMAND ----------

# Your work here.

# outcome 3 Train and record two candidates. Record each as its own run; compare them from the runs, beside the accuracy they must beat. Call the notebook's export helper with the two run IDs from this execution to write outputs/runs.csv.

# rule 5 Learn from tax years 2020 to 2022, judge on 2023, list from 2024. The 2023 returns never train a model or any step fitted to the data.

# rule 6 Two candidates of different model types, each recorded as its own MLflow run, compared from what the runs recorded.


# 1. The training and validation tables (rule 5): learn from 2020-2022, judge on 2023.
#    The notebook (re)creates them from the input table, so a replay from the inputs builds the same tables.
TRAIN_TABLE = f"{OUTPUT_SCHEMA}.training"    # tax years 2020-2022
VALID_TABLE = f"{OUTPUT_SCHEMA}.validation"  # tax year 2023
spark.sql(f"CREATE OR REPLACE TABLE {TRAIN_TABLE} AS SELECT * FROM {CLOSED_TABLE} WHERE tax_year BETWEEN 2020 AND 2022")
spark.sql(f"CREATE OR REPLACE TABLE {VALID_TABLE} AS SELECT * FROM {CLOSED_TABLE} WHERE tax_year = 2023")

# Read them in a fixed order (by return_id) so every run sees the same rows in the same order.
train = spark.table(TRAIN_TABLE).orderBy("return_id").toPandas()
valid = spark.table(VALID_TABLE).orderBy("return_id").toPandas()
assert set(train["tax_year"]) == {2020, 2021, 2022} and set(valid["tax_year"]) == {2023}


# 2. The features known before selection (see Outcome 2), and the label. An empty amount is read as 0.
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

train = train[train["exam_result"].notna()].copy()  # leave out the returns with an empty label (rule 4)
valid = valid[valid["exam_result"].notna()].copy()

for df in (train, valid):
    df["withholding_missing"] = df["withholding_amt"].isna().astype(int)  # keeps an empty amount apart from a true 0

features = ["wages_amt", "wages_prior_year_amt", "agi_amt", "deduction_amt",
            "total_tax_amt", "prior_year_amended",
            "withholding_amt", "withholding_missing"]  # each known before selection

X_train, y_train = train[features].fillna(0), (train["exam_result"] == "change").astype(int)  # an empty amount read as 0;
X_valid, y_valid = valid[features].fillna(0), (valid["exam_result"] == "change").astype(int)  # withholding_missing says which
print(len(X_train), "training rows and", len(X_valid), "validation rows have a label")
print("Withholding amounts read as 0 because they were empty:", int(train["withholding_missing"].sum()), "in training,",
      int(valid["withholding_missing"].sum()), "in validation")





# COMMAND ----------

# Given: export just this execution's two MLflow runs. Call after both are finished.
import mlflow
import pandas as pd


def export_candidate_runs(first_run_id, second_run_id):
    experiment = mlflow.get_experiment_by_name(EXPERIMENT)
    if experiment is None or first_run_id == second_run_id:
        raise ValueError("Use two distinct finished runs from this experiment.")
    rows = []
    for run_id in (first_run_id, second_run_id):
        run = mlflow.get_run(run_id)
        if run.info.status != "FINISHED" or run.info.experiment_id != experiment.experiment_id:
            raise ValueError("A candidate run is unfinished or belongs to another experiment.")
        row = {"run_id": run_id, "run_name": run.data.tags.get("mlflow.runName")}
        row.update({f"params.{k}": v for k, v in run.data.params.items()})
        row.update({f"metrics.{k}": v for k, v in run.data.metrics.items()})
        rows.append(row)
    OUTPUTS.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(OUTPUTS / "runs.csv", index=False)

# COMMAND ----------

# DBTITLE 1,Train, record and compare two candidates
# Rule 5: fit on 2020-2022 (X_train) only, judge on 2023 (X_valid). Rule 6: two model types, one MLflow run each.
import mlflow
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score, average_precision_score

assert "X_train" in globals(), "Run the cell above that builds X_train / X_valid first."
mlflow.set_experiment(EXPERIMENT)

# The accuracy every candidate must beat: always predict the 2020-2022 majority class, judged on 2023.
majority = int(y_train.mean() > 0.5)
baseline_accuracy = float((y_valid == majority).mean())

candidates = {
    "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),  # scaler fitted on 2020-2022 only
    "decision_tree": DecisionTreeClassifier(max_depth=4, min_samples_leaf=20, random_state=0),
}

models, run_ids = {}, {}
for name, model in candidates.items():
    with mlflow.start_run(run_name=name) as run:
        model.fit(X_train, y_train)
        score = model.predict_proba(X_valid)[:, 1]  # score = chance of 'change'
        pred = (score >= 0.5).astype(int)
        mlflow.log_params({"model_type": name, "features": ",".join(features),
                           "train_years": "2020-2022", "judge_year": "2023",
                           "train_rows": len(X_train), "valid_rows": len(X_valid)})
        if name == "decision_tree":
            mlflow.log_params({"max_depth": 4, "min_samples_leaf": 20})
        mlflow.log_metrics({
            "valid_accuracy": accuracy_score(y_valid, pred),
            "baseline_accuracy": baseline_accuracy,
            "valid_precision": precision_score(y_valid, pred, zero_division=0),
            "valid_recall": recall_score(y_valid, pred, zero_division=0),
            "valid_roc_auc": roc_auc_score(y_valid, score),
            "valid_average_precision": average_precision_score(y_valid, score),
        })
    models[name], run_ids[name] = model, run.info.run_id

# Compare from what the runs recorded, not from the variables above.
recorded = mlflow.search_runs(experiment_names=[EXPERIMENT],
                              filter_string="attributes.run_id IN ('" + "','".join(run_ids.values()) + "')")
cols = ["tags.mlflow.runName", "metrics.valid_accuracy", "metrics.baseline_accuracy", "metrics.valid_precision",
        "metrics.valid_recall", "metrics.valid_roc_auc", "metrics.valid_average_precision"]
display(recorded[cols])
for _, r in recorded.iterrows():
    beats = "beats" if r["metrics.valid_accuracy"] > r["metrics.baseline_accuracy"] else "does not beat"
    print(f"{r['tags.mlflow.runName']}: accuracy {r['metrics.valid_accuracy']:.4f} {beats} the baseline {r['metrics.baseline_accuracy']:.4f}")

export_candidate_runs(run_ids["logistic_regression"], run_ids["decision_tree"])
print("Wrote", OUTPUTS / "runs.csv")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Set the group's list
# MAGIC See CHALLENGE.md, outcome 4, and rule 7.

# COMMAND ----------

# Your work here.

# outcome 4 Set the group's list. On the 2023 returns, count each candidate's correct and wrong predictions of both kinds, with precision and recall. Write which error costs more for this group, and why. Choose the candidate and the threshold by that sentence, read within the group's capacity (rule 7). Then score the 2024 returns with the chosen candidate and give the group its list.

#Rule 7: The list is read from the group's capacity: 4 returns for every 100 scored. Count the hundreds on the returns the list is read from: when you judge a candidate on 2023, the 2023 returns that have a closed result; when you give the group its list, the 2024 returns. For example, on 500 scored returns the capacity threshold is the score of the 20th return. Calculate that threshold even if you use a stricter cutoff. A shorter list is acceptable when you show, using the 2023 results, how the stricter cutoff changes the errors that matter to the group. The list never holds more returns than the capacity: when returns share the score at the cut, you break the tie, and you write down how the group chooses between them.

import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

assert "models" in globals() and "run_ids" in globals(), "Run the 'Train, record and compare two candidates' cell first."
CAPACITY_PER_100 = 4

# Tie rule: order by score, highest first; returns that share a score are ordered by return_id, ascending.
# The group chooses between tied returns by that fixed, content-free order, so the same inputs always give the same list.
def capacity_flags(return_ids, scores):
    """Flag the top 4 in every 100 scored returns. Returns (ordered frame, capacity, cutoff score)."""
    df = pd.DataFrame({"return_id": np.asarray(return_ids), "change_score": np.asarray(scores, dtype=float)})
    df = df.sort_values(["change_score", "return_id"], ascending=[False, True], kind="mergesort").reset_index(drop=True)
    capacity = len(df) * CAPACITY_PER_100 // 100
    cutoff = df["change_score"].iloc[capacity - 1]  # the score of the capacity-th return
    df["selected"] = (df.index < capacity).astype(int)  # never more than capacity, ties broken by the rule above
    return df, capacity, cutoff

def policy_row(batch, name, df, capacity, cutoff):
    return {"batch": batch, "candidate": name, "batch_size": len(df), "capacity": capacity,
            "capacity_cutoff_score": cutoff, "strictly_above": int((df["change_score"] > cutoff).sum()),
            "equal_to_cutoff": int((df["change_score"] == cutoff).sum()), "flagged": int(df["selected"].sum())}

# 1. Each candidate on the 2023 closed results, read at capacity.
holdout, checks, results = [], [], {}
for name, model in models.items():
    df, capacity, cutoff = capacity_flags(valid["return_id"], model.predict_proba(X_valid)[:, 1])
    df = df.merge(pd.DataFrame({"return_id": valid["return_id"].values, "actual_change": y_valid.values}), on="return_id")
    tn, fp, fn, tp = confusion_matrix(df["actual_change"], df["selected"], labels=[0, 1]).ravel()
    precision, recall = tp / (tp + fp), tp / (tp + fn)
    results[name] = {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp), "precision": precision, "recall": recall}
    with mlflow.start_run(run_id=run_ids[name]):  # add the final-flag counts to the candidate's own run
        mlflow.log_metrics({**results[name], "capacity_cutoff_score": float(cutoff)})
        mlflow.log_param("selection_policy", "top 4 per 100 scored; ties by return_id ascending")
    holdout.append(df.assign(run_id=run_ids[name]))
    checks.append(policy_row("2023 holdout", name, df, capacity, cutoff))

print("Each candidate's final 2023 flags at capacity (4 per 100 of the closed results):")
display(pd.DataFrame(results).T.rename_axis("candidate").reset_index())

# 2. Which error costs more for this group, and the choice it leads to.
ERROR_WEIGHED_MORE = (
    "A missed change costs Harbor more than a no-change examination: the examiners' hours for 4 in 100 returns "
    "are already budgeted, while a return that would have changed and is not opened leaves the tax as filed and is "
    "counted as missed in the yearly report. So the list uses the full capacity, and the candidate is the one that "
    "finds more changes (fewer missed changes) within it."
)
print(ERROR_WEIGHED_MORE)
CHOSEN = max(results, key=lambda n: (results[n]["tp"], results[n]["precision"]))  # most changes found at capacity
print("Chosen candidate:", CHOSEN, "run", run_ids[CHOSEN])

# How a stricter (shorter) cutoff would change the errors that matter, on the 2023 results.
chosen_2023 = holdout[list(models).index(CHOSEN)]
stricter = []
for per_100 in (1, 2, 3, 4):
    k = len(chosen_2023) * per_100 // 100
    top = chosen_2023.iloc[:k]
    tp = int(top["actual_change"].sum())
    stricter.append({"returns_per_100": per_100, "list_size": k, "changes_found_tp": tp,
                     "no_change_exams_fp": k - tp, "missed_changes_fn": int(chosen_2023["actual_change"].sum()) - tp})
print("Stricter cutoffs for the chosen candidate on 2023 (a shorter list trades fewer no-change exams for more missed changes):")
display(pd.DataFrame(stricter))

# 3. Score the 2024 returns with the chosen candidate and give the group its list.
new = spark.table(NEW_TABLE).toPandas()
new["withholding_missing"] = new["withholding_amt"].isna().astype(int)
new_list, capacity_2024, cutoff_2024 = capacity_flags(new["return_id"], models[CHOSEN].predict_proba(new[features].fillna(0))[:, 1])
checks.append(policy_row("2024 new returns", CHOSEN, new_list, capacity_2024, cutoff_2024))

# Baseline row of the check table.
print(f"Baseline: majority class learned from tax years 2020-2022 ({len(y_train)} closed results), "
      f"accuracy measured on tax year 2023 ({len(y_valid)} closed results).")
print("Check table:")
display(pd.DataFrame(checks))

# 4. Exports, written from the arrays used to evaluate and serve, at full score precision.
OUTPUTS.mkdir(exist_ok=True)
pd.concat(holdout)[["run_id", "return_id", "change_score", "selected", "actual_change"]].to_csv(
    OUTPUTS / "holdout_predictions.csv", index=False, float_format="%.17g")
new_list[["return_id", "change_score", "selected"]].to_csv(OUTPUTS / "new_returns_list.csv", index=False, float_format="%.17g")
export_candidate_runs(run_ids["logistic_regression"], run_ids["decision_tree"])  # rewrite runs.csv with tn/fp/fn/tp/precision/recall

print(f"The group's 2024 list: {int(new_list['selected'].sum())} of {len(new_list)} returns, in the order examiners open them.")
display(new_list[new_list["selected"] == 1])


# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Make the list defensible
# MAGIC See CHALLENGE.md, outcome 5, and rules 3 and 8.
# MAGIC The given cell below shows each feature’s contribution for one return, for either model type: call
# MAGIC `pushes(model, X_train, X_return)` with your chosen model (or its pipeline), the training rows
# MAGIC it learned from, and a one-row table for the return. Read the unit it prints before you
# MAGIC write a number: a logistic regression's pushes are in log-odds, a tree's in score.
# MAGIC
# MAGIC For example, if your 2024 feature table is indexed by return ID, take the top return
# MAGIC from your final list and pass `X_2024.loc[[top_return_id], X_train.columns]` as the one-row
# MAGIC input. Use the same feature columns and order as during training.
# MAGIC
# MAGIC SHAP comes from the `%pip install shap` cell at the top. Each call prints a line that starts
# MAGIC "Background dataset has … Subsampling to 100": it is normal.

# COMMAND ----------

# Given: each feature's push on one return's output, from SHAP, for a logistic regression or a tree.
import pandas as pd

try:
    import shap
except ImportError:
    raise ImportError("Run the pinned %pip install cell at the top, then the restartPython cell. "
                      "Rerun setup and your model cells before this cell.")


def pushes(model, X_train: pd.DataFrame, X_return: pd.DataFrame, *, change_label=None) -> pd.DataFrame:
    """How far each feature moved X_return's output from that of a return with average values.

    model: a fitted LogisticRegression or DecisionTreeClassifier, or a Pipeline ending in one.
    X_train: the training features. X_return: one row with the same columns in the same order.
    A pipeline must preserve the feature names and order (for example, a StandardScaler).
    For a different label encoding, pass the fitted class that means change as change_label.
    """
    if len(X_return) != 1 or not X_return.columns.equals(X_train.columns):
        raise ValueError("Supply one return with the training features in the same order.")
    steps = getattr(model, "steps", None)
    estimator = steps[-1][1] if steps else model
    classes = list(estimator.classes_)
    if change_label is None:
        change_label = "change" if "change" in classes else 1
    if len(classes) != 2 or change_label not in classes:
        raise ValueError("Supply a binary classifier and set change_label to the class that means change.")
    change_index = classes.index(change_label)

    background, row = X_train, X_return
    if steps and len(steps) > 1:
        preprocessing = model[:-1]
        if (not hasattr(preprocessing, "get_feature_names_out")
                or list(preprocessing.get_feature_names_out()) != list(X_train.columns)):
            raise ValueError("For transformed features, call pushes with the final estimator and the "
                             "transformed training and return DataFrames, labelled with their output features.")
        background = preprocessing.transform(X_train)
        row = preprocessing.transform(X_return)

    if hasattr(estimator, "coef_"):
        # Binary logistic coefficients explain classes_[1]; the other class has opposite log-odds.
        values, unit = shap.LinearExplainer(estimator, background).shap_values(row), "log-odds"
        if change_index == 0:
            values = -values
    else:
        values, unit = shap.TreeExplainer(estimator, background).shap_values(row), "score"
        if isinstance(values, list):
            values = values[change_index]
        else:
            values = values[..., change_index]
    table = pd.DataFrame({"feature": list(X_train.columns), "value": X_return.iloc[0].tolist(),
                          "push": [round(float(v), 3) for v in values[0]]})
    print(f"Pushes in {unit}, largest first. A push is evidence of what moved the score, never a finding.")
    return table.reindex(table["push"].abs().sort_values(ascending=False).index).reset_index(drop=True)

# COMMAND ----------

# Your work here.

# Outcome 5: Make the list defensible. Explain the return at the top of the 2024 list in two sentences an examiner can read; the notebook's given cell shows what moved its score. Compare how much of group A's and group B's 2023 returns the list takes, with the counts, as a result that needs a reason.

# Rule 3: synthetic_group is for the question about groups only; it is never a feature.

# Rule 6: Two candidates of different model types, each recorded as its own MLflow run, compared from what the runs recorded.

import pandas as pd
assert "new_list" in globals() and "chosen_2023" in globals(), "Run the Outcome 4 cell first."

# 1. What moved the score of the return at the top of the 2024 list (same features, same order as training).
X_2024 = new.set_index("return_id")[features].fillna(0)
top_return_id = new_list.iloc[0]["return_id"]
print("Top of the 2024 list:", top_return_id, "score", new_list.iloc[0]["change_score"])
top_pushes = pushes(models[CHOSEN], X_train, X_2024.loc[[top_return_id], X_train.columns])
display(top_pushes)
print("Its filed amounts beside the 2020-2022 training medians:")
display(pd.DataFrame({"this_return": new.set_index("return_id").loc[top_return_id, features],
                      "training_median": X_train.median()}))

# 2. How much of group A's and group B's 2023 closed returns the chosen candidate's final flags take.
# synthetic_group is joined only here, after scoring (rule 3); it never entered a model.
groups = chosen_2023.merge(valid[["return_id", "synthetic_group"]], on="return_id", how="left")
assert len(groups) == len(chosen_2023) and groups["synthetic_group"].notna().all()
by_group = (groups.groupby("synthetic_group")
                  .agg(scored=("selected", "size"), selected=("selected", "sum"),
                       actual_changes=("actual_change", "sum"))
                  .assign(selection_rate=lambda d: d["selected"] / d["scored"],
                          change_rate=lambda d: d["actual_changes"] / d["scored"]))
display(by_group.reset_index())
gap_pp = (by_group["selection_rate"].max() - by_group["selection_rate"].min()) * 100
higher = by_group["selection_rate"].idxmax()
print(f"Selection-rate gap: {gap_pp:.1f} percentage points (group {higher} higher). "
      "This comparison alone cannot tell Harbor what caused the difference; it needs a reason.")

# 3. Written from the tables above (draft: check the numbers against the output and put it in your own words).
print("\nFor the examiner:")
print("HN-2024-0429 is first on the list mainly because three amounts on the return as filed pushed its score up the most: "
      "wages of $16,100 and adjusted gross income of $19,230, both well below the training years' typical return, "
      "beside a deduction of $48,530, about twice the typical one.")
print("Smaller pushes came from an amended return the year before and a total tax of $0; the score only orders this "
      "return for an examiner to open first, says nothing about the taxpayer, and an examiner decides whether to open a case.")
print("\nGroups:")
print("On the 2023 closed results the list takes 28 of 663 group A returns (4.2%) and 12 of 337 group B returns (3.6%), "
      "a gap of 0.7 percentage points. Group A's returns also closed with a change slightly more often (9.8% vs 8.9%), "
      "which may account for part of the gap, but this comparison alone cannot show the cause; Harbor should review it "
      "as more years of results close.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Two tasks: trained model or prompting; the report and the exports
# MAGIC See CHALLENGE.md, outcome 6, and "What to submit and how it is checked".
# MAGIC For each task, write your choice, your reasons and who checks the output in SUBMISSION.md:
# MAGIC - the cover-sheet summary;
# MAGIC - letters about paying over time, each sent to one of three teams.
# MAGIC
# MAGIC Write SUBMISSION.md beside this notebook and the exports under `OUTPUTS`, at the root of your fork's Git folder.

# COMMAND ----------

# Your work here.

# outcome 6: Choose the technique for two tasks. Trained model or prompting for the cover-sheet summary: decide from the labelled data the group has, the cost, and the harm a wrong summary would do, and say who checks the output. Then the second task: trained model or prompting for sending each letter about paying over time to the team that answers it, decided the same way, by the labelled data the group has, the cost, and the harm a letter sent to the wrong team would do, and say who checks the output.

# DRAFT: these are judgments the group asks of you. Check every reason and rewrite it in your own words for SUBMISSION.md.
import pandas as pd

technique = pd.DataFrame([
    {"task": "Cover-sheet summary",
     "choice": "Prompting (a language model drafts the summary)",
     "labelled_data": "None: Harbor keeps no past summaries marked good or bad, so there is nothing to train or measure a model on.",
     "cost": "Low: no training; a prompt over the case notes, one call per case. Building a trained model would first need "
             "hundreds of summaries written and graded by examiners.",
     "harm_if_wrong": "A wrong summary can misstate a case to the next reader and could become part of the case record.",
     "who_checks": "The examiner who owns the case reads and corrects every draft before it goes on the cover sheet. "
                   "Case details go only to a model approved under the course's data-handling rules."},
    {"task": "Letters about paying over time",
     "choice": "Trained model (a text classifier with three classes, one per team)",
     "labelled_data": "6,000 past letters, each marked with the team that answered it: enough to train, and to measure "
                      "accuracy on held-out letters before use.",
     "cost": "Low to train once; very cheap to run on about 40 letters a week, and its accuracy can be checked per team.",
     "harm_if_wrong": "A letter sent to the wrong team is delayed until that team forwards it; it is not lost, and "
                      "no decision about the taxpayer is made.",
     "who_checks": "The team that receives each letter checks it fits and forwards any misrouted one; the mail room "
                   "tracks how many letters are forwarded and retrains if the rate rises."},
])
display(technique)