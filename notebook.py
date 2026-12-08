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


amount = "withholding_amt"
spark.sql(f"select count(*) as returns, count({amount}) as filled, count(*) - count({amount}) as empty "
          f"from training.to6_challenge4_inputs.closed_returns").show()



print("When withholding_amt is null we do not know what the data is.  When it is 0 we know the withholding_amt is 0.")

print("We can only use withholding_amount when it is not null).")


print("features")
print("wages_amt, copied from return filed, known on selection day")
print("wages_prior_year_amt, copied from return filed, known on selection day")
print("agi_amt, copied from return filed, known on selection day")
print("deduction_amt, copied from return filed, known on selection day")
print("total_tax_amt, copied from return filed, known on selection day")
print("prior_year_amended, copied from return filed, known on selection day")
print("posted_adjustment_amt, copied from return filed, not known on selection day")
print("exam_result, copied from return filed, not known on selection day")
print("withholding_amt, copied from a return file, known on selection day")


print("Not used: return_id, tax_year, filer_zip, synthetic_group")



# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Train and record two candidates
# MAGIC See CHALLENGE.md, outcome 3, and rules 5 and 6.
# MAGIC Record each candidate as its own run in `EXPERIMENT`. Call the helper below after logging both final runs' metrics.

# COMMAND ----------

# Your work here.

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

# MAGIC %md
# MAGIC ## 4. Set the group's list
# MAGIC See CHALLENGE.md, outcome 4, and rule 7.

# COMMAND ----------

# Your work here.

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