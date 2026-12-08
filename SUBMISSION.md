# Report to the Harbor examination group

Complete this file in Databricks, at the root of your public fork of the Harbor starter. Keep its README.md as the task's navigation page. Write for the group's
manager; name the notebook section or export that holds each number. To hand in, commit and
push this file, `notebook.py` and your exports in `outputs/` to your fork's `main`, then submit
your fork's base URL, `main` and the final commit SHA in Classroom
([START_HERE.md](START_HERE.md), step 4).

## The group's result

*Source: notebook section 1 (Outcome 1 cell).*

The label is `exam_result`, the group's recorded result for a closed examination: `change` (the
examination changed the tax as filed) or `no change`. It is written by the case records when the
examination closes, so it is only the target, never a feature. An empty `exam_result` means the
examination had not closed; it is neither outcome, so those returns are left out (rule 4).

Counts in `closed_returns` before training:

| Tax year | Empty | change | no change |
| --- | --- | --- | --- |
| 2020 | 50 | 62 | 588 |
| 2021 | 50 | 77 | 573 |
| 2022 | 50 | 53 | 647 |
| 2023 | 60 | 95 | 905 |
| Total | 210 | 287 | 2,713 |

The accuracy every candidate must beat is **0.905**: always predict `no change`, the majority class
of the 2,000 closed results from tax years 2020-2022 (change rate 9.6%), measured on the 1,000
closed results from tax year 2023 (905 no change, 95 change).

## What the model learns from

*Source: notebook section 2 (Outcome 2 cell, `feature_record`).*

| Feature | Source field | Reason | Timing |
| --- | --- | --- | --- |
| `wages_amt` | Form 1040 body, when filed | wages to agi ratio could indicate an issue. | known when scored: on the return as filed |
| `wages_prior_year_amt` | the previous year's Form 1040 body | A large change in wages may change tax amount | known when scored: filed a year earlier |
| `agi_amt` | Form 1040 body, when filed | a large agi with small tax could indicate issues. | known when scored: on the return as filed |
| `deduction_amt` | Form 1040 body, when filed | a deduction large for the income reported is a common place for an examination to change the tax | known when scored: on the return as filed |
| `total_tax_amt` | Form 1040 body, when filed | a low tax to agi ratio could indicate issues.| known when scored: on the return as filed |
| `prior_year_amended` | the group's filing records, before this year's return is filed | a filer who corrected last year's return may have more to correct this year | known when scored: recorded before this return arrives |
| `withholding_amt` | Form 1040 body, when filed; empty where the extract holds no amount | the withholding amount can indicate problems if the taxpayer is not withholding enough tax. | known when scored: on the return as filed |
| `withholding_missing` | `withholding_amt`, empty or not (1 = empty) | keeps a missing withholding amount apart from a true 0 after the empty amount is filled with 0 | known when scored: whether the amount is empty shows on the return as filed |

Left out: `return_id` (identifies the return), `filer_zip` (where the filer lives, rule 2),
`synthetic_group` (rule 3), `posted_adjustment_amt` and `exam_result` (written when a case closes,
rule 1), `tax_year` (it does not vary within a list year).

Empty amounts: only `withholding_amt` has empties (272 of 3,210 closed returns; 147 more are a true
0). The notebook adds `withholding_missing` (1 when the amount is empty) and then fills the empty
amount with 0, so a missing amount and a true zero stay different.

## Two candidates, from the record

*Source: notebook section 3 ("Train, record and compare two candidates" cell); `outputs/runs.csv`.*

Both candidates learned from the 2,000 closed results from 2020-2022 and were judged on the 1,000
closed results from 2023. Each is its own MLflow run in the `week-04-challenge` experiment; the
comparison below is read back from the runs.

| Run name | Run ID | Model type | Accuracy (0.5 cut) | Baseline | ROC AUC | Average precision |
| --- | --- | --- | --- | --- | --- | --- |
| logistic_regression | `78c7798e76bf41cb9a653f105d1c1d77` | scaled logistic regression | 0.912 | 0.905 | 0.815 | 0.412 |
| decision_tree | `99738a8318d040079cc68235cb433fa0` | decision tree, depth 4, min 20 per leaf | 0.906 | 0.905 | 0.792 | 0.332 |

Both beat the 0.905 baseline; the tree only by one return (906 vs 905 correct). The logistic
regression ranks returns better (higher ROC AUC and average precision), which matters for a list
read from the top.

## Which error costs more for this group, and the list

*Source: notebook section 4 (Outcome 4 cell); `outputs/holdout_predictions.csv`, `outputs/new_returns_list.csv`.*

FN False negative is what costs the most so decision_tree is the one we do not want.  Number of cases worked is static
However, logistical regression has lower FN.  This translates to more money brought in.

Each candidate's final 2023 flags at capacity (4 per 100 of the 1,000 closed results = 40):

| Candidate | TN | FP (no-change exam) | FN (missed change) | TP (change found) | Precision | Recall |
| --- | --- | --- | --- | --- | --- | --- |
| logistic_regression | 888 | 17 | 72 | 23 | 0.575 | 0.242 |
| decision_tree | 884 | 21 | 76 | 19 | 0.475 | 0.200 |

The same list size on 2023, shorter, for the logistic regression:

| Returns per 100 | List size | Changes found (TP) | No-change exams (FP) | Missed changes (FN) |
| --- | --- | --- | --- | --- |
| 1 | 10 | 6 | 4 | 89 |
| 2 | 20 | 13 | 7 | 82 |
| 3 | 30 | 20 | 10 | 75 |
| 4 | 40 | 23 | 17 | 72 |

Chosen: **logistic_regression** (run `78c7798e76bf41cb9a653f105d1c1d77`), read at the full capacity
of 4 returns per 100. We value Missed Changes the most (FN) so we want to minimize those.  Labor is constant, however, if we miss a change we leave money on the table.

Ties: returns are ordered by score, highest first; returns that share a score are ordered by
`return_id`, ascending, and the list takes returns in that order until it reaches capacity, so it
never holds more than the capacity. On 2023 the decision tree has 20 returns tied at its cut and
the rule takes 16 of them; the logistic regression has one return at its cut on 2023 and on 2024.

The 2024 list: **20 of the 500 new returns**, in `outputs/new_returns_list.csv` (`selected = 1`),
in the order examiners open them. Capacity threshold on 2023: 0.3753 (logistic regression),
0.6429 (decision tree). Capacity threshold on 2024: 0.3909.

### Checks from the submitted notebook

*Produced by the Outcome 4 cell (notebook section 4), check table.*

Baseline: majority class learned from tax years 2020-2022 (2,000 closed results); accuracy
measured on tax year 2023 (1,000 closed results).

| Batch | Candidate | Batch size | Capacity | Capacity-score cutoff | Strictly above | Equal to cutoff | Flagged |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2023 holdout | logistic_regression | 1,000 | 40 | 0.3752985518087592 | 39 | 1 | 40 |
| 2023 holdout | decision_tree | 1,000 | 40 | 0.6428571428571429 | 24 | 20 | 40 |
| 2024 new returns | logistic_regression | 500 | 20 | 0.3908548378115714 | 19 | 1 | 20 |

## Why a return is on the list

*Source: notebook section 5 (Outcome 5 cell, `pushes` output).*

The top 2024 return is **HN-2024-0429** (score 0.826). Pushes from the logistic regression, in
log-odds (positive raises the score):

| Feature | This return | 2020-2022 median | Push |
| --- | --- | --- | --- |
| `wages_amt` | 16,100 | 55,215 | +1.337 |
| `agi_amt` | 19,230 | 63,670 | +1.272 |
| `deduction_amt` | 48,530 | 23,330 | +1.109 |
| `prior_year_amended` | 1 | 0 | +0.399 |
| `total_tax_amt` | 0 | 4,585 | +0.202 |

HN-2024-0429 is first on the list mainly because three amounts on
the return as filed pushed its score up the most: wages of $16,100 and adjusted gross income of
$19,230, both well below the typical return in the training years, beside a deduction of $48,530,
about twice the typical one. Smaller pushes came from an amended return the year before and a
total tax of $0; the score only orders this return for an examiner to open first, says nothing
about the taxpayer, and an examiner decides whether to open a case.

## Groups A and B

*Source: notebook section 5 (Outcome 5 cell, group table); chosen candidate's final 2023 flags.*

| Group | Selected / eligible closed results (2023) | Selection rate | Actual change rate |
| --- | --- | --- | --- |
| A | 28 / 663 | 4.2% | 9.8% |
| B | 12 / 337 | 3.6% | 8.9% |

Gap: **0.7 percentage points**, group A higher. `synthetic_group` was joined only after scoring and
never entered a model (rule 3).

group A's returns
also closed with a change slightly more often, which may account for part of the gap, but this
comparison alone cannot show the cause.

## Two tasks: trained model or prompting

For each task: your choice, your reasons by the labelled data the group has, the cost (to build,
and to run) and the harm of a wrong answer, and who checks the output.

### The cover-sheet summary

labelled data Harbor has (no past summaries marked good or bad), the cost
to build and to run, the harm of a wrong summary, and who checks the output.



### Letters about paying over time, sent to one of three teams

labelled data Harbor has (6,000 past letters marked with the answering
team; about 40 letters a week), the cost to build and to run, the harm of a letter sent to the
wrong team, and who checks the output.

## Files and limits

Files that belong to this report:

* `outputs/runs.csv`: both candidate runs as read back from MLflow.
* `outputs/holdout_predictions.csv`: 1,000 eligible 2023 returns per candidate (2,000 rows).
* `outputs/new_returns_list.csv`: the 500 new 2024 returns, 20 selected.

`outputs/connection-practice.json` is a practice file and is not part of this report.

* Notebook source commit SHA: [FULL SHA OF THE COMMIT YOU RAN]
* Chosen MLflow run ID: `78c7798e76bf41cb9a653f105d1c1d77` (logistic_regression); other candidate
  `99738a8318d040079cc68235cb433fa0` (decision_tree).
* Input versions: `training.to6_challenge4_inputs.closed_returns` version 34;
  `training.to6_challenge4_inputs.new_returns` version 13. [The notebook reads the current tables;
  either add `versionAsOf` to its reads or note here that the versions were recorded, not pinned.]
* Environment: Databricks serverless, Python 3.12.3; scikit-learn 1.7.2, MLflow 3.12.0,
  SHAP 0.49.1, pandas 2.3.3, numpy 2.3.4.
* Seeds and order: decision tree `random_state=0`; training and judging rows read in `return_id`
  order.
* Tie rule: score, highest first; equal scores by `return_id`, ascending; the list stops at capacity.
* To regenerate: attach the notebook to serverless Python 3.12, run it top to bottom (install
  SHAP, restart Python, setup, then sections 1-6). The notebook rebuilds the training and
  validation tables in the output schema, creates two new MLflow runs and writes the three CSVs to
  `outputs/`. A replay creates new run IDs; match the candidates by run name.

