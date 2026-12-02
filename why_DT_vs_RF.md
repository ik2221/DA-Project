# Random Forest vs Decision Tree

Motivation behind the RF vs DT algorithms choice.

## Why this pair works for an academic task

| Criterion | Why it fits |
|---|---|
| **Easy to explain** | "One tree vs. many trees." No scaling, no encoding gymnastics, no hyperparameter jungle. |
| **Fair comparison** | Same family, same preprocessing (none needed for categoricals if you use ordinal/label encoding), same pipeline. Differences reflect **bagging + feature randomness**, not incompatible assumptions. |
| **Clear narrative** | The research question writes itself: *"Does ensembling a single decision tree improve price prediction, and at what cost in speed and interpretability?"* That's a textbook, defensible framing. |
| **Handles your data** | Both cope with mixed categorical/numeric features and don't require scaling. You can label-encode postcode/town and move on. |
| **Interpretable results** | DT gives you a readable tree; RF gives you feature importance. Both are explainable in a report. |
| **Clean speed contrast** | DT trains in milliseconds; RF trains in seconds. Inference flips slightly. You get a real speed/accuracy trade-off to discuss. |
| **No artificiality** | Unlike KNN, the Decision Tree is a *legitimate* baseline, not a strawman. RF beating it is a meaningful result, not a foregone conclusion dressed up as a finding. |

## The comparison you'd report

- **Quality:** Accuracy / F1 (classification) or MAE / RMSE / R² (regression on log-price)
- **Speed:** training time, inference time per 1k rows
- **Interpretability:** tree depth/nodes vs. feature importance — discuss the trade-off
- **Stability:** CV variance across folds (RF should be more stable — nice point to make)

## One caveat to handle cleanly

Decision Trees **overfit badly** if left unpruned. Set `max_depth` (or
`min_samples_leaf`) on the DT, and tune RF's `n_estimators`/`max_depth` with
the **same CV folds**. Otherwise the comparison is "tuned RF vs. untuned DT",
which is not defensible. Mention this explicitly in your methodology — it shows
rigor without complexity.

## If you want a *contrast* rather than a *family* comparison

The only alternative worth considering is **Random Forest vs Logistic/Linear
Regression** — it answers "is nonlinearity worth it?" But it forces you to
handle categorical encoding and scaling carefully, and the linear model will
look weak mainly because of postcode encoding, not because linearity is wrong.
That muddies the story. **Decision Tree is the cleaner academic choice.**

## Bottom line

**Random Forest vs Decision Tree.** One sentence to defend it: *"We compare a
single interpretable tree against its ensemble counterpart to quantify the
accuracy–interpretability–speed trade-off of bagging."* That's easy to explain,
easy to defend, and honest about what the data supports.

