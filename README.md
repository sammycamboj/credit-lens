# CreditLens

**An educational credit risk analysis built in Python and Power BI.**

CreditLens examines what drives credit card default in a public dataset, compares an explainable model with a more powerful one, and presents the findings in a Streamlit dashboard and a Power BI report.

> **Important:** CreditLens is a learning project. It uses 2005 Taiwanese credit card data (not Canadian data) and is in no way a real lending decision system. See [Limitations](#limitations-and-ethics).

**Live demo:** [CreditLens · Streamlit](https://creditlensview.streamlit.app/)

![Streamlit dashboard](docs/dashboard.png)

![Power BI report](docs/powerbi-dashboard.png)

---

## What this project shows

* Loading, cleaning and documenting a real financial dataset
* Spotting data quality problems that a missing-value check does not catch
* Exploratory analysis with honest handling of small samples
* Building understandable credit risk indicators (credit utilisation, months late)
* Comparing an explainable model against a stronger one, using train/test splits, cross-validation, recall, precision and ROC-AUC
* Presenting the same results in two tools (Streamlit and Power BI) and checking that they agree
* Being clear about limitations and fairness

## Dataset

**Default of Credit Card Clients**, UCI Machine Learning Repository.
Source: https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients

* 30,000 credit card clients in Taiwan, April to September 2005
* 23 input columns (credit limit, demographics, 6 months of repayment status, bill amounts and payment amounts) and one target (whether the client defaulted the following month)
* Overall default rate: **22.12%**
* Licence: **Creative Commons Attribution 4.0 International (CC BY 4.0)**

**Citation:** I. Yeh, “Default of Credit Card Clients,” UCI Machine Learning Repository, 2009. https://doi.org/10.24432/C55S3H

The introductory paper is Yeh, I. C. & Lien, C. H. (2009). The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients. *Expert Systems with Applications*, 36(2), 2473-2480.

## Data cleaning

There are no missing values, but ‘no missing values’ doesn’t mean ‘clean’. Each column was checked against the dataset documentation, with these findings:

| Issue | What I found | What I did |
|---|---|---|
| Header row | The sheet has an extra row of codes above the real column names | Read the file with the second row as the header |
| `EDUCATION` | Codes 0, 5 and 6 are undocumented (345 clients) | Grouped into “others” rather than dropping data |
| `MARRIAGE` | Code 0 is undocumented (54 clients) | Grouped into “others” |
| `PAY_` columns | Values -2 and 0 are undocumented. Code 0 is about half of all clients | Kept as they are, because merging would destroy half the column. Documented as an assumption |
| Negative bills | 590 clients have a negative bill amount | Kept. They behave like low-usage clients |
| Over-limit bills | About 2,100 clients have a bill at or above their limit | Kept. A real, meaningful group |

The raw data file is never edited. All the cleaning is done in code (in `data_prep.py`) so it’s repeatable.

## Risk indicators

* **Credit utilisation** = latest bill / credit limit
* **Months late** = how many of the last six months were repayment delays

## What I found

All rates are from the full 30,000-client dataset.

**Repayment history is the single strongest signal.**

| Months late (of last 6) | Default rate | Clients |
|---|---|---|
| 0 | 11.7% | 19,931 |
| 1 | 29.8% | 4,426 |
| 2 | 38.8% | 1,899 |
| 3 | 50.9% | 1,154 |
| 4 | 57.3% | 951 |
| 5 | 57.4% | 298 |
| 6 | 70.3% | 1,341 |

**Higher credit limits are associated with lower default rates.**

| Credit limit (NT$) | Default rate | Clients |
|---|---|---|
| Up to 50,000 | 31.8% | 7,676 |
| 50,000 to 100,000 | 25.8% | 4,822 |
| 100,000 to 200,000 | 19.5% | 7,880 |
| 200,000 to 300,000 | 16.1% | 5,059 |
| Above 300,000 | 13.3% | 4,563 |

This is probably not causal (lenders will tend to give higher limits to clients they already view as lower risk).

**Credit utilisation is a fairly weak signal.** The default rate rises from 18.3% (under 30% of the limit) to 30.1% (at or over the limit), but it’s not a smooth increase. The 60-90% band (27.6%) is actually higher than the 90-100% band (24.3%).

**Months late is the dominant factor when combined with limit.** In a months-late-by-credit-limit grid, the colour changes dramatically down the rows rather than across the columns. Cells with very few clients (e.g., 12 clients at 5 months late with a limit above 300k) are very unreliable.

**Small groups can be misleading.** Some segments have far too few clients to provide a reliable rate. The dashboards will show you the group size and you can of course choose to hide the small groups.

**A third of clients account for about two-thirds of defaults.** Clients who were late at least once are about 33.6% of all clients (10,069 of 30,000), but they account for about 65% of all defaults (roughly 4,300 of 6,636). This shows that late-payment history identifies where most of the risk sits.

## Models

**Goal:** to estimate the probability that a client will default next month.

**Approach:** stratified 80/20 train/test split (24,000 training and 6,000 test clients) with a fixed random seed. Experiments were compared using 5-fold CV on the training data only. Sex, age, education and marital status were not used as model inputs.

### Experiments (cross-validated ROC-AUC)

| Model and features | CV ROC-AUC |
|---|---|
| Logistic regression: months late | 0.729 |
| Logistic regression: months late + credit limit | **0.748** |
| Logistic regression: months late + latest repayment status + credit limit | 0.742 |
| Logistic regression: credit limit + all six raw repayment columns | 0.721 |
| Logistic regression: months late + limit + worst delay | 0.751 |
| Logistic regression: months late + limit + payment ratio | 0.746 |
| Gradient boosting: limit, repayment status, bill and payment amounts | **0.781** |

Differences of about 0.006 or less are just within fold-to-fold noise. Adding hand built features to the logistic regression gave us no reliable gain at all. The six raw repayment columns actually made it worse as their codes (-2, -1, 0) aren’t on a smooth scale. Gradient boosting, which handles those codes naturally, gave us a real improvement.

### Held-out test results

| Model | Test ROC-AUC |
|---|---|
| Logistic regression (months late + credit limit) | 0.723 |
| Gradient boosting (full payment history) | 0.775 |

Baseline: predicting “nobody defaults” is right 77.9% of the time which is precisely why accuracy on its own is so misleading in this case.

| Threshold | Logistic: recall / precision / flagged | Boosting: recall / precision / flagged |
|---|---|---|
| 0.4 | 32% / 60% / 11.7% | 43% / 62% / 15.4% |
| 0.3 | 41% / 54% / 17.0% | 54% / 54% / 21.8% |
| 0.2 | 57% / 44% / 28.7% | 66% / 43% / 33.9% |

Lowering the threshold will catch more defaulters but will also generate more false alarms. Where you set it is a business decision rather than a purely statistical one.

**Which model is the default?** The dashboard defaults to the logistic regression as every coefficient can be explained. Gradient boosting is available as an option to see what the more complex model adds. I didn’t go any further to try to get a higher score, as the ceiling for this dataset is well below 90%, and a result in the region of 90% would be a strong indicator of data leakage.

## Dashboards

### Streamlit

* Headline KPIs
* Default rate by group (with an optional split by a second factor), a minimum group size slider and a live ‘highest risk group’ tile.
* A Risk indicators section (credit utilisation, months late, credit limit)
* A Model performance section with a model switch and an adjustable threshold
* A hypothetical client tool showing the simple model’s estimated default probability
* A segment explorer to combine filters and see the resulting default rate

### Power BI

* KPI cards and slicers (sex, marital status, education)
* Default rate by months late, credit limit and utilisation
* A months-late by credit-limit heatmap
* A decomposition tree that traces the highest-risk path through the factors
* A navy theme (`powerbi/creditlens-theme.json`)

The totals in Power BI were checked against the Python results.

## Run it locally

Requires Python 3.10 or later.

```bash
git clone https://github.com/sammycamboj/credit-lens.git
cd credit-lens
python -m venv .venv
```

Activate the environment:

* Windows (PowerShell): `.venv\Scripts\Activate.ps1`
* Mac/Linux: `source .venv/bin/activate`

Then:

```bash
pip install -r requirements.txt
streamlit run app.py
```

To reproduce the model experiments just run `python model.py`. To open the Power BI report, you’ll need the Power BI app installed; open `powerbi/creditlens.pbix`.

## Project structure

```
app.py              Streamlit dashboard
data_prep.py        Loads and cleans the data, builds the risk indicators
credit_model.py     Trains the models used by the dashboard
model.py            Model experiments: metrics, thresholds, cross-validation
data/               Raw dataset (CC BY 4.0) and the cleaned CSV for Power BI
powerbi/            Power BI report and theme
docs/               Screenshots
.streamlit/         Dashboard theme
requirements.txt    Python dependencies
```

## Limitations and ethics

* **Not Canadian, not current.** The data is from Taiwan in 2005. The results don’t carry over to Canadian lending today.
* **Not a lending decision tool at all.** This is a learning exercise. It has not been validated, audited or tested in any way as a real credit model would be.
* **Correlation isn’t causation.** Higher credit limits are associated with lower default rates simply because the credit limit is set based on the level of risk the lender perceives.
* **Undocumented codes.** The `PAY_` values of -2 and 0 are not defined in the dataset documentation. I’ve left them as separate categories and any interpretation of them is purely an assumption.
* **Sensitive attributes** (sex, age, education, marital status) are looked at descriptively only and are excluded from the models.
* **Evaluation caveats.** I looked at the test set during the initial exploration phase so the scores are fairly representative, not perfectly clean. The logistic regression scored 0.748 in cross-validation and 0.723 on the test set. I haven’t fully explained the difference between those two.
* **Small groups.** Several of the subgroups are too small for any meaningful rates.
* **One split, one dataset.** All the results are from a single random split of one dataset.

## Credits and licence

* Dataset: I. Yeh, “Default of Credit Card Clients”, UCI Machine Learning Repository, 2009 (licensed CC BY 4.0).
* Code: [MIT License](LICENSE) © 2026 Sammy Camboj.

## Author

Samreet (Sammy) Camboj · [LinkedIn](https://www.linkedin.com/in/sammycamboj) · [GitHub](https://github.com/sammycamboj)