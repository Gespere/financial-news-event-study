# Which financial news events move stock prices?

**DSK822 · News and Market Sentiment Analytics · Project C3**  
Gespere Guerschom Guimbi Makita · University of Southern Denmark · December 2026

How do the size and direction of market-adjusted stock returns vary across financial news categories? This study links FNSPID headlines from 2009–2023 to daily adjusted stock prices. It compares keyword rules with TF-IDF logistic regression, validates both against a blind manual review and studies price movements over two trading sessions.

## Main findings

Financial results and guidance had the largest typical price movement. The median absolute cumulative abnormal return (CAR) was about 2.3 times as large as for shareholder payouts. Only 49.1% of results observations had positive CAR, so a large movement alone provides little guidance about direction.

| Event category | Ticker-days | Median absolute CAR (percentage points) | Positive CAR |
|---|---:|---:|---:|
| Financial results and guidance | 41,535 | 2.314 | 49.1% |
| Analyst actions | 42,289 | 1.600 | 51.2% |
| Other news | 414,404 | 1.430 | 49.5% |
| Mergers and acquisitions | 8,098 | 1.309 | 53.1% |
| Shareholder payouts | 45,254 | 0.987 | 51.2% |

The analysis covers **551,580 ticker-days**. Extreme observations strongly affect means. Excluding windows with absolute CAR above 50 percentage points reduces the mean absolute CAR for other news from 18.156 to 2.542 points. The unusually high mean absolute pre-event return for deals also warrants a price-data audit. Publication timing, repeated coverage and differences in firm risk limit causal interpretation.

## Notebooks

The notebook links open the analysis in execution order. Saved outputs in the last two notebooks contain the main evaluation and event-study tables.

1. [Exploration](notebooks/01_data_exploration.ipynb) compares the two news files, their overlap, dates and ticker coverage.
2. [Data cleaning](notebooks/02_data_cleaning.ipynb) uses `nasdaq_exteral_data.csv` as the primary news source following the overlap assessment and prepares the Silver data.
3. [Text analysis](notebooks/03_text_analysis.ipynb) constructs article identifiers, examines terminology and identifies 2,931,964 eligible headlines and 1,649,213 single-ticker candidates.
4. [Classification](notebooks/04_classification.ipynb) assigns event labels using keyword rules and a TF-IDF logistic regression model trained on 247 AI-labelled development headlines.
5. [Evaluation](notebooks/05_model_evaluation.ipynb) compares both methods on 100 manually labelled headlines and examines errors.
6. [Event study](notebooks/06_event_study.ipynb) links predictions to tickers, constructs event windows and compares results across alternative specifications.

## Reproducing the analysis

From the repository root in Windows PowerShell, create a Python environment. The original analysis used Python 3.10.7. Package versions are unpinned.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt numpy psutil joblib
```

Download the two news CSVs and stock price archive from [FNSPID](https://huggingface.co/datasets/Zihan1004/FNSPID/tree/main). Keep the original spelling of the filenames and leave the price archive compressed.

```text
data/bronze/news/All_external.csv
data/bronze/news/nasdaq_exteral_data.csv
data/bronze/prices/full_history.zip
```

Open the repository folder in VS Code with the Python and Jupyter extensions. Select the new environment as the notebook kernel. Run notebooks 01–06 in order, starting each with a fresh kernel. Allow disk space for the raw files, temporary batches, intermediate Parquet files and DuckDB spill files.

### Manual validation

Notebook 05 creates `data/annotations/event_review.csv` if absent. For a new review, fill only the label column using the notebook definitions for `analyst`, `deal`, `payout`, `results` and `other`. Preserve the IDs and headlines, save as UTF-8 CSV and rerun Notebook 05. Reproducing the exact reported metrics requires the original completed annotations. A new review can yield different results.

The sample contains 20 headlines per predicted rule category after excluding development templates. Inverse sampling weights account for the unequal group sizes. The rules matched 93 of the 100 manual labels. Estimated weighted accuracy was 97.84% for the rules and 85.41% for logistic regression. Macro F1 from the weighted counts was 0.9595 and 0.8074, respectively. A single reviewer and limited sample size constrain precision.

### Event study and outputs

Session 0 is the first SPY trading day on or after publication within seven calendar days. CAR sums the stock return minus the SPY return for sessions 0 and +1, expressed in percentage points. The main sample combines repeated coverage, excludes conflicting labels and adjacent news days for the same ticker, and requires complete prices. Confidence intervals cluster by event date. Other news is a heterogeneous comparison group.

Running the notebooks generates:

- `data/silver/text/financial_headlines.parquet` — article-level inputs
- `data/gold/event_predictions.parquet` — both classifiers’ predictions
- `data/gold/event_study.parquet` — matched ticker-days and selection flags
- `outputs/tables/` — classification metrics, sample counts, event returns and sensitivity checks
- `outputs/figures/` — exploratory, classification and event-study figures

## Data attribution

Dong, Z., Fan, X. and Peng, Z. (2024). *FNSPID: A Comprehensive Financial News Dataset in Time Series*. ACM SIGKDD. [Dataset and licence](https://huggingface.co/datasets/Zihan1004/FNSPID) (CC BY-NC 4.0). The raw files are obtained separately.
