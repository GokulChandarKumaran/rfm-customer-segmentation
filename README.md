# Customer Segmentation using RFM Analysis

Segmentation of **4,339 unique customers** drawn from **541,909 online-retail
transactions**, using Recency–Frequency–Monetary features and K-Means clustering.

Northeastern University — *IE6400 Foundations of Data Analytics Engineering*, Fall 2024.

**Stack:** Python · pandas · NumPy · scikit-learn · Matplotlib · Seaborn

---

## Approach

### RFM construction

For each customer:

| Dimension | Definition |
|---|---|
| **Recency** | Days since their last purchase, measured from the day *after* the final invoice in the dataset — so the most recent customer scores 1, not 0 |
| **Frequency** | Count of line items purchased |
| **Monetary** | Total spend (`Quantity × UnitPrice`) |

Rows with negative quantities (returns) and rows with no `CustomerID` are dropped
first — neither can be attributed to a customer, so neither can contribute to an
RFM score. That takes 541,909 raw rows down to the 4,339 customers analysed.

Each dimension is then scored 1–4 by quartile. Recency is scored in reverse,
since recent is better.

### Clustering

RFM features are standardised with `StandardScaler` — necessary because Monetary
spans several orders of magnitude more than Recency, and K-Means uses Euclidean
distance, so unscaled features would let Monetary dominate entirely.

**Cluster count was chosen, not assumed.** An elbow plot of within-cluster sum of
squares across k = 1…10 identified **four** behaviourally distinct segments, which
profile as high-value, mid-value, low-value and inactive.

### Additional analysis

- **Customer** — order-count distribution, top customers
- **Product** — most frequently purchased items, average unit price
- **Temporal** — orders by day of week, hour of day, and month
- **Geographic** — top countries by volume, average order value by country, and
  whether ordering frequently correlates with spending more per order
- **Activity duration** — **133-day average** active lifespan per customer, plus a
  median-threshold segmentation into High Activity / At Risk / Occasional / Low

---

## Honest notes on this repository

Two things a reader should know.

### 1. The code was reconstructed

The original `.ipynb` was lost. This script was rebuilt from a PDF export of that
notebook, which truncated some lines at the page margin. Those lines have been
repaired and the file verified to parse. **The analysis and logic are unchanged**,
but the code has not been re-executed end to end against the source data, so treat
it as a faithful reconstruction rather than a byte-exact original.

### 2. Some sections run on generated inputs — separated, not hidden

The original submission also covered payment methods, product profit, and
customer-feedback sentiment. The source dataset has only eight columns —
`InvoiceNo, StockCode, Description, Quantity, InvoiceDate, UnitPrice,
CustomerID, Country` — so it contains **no payment method, no cost price, and no
feedback**. Those sections manufactured the missing fields:

```python
random_payment_methods = [random.choice(payment_methods) for _ in customer_ids]
df['CostUnitPrice'] = df['UnitPrice'] * (1 - np.random.uniform(0, 0.1, size=...))
```

They are reproduced **in full** in
[`analysis/appendix_generated_inputs.py`](analysis/appendix_generated_inputs.py),
kept separate from the real analysis and labelled at every step. Read that file
for the specifics; in short, a payment-method chart built from
`random.choice()` over three options converges to ~33.3% each by the law of
large numbers, so it describes the random number generator rather than any
customer behaviour.

The mechanics in those sections — the group-bys, the TextBlob usage, the
plotting — are correct. The inputs simply could not answer the question asked.

**Everything in `rfm_segmentation.py` runs on the real data**, including the
return-rate analysis, which is genuine: negative `Quantity` values in this
dataset really do encode returns.

---

## Contributions

Analysis and implementation by **Gokul Chandar Kumaran**. The written report for
the original coursework submission was authored by a project partner and is not
included here.

## Output figures

Charts produced by the original run, extracted from the submitted notebook:

| | |
|---|---|
| ![Elbow / clustering](figures/rfm-p05-1.png) | ![Segments](figures/rfm-p06-1.png) |
| ![RFM distributions](figures/rfm-p06-2.png) | ![RFM heatmap](figures/rfm-p09-1.png) |
| ![Orders per customer](figures/rfm-p11-1.png) | ![Temporal patterns](figures/rfm-p12-1.png) |

All 14 figures are in [`figures/`](figures).

## Layout

```
analysis/
  rfm_segmentation.py            real analysis: RFM, clustering, EDA, returns
  appendix_generated_inputs.py   original sections whose inputs were generated
figures/                         charts from the original run
```

## Data

*Online Retail* dataset (541,909 × 8). Public, and not redistributed here — set
`DATA_PATH` at the top of the script to your own copy.

## Running it

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
python analysis/rfm_segmentation.py
```

## License

MIT — see [LICENSE](LICENSE).
