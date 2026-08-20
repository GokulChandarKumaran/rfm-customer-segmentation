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

### 2. Sections of the original coursework were deliberately excluded

The submitted notebook also contained analysis of payment methods, discounting,
product profit, and customer-feedback sentiment. Those sections generated their
inputs at random:

```python
payment_methods = ['Credit card', 'Debit card', 'Cash']
random_payment_methods = [random.choice(payment_methods) for _ in customer_ids]
order_amounts = [random.uniform(10, 500) for _ in customer_ids]
```

No payment, discount, or feedback data exists in the source dataset. Any pattern
found in those sections is an artefact of the random number generator, so they are
not reproduced here. Everything in this repository runs on the real data.

---

## Contributions

Analysis and implementation by **Gokul Chandar Kumaran**. The written report for
the original coursework submission was authored by a project partner and is not
included here.

## Layout

```
analysis/
  rfm_segmentation.py    full pipeline: load, RFM, cluster, visualise, profile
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
