"""
Customer Segmentation using RFM Analysis
========================================
Northeastern University — IE6400 Foundations of Data Analytics Engineering.

Segments an online-retail customer base by Recency, Frequency and Monetary
value, then clusters those features with K-Means. Cluster count is chosen from
an elbow plot rather than assumed.

Dataset: Online Retail (541,909 transactions x 8 columns).
Point DATA_PATH at your own copy — the data is not redistributed here.

NOTE ON PROVENANCE: reconstructed from a PDF export of the original notebook,
which was lost. Lines truncated by the export's page width have been repaired.
The logic and analysis are unchanged; see README for detail.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

DATA_PATH = "data.csv"
RANDOM_STATE = 42


# ---------------------------------------------------------------- load & clean

def load_data(path=DATA_PATH):
    """Load the retail export and drop rows that cannot support RFM."""
    df = pd.read_csv(path, encoding="ISO-8859-1")

    print(df.info())
    print(f"Dataset size: {df.shape[0]} rows, {df.shape[1]} columns")

    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df["TotalPrice"] = df["Quantity"] * df["UnitPrice"]

    # Negative quantities are returns, not purchases; a missing CustomerID
    # cannot be attributed to anyone, so neither can contribute to RFM.
    df = df[df["Quantity"] > 0]
    df = df.dropna(subset=["CustomerID"])

    print(f"After cleaning: {df.shape[0]} rows, {df['CustomerID'].nunique()} unique customers")
    print(f"Date range: {df['InvoiceDate'].min()} to {df['InvoiceDate'].max()}")
    return df


# ------------------------------------------------------------------ RFM tables

def build_rfm(df):
    """Recency in days, Frequency as line-item count, Monetary as total spend."""
    # Recency is measured from the day after the last invoice, so the most
    # recent customer scores 1 rather than 0.
    analysis_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)

    rfm = df.groupby("CustomerID").agg({
        "InvoiceDate": lambda x: (analysis_date - x.max()).days,
        "InvoiceNo": "count",
        "TotalPrice": "sum",
    })
    rfm.columns = ["Recency", "Frequency", "Monetary"]

    print(rfm.describe())
    return rfm


def add_quartile_scores(rfm):
    """Score each dimension 1-4 by quartile. Recency is reversed: recent is better."""
    rfm["R"] = pd.qcut(rfm["Recency"], q=4, labels=range(4, 0, -1))
    rfm["F"] = pd.qcut(rfm["Frequency"], q=4, labels=range(1, 5))
    rfm["M"] = pd.qcut(rfm["Monetary"], q=4, labels=range(1, 5))

    rfm["RFM_Score"] = (
        rfm["R"].astype(str) + rfm["F"].astype(str) + rfm["M"].astype(str)
    )
    return rfm


# ------------------------------------------------------------------- clustering

def plot_elbow(x_scaled, max_k=10):
    """Within-cluster sum of squares against k, to pick the cluster count."""
    wcss = []
    for k in range(1, max_k + 1):
        kmeans = KMeans(
            n_clusters=k, init="k-means++", max_iter=300,
            n_init=10, random_state=RANDOM_STATE,
        )
        kmeans.fit(x_scaled)
        wcss.append(kmeans.inertia_)

    plt.figure(figsize=(10, 6))
    plt.plot(range(1, max_k + 1), wcss, marker="o")
    plt.title("Elbow Method")
    plt.xlabel("Number of clusters")
    plt.ylabel("WCSS")
    plt.grid(alpha=0.3)
    plt.show()
    return wcss


def cluster(rfm, n_clusters=4):
    """K-Means on standardised RFM. n_clusters=4 comes from the elbow plot."""
    x = rfm[["Recency", "Frequency", "Monetary"]].values
    x_scaled = StandardScaler().fit_transform(x)

    plot_elbow(x_scaled)

    kmeans = KMeans(
        n_clusters=n_clusters, init="k-means++", max_iter=300,
        n_init=10, random_state=RANDOM_STATE,
    )
    rfm["Cluster"] = kmeans.fit_predict(x_scaled)

    profiles = rfm.groupby("Cluster").agg({
        "Recency": "mean",
        "Frequency": "mean",
        "Monetary": ["mean", "count"],
    }).round(2)
    print("\nSegment profiles:")
    print(profiles)
    return rfm, profiles


# --------------------------------------------------------------- visualisations

def plot_segments(rfm):
    plt.figure(figsize=(10, 8))
    sns.scatterplot(
        data=rfm, x="Recency", y="Monetary",
        hue="Cluster", size="Frequency", palette="viridis",
    )
    plt.title("Customer Segments")
    plt.show()

    fig, ax = plt.subplots(1, 3, figsize=(20, 6))
    for axis, col in zip(ax, ["Recency", "Frequency", "Monetary"]):
        sns.histplot(data=rfm, x=col, ax=axis)
    plt.tight_layout()
    plt.show()

    # observed=True silences the pandas categorical FutureWarning
    rfm_pivot = rfm.pivot_table(
        values="Monetary", index="R", columns="F",
        aggfunc="count", observed=True,
    )
    plt.figure(figsize=(12, 8))
    sns.heatmap(rfm_pivot, annot=True, fmt="g", cmap="YlGnBu")
    plt.title("RFM Heatmap — customer count by Recency and Frequency score")
    plt.show()


# ------------------------------------------------------- exploratory analysis

def explore(df):
    """Customer, product, temporal and geographic profiling of the real data."""
    print("\n--- Customer analysis ---")
    print(f"Unique customers: {df['CustomerID'].nunique()}")

    orders_per_customer = df.groupby("CustomerID")["InvoiceNo"].nunique()
    plt.figure(figsize=(10, 6))
    sns.histplot(orders_per_customer, kde=True)
    plt.title("Distribution of Orders per Customer")
    plt.xlabel("Number of Orders")
    plt.ylabel("Number of Customers")
    plt.show()

    print("\nTop 5 customers by order count:")
    print(orders_per_customer.nlargest(5))

    print("\n--- Product analysis ---")
    print(df["Description"].value_counts().head(10))
    print(f"\nAverage product price: £{df['UnitPrice'].mean():.2f}")

    print("\n--- Temporal patterns ---")
    df["DayOfWeek"] = df["InvoiceDate"].dt.day_name()
    df["HourOfDay"] = df["InvoiceDate"].dt.hour
    df["Month"] = df["InvoiceDate"].dt.month

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
    df.groupby("DayOfWeek")["InvoiceNo"].nunique().plot(kind="bar", ax=ax1)
    ax1.set_title("Orders by Day of Week")
    df.groupby("HourOfDay")["InvoiceNo"].nunique().plot(kind="bar", ax=ax2)
    ax2.set_title("Orders by Hour of Day")
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(10, 6))
    df.groupby("Month")["InvoiceNo"].nunique().plot(kind="line", marker="o")
    plt.title("Monthly Order Trends")
    plt.xlabel("Month")
    plt.ylabel("Number of Orders")
    plt.show()

    print("\n--- Geographic analysis ---")
    print(df["Country"].value_counts().head(5))

    avg_order_value = (
        df.groupby("Country")["TotalPrice"].mean().sort_values(ascending=False)
    )
    plt.figure(figsize=(12, 6))
    sns.barplot(x=avg_order_value.index[:10], y=avg_order_value.values[:10])
    plt.title("Average Order Value by Country (Top 10)")
    plt.xlabel("Country")
    plt.ylabel("Average Order Value")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.show()

    # Does a country ordering more often also spend more per order?
    order_counts = df["Country"].value_counts()
    common = order_counts.index.intersection(avg_order_value.index)
    correlation = order_counts[common].corr(avg_order_value[common])
    print(f"\nCorrelation, order count vs average order value: {correlation:.4f}")


def activity_duration(df):
    """How long each customer stays active, and a median-threshold segmentation."""
    activity = df.groupby("CustomerID")["InvoiceDate"].agg(["min", "max"])
    activity["ActivityDuration"] = (activity["max"] - activity["min"]).dt.days

    print(f"\nAverage customer activity duration: {activity['ActivityDuration'].mean():.2f} days")

    recency = (activity["max"].max() - activity["max"]).dt.days
    frequency = df["CustomerID"].value_counts()
    segments = pd.DataFrame({"Recency": recency, "Frequency": frequency})

    r_threshold = segments["Recency"].median()
    f_threshold = segments["Frequency"].median()
    print(f"Recency threshold: {r_threshold}, Frequency threshold: {f_threshold}")

    segments["Segment"] = "Low Activity"
    segments.loc[
        (segments["Recency"] <= r_threshold) & (segments["Frequency"] > f_threshold),
        "Segment",
    ] = "High Activity"
    segments.loc[
        (segments["Recency"] > r_threshold) & (segments["Frequency"] > f_threshold),
        "Segment",
    ] = "At Risk"
    segments.loc[
        (segments["Recency"] <= r_threshold) & (segments["Frequency"] <= f_threshold),
        "Segment",
    ] = "Occasional Buyers"

    print("\nCustomer segment distribution:")
    print(segments["Segment"].value_counts())

    segments.to_csv("customer_segments.csv")
    print("\nSaved customer_segments.csv")
    return segments


def analyse_returns(path=DATA_PATH):
    """Return rates, computed from negative quantities.

    Reloads the raw file deliberately: load_data() strips negative quantities
    because they cannot contribute to RFM, but those same rows *are* the return
    records, so this analysis needs them back.
    """
    df = pd.read_csv(path, encoding="ISO-8859-1")
    df.columns = df.columns.str.strip()

    returned_items = df[df["Quantity"] < 0]

    total_orders = df["InvoiceNo"].nunique()
    orders_with_returns = returned_items["InvoiceNo"].nunique()
    returns_percentage = (orders_with_returns / total_orders) * 100
    print(f"\nOrders containing a return or refund: {returns_percentage:.2f}%")

    returns_by_product = returned_items.groupby("Description")["InvoiceNo"].count()
    orders_by_product = df.groupby("Description")["InvoiceNo"].count()

    return_rate = ((returns_by_product / orders_by_product) * 100).dropna()
    return_rate = return_rate.sort_values(ascending=False)

    print("\nHighest return rates by product:")
    print(return_rate.head(10))

    return_rate.to_csv("return_rate_by_category.csv", header=["ReturnRate"])
    print("\nSaved return_rate_by_category.csv")
    return return_rate


# ------------------------------------------------------------------------- main

def main():
    df = load_data()

    rfm = build_rfm(df)
    rfm = add_quartile_scores(rfm)
    rfm, _ = cluster(rfm, n_clusters=4)
    plot_segments(rfm)

    explore(df)
    activity_duration(df)
    analyse_returns()


if __name__ == "__main__":
    main()
