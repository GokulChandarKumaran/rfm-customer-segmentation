"""
APPENDIX — sections whose inputs are generated, not measured
============================================================

Included for completeness: these sections were part of the original IE6400
submission and are reproduced here in full.

READ THIS FIRST
---------------
The Online Retail dataset contains eight columns:

    InvoiceNo, StockCode, Description, Quantity,
    InvoiceDate, UnitPrice, CustomerID, Country

It has NO payment method, NO cost price, and NO customer feedback. The three
sections below needed those fields, so the original notebook manufactured them
with a random number generator or typed them in by hand.

The consequence, stated plainly:

  * PAYMENT METHODS — assigned by random.choice() over three options. With
    hundreds of thousands of draws, each option converges to ~33.3% by the law
    of large numbers. The resulting chart measures the RNG, not customers.

  * PROFIT — cost price is UnitPrice discounted by np.random.uniform(0, 0.1),
    so every profit figure is a function of that random draw. The "total profit"
    and "most profitable products" are properties of the seed, not the business.

  * SENTIMENT — run over five review strings written by hand. The TextBlob
    scoring is real and correctly applied; there is simply nothing to
    generalise from five invented reviews.

None of these support a conclusion about the retail business. They are kept
here as a record of the original submission, and because the mechanics
(groupby, TextBlob usage, plotting) are perfectly sound code applied to
inputs that could not support the question being asked.

The real analysis is in rfm_segmentation.py.
"""

import random

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

RANDOM_STATE = 42


# =============================================================================
# 1. PAYMENT METHOD ANALYSIS  —  INPUT IS RANDOMLY GENERATED
# =============================================================================

def payment_method_analysis(n_customers=541_909):
    """Original section, unchanged in logic.

    WARNING: 'Payment Method' and 'TotalPrice' below are invented. The source
    dataset has no payment field of any kind.
    """
    random.seed(RANDOM_STATE)

    payment_methods = ["Credit card", "Debit card", "Cash"]
    customer_ids = range(1, n_customers)

    # >>> GENERATED, NOT MEASURED <<<
    generated = pd.DataFrame({
        "CustomerID": customer_ids,
        "Payment Method": [random.choice(payment_methods) for _ in customer_ids],
        "TotalPrice": [random.uniform(10, 500) for _ in customer_ids],
    })

    counts = generated["Payment Method"].value_counts()
    print("\nMost common payment methods (of generated data):")
    print(counts)
    print("Note: these will always be ~1/3 each. That is the RNG, not a finding.")

    plt.figure(figsize=(10, 6))
    counts.plot(kind="bar")
    plt.title("Distribution of Payment Methods [GENERATED DATA]")
    plt.xlabel("Payment Method")
    plt.ylabel("Number of Transactions")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(12, 6))
    sns.boxplot(x="Payment Method", y="TotalPrice", data=generated)
    plt.title("Order Amount by Payment Method [GENERATED DATA]")
    plt.tight_layout()
    plt.show()

    avg_amount = (
        generated.groupby("Payment Method")["TotalPrice"]
        .mean().sort_values(ascending=False)
    )
    print("\nAverage order amount by payment method (of generated data):")
    print(avg_amount)

    plt.figure(figsize=(9, 9))
    plt.pie(avg_amount, labels=avg_amount.index, autopct="%1.1f%%",
            explode=[0, 0, 0.1])
    plt.title("Average Amount by Payment Method [GENERATED DATA]")
    plt.axis("equal")
    plt.show()

    return generated


# =============================================================================
# 2. PROFIT ANALYSIS  —  COST PRICE IS RANDOMLY GENERATED
# =============================================================================

def profit_analysis(df):
    """Original section, unchanged in logic.

    WARNING: the dataset has no cost data. CostUnitPrice is UnitPrice reduced
    by a random 0-10%, so every profit number below derives from that draw.
    """
    np.random.seed(RANDOM_STATE)

    df = df.copy()

    # >>> GENERATED, NOT MEASURED <<<
    df["CostUnitPrice"] = (
        df["UnitPrice"] * (1 - np.random.uniform(0, 0.1, size=len(df)))
    ).round(2)

    df["CostPrice"] = df["CostUnitPrice"] * df["Quantity"]
    df["TotalPrice"] = df["UnitPrice"] * df["Quantity"]
    df["Profit"] = df["TotalPrice"] - df["CostPrice"]

    print(f"\nTotal 'profit' (of generated cost data): ${df['Profit'].sum():,.2f}")

    by_product = (
        df.groupby("Description")["Profit"].sum().sort_values(ascending=False)
    )
    print("\nTop products by 'profit' (of generated cost data):")
    print(by_product.head(8))

    by_product.to_csv("top_products_by_profit.csv", header=["Profit"])
    return by_product


# =============================================================================
# 3. FEEDBACK SENTIMENT  —  INPUT IS FIVE HAND-WRITTEN REVIEWS
# =============================================================================

def feedback_sentiment():
    """Original section, unchanged in logic.

    The TextBlob scoring is correct. The input is five reviews typed into the
    notebook; the dataset contains no customer feedback.
    """
    from textblob import TextBlob

    # >>> HAND-WRITTEN, NOT SOURCED FROM THE DATASET <<<
    df_feedback = pd.DataFrame({
        "Description": [
            "WHITE HANGING HEART T-LIGHT HOLDER",
            "WHITE METAL LANTERN",
            "CREAM CUPID HEARTS COAT HANGER",
            "KNITTED UNION FLAG HOT WATER BOTTLE",
            "RED WOOLLY HOTTIE WHITE HEART.",
        ],
        "Feedback": [
            "Great quality and design!",
            "Good value for the price.",
            "Disappointed with the quality.",
            "Amazing product, will buy again!",
            "The product was damaged on arrival.",
        ],
        "Rating": [5, 4, 2, 5, 1],
    })

    df_feedback["Sentiment"] = df_feedback["Feedback"].apply(
        lambda text: TextBlob(text).sentiment.polarity
    )
    df_feedback["SentimentCategory"] = pd.cut(
        df_feedback["Sentiment"],
        bins=[-1, -0.1, 0.1, 1],
        labels=["Negative", "Neutral", "Positive"],
    )

    print("\nSentiment of the five hand-written reviews:")
    print(df_feedback[["Feedback", "Sentiment", "SentimentCategory"]])
    print(f"\nAverage rating: {df_feedback['Rating'].mean():.2f} / 5  (n = 5)")

    plt.figure(figsize=(8, 5))
    sns.countplot(data=df_feedback, x="SentimentCategory", hue="SentimentCategory",
                  palette="viridis", legend=False)
    plt.title("Sentiment Distribution [n=5, HAND-WRITTEN INPUT]")
    plt.tight_layout()
    plt.show()

    ratings = df_feedback["Rating"].value_counts().sort_index()
    plt.figure(figsize=(8, 5))
    sns.barplot(x=ratings.index, y=ratings.values, hue=ratings.index,
                palette="viridis", legend=False)
    plt.title("Ratings Distribution [n=5, HAND-WRITTEN INPUT]")
    plt.xlabel("Rating")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.show()

    return df_feedback


if __name__ == "__main__":
    print(__doc__)
    payment_method_analysis(n_customers=10_000)   # reduced for a quick run
    feedback_sentiment()
    # profit_analysis() needs the real dataframe:
    #   from rfm_segmentation import load_data
    #   profit_analysis(load_data())
