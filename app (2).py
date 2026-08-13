import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

# ---------------------------------------------------------
# Page configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="Zomato Food Recommendation System",
    page_icon="🍽️",
    layout="wide",
)

# ---------------------------------------------------------
# Original dataset from the Colab notebook
# ---------------------------------------------------------
transactions = [
    ["Veg Biryani", "Raita", "Coke"],
    ["Veg Biryani", "Raita"],
    ["Veg Biryani", "Masala Papad", "Coke"],
    ["Veg Biryani", "Raita", "Masala Papad"],
    ["Chicken Biryani", "Coke"],
    ["Chicken Biryani", "Raita"],
    ["Pizza", "Garlic Bread", "Pepsi"],
    ["Pizza", "Garlic Bread"],
    ["Burger", "Fries", "Coke"],
    ["Burger", "Fries"],
    ["Burger", "Coke"],
    ["Veg Biryani", "Coke"],
    ["Veg Biryani", "Raita", "Coke", "Masala Papad"],
    ["Pizza", "Pepsi"],
    ["Chicken Biryani", "Coke", "Raita"],
    ["Burger", "Fries", "Pepsi"],
    ["Veg Biryani", "Raita", "Coke"],
    ["Veg Biryani", "Raita"],
    ["Pizza", "Garlic Bread", "Pepsi"],
    ["Burger", "Fries"],
]


# ---------------------------------------------------------
# Model preparation
# ---------------------------------------------------------
@st.cache_data
def prepare_model(min_support=0.20, min_confidence=0.50):
    # Transaction encoding
    te = TransactionEncoder()
    encoded = te.fit(transactions).transform(transactions)
    df = pd.DataFrame(encoded, columns=te.columns_)

    # Apriori frequent itemsets
    frequent_itemsets = apriori(
        df,
        min_support=min_support,
        use_colnames=True,
    )

    frequent_itemsets = frequent_itemsets.sort_values(
        by="support",
        ascending=False,
    ).reset_index(drop=True)

    # Association rules
    if frequent_itemsets.empty:
        rules = pd.DataFrame(
            columns=[
                "antecedents",
                "consequents",
                "antecedent support",
                "consequent support",
                "support",
                "confidence",
                "lift",
            ]
        )
    else:
        rules = association_rules(
            frequent_itemsets,
            metric="confidence",
            min_threshold=min_confidence,
        )

        if not rules.empty:
            rules = rules.sort_values(
                by=["confidence", "lift"],
                ascending=False,
            ).reset_index(drop=True)

    return df, frequent_itemsets, rules


def format_items(items):
    """Convert mlxtend frozenset values to readable text."""
    return ", ".join(sorted(map(str, items)))


def get_recommendations(item, rules, top_n=5):
    """Return recommendations where the selected food is in the antecedent."""
    if rules.empty:
        return pd.DataFrame()

    rec = rules[
        rules["antecedents"].apply(lambda x: item in x)
    ].copy()

    if rec.empty:
        return pd.DataFrame()

    rec["Recommended Food"] = rec["consequents"].apply(format_items)

    # Remove duplicate recommendation names while retaining strongest rule.
    rec = rec.sort_values(
        by=["confidence", "lift", "support"],
        ascending=False,
    )
    rec = rec.drop_duplicates(subset=["Recommended Food"])

    rec = rec[
        ["Recommended Food", "support", "confidence", "lift"]
    ].head(top_n)

    return rec


# ---------------------------------------------------------
# Header
# ---------------------------------------------------------
st.title("🍽️ Zomato Food Recommendation System")
st.caption(
    "Apriori Association Rule Mining — converted from the original Google Colab notebook"
)

# ---------------------------------------------------------
# Sidebar
# ---------------------------------------------------------
st.sidebar.header("⚙️ Model Settings")

min_support = st.sidebar.slider(
    "Minimum Support",
    min_value=0.05,
    max_value=0.80,
    value=0.20,
    step=0.05,
)

min_confidence = st.sidebar.slider(
    "Minimum Confidence",
    min_value=0.10,
    max_value=1.00,
    value=0.50,
    step=0.05,
)

top_n = st.sidebar.slider(
    "Number of Recommendations",
    min_value=1,
    max_value=10,
    value=5,
)

# ---------------------------------------------------------
# Run Apriori
# ---------------------------------------------------------
df, frequent_itemsets, rules = prepare_model(
    min_support=min_support,
    min_confidence=min_confidence,
)

items = sorted(df.columns.tolist())

# ---------------------------------------------------------
# KPI cards
# ---------------------------------------------------------
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Total Transactions", len(transactions))

with col2:
    st.metric("Unique Food Items", len(items))

with col3:
    st.metric("Frequent Itemsets", len(frequent_itemsets))

with col4:
    st.metric("Association Rules", len(rules))

st.divider()

# ---------------------------------------------------------
# Recommendation section
# ---------------------------------------------------------
st.subheader("🔎 Food Recommendation")

selected_item = st.selectbox(
    "Customer ordered:",
    options=items,
    index=items.index("Veg Biryani") if "Veg Biryani" in items else 0,
)

recommendations = get_recommendations(
    selected_item,
    rules,
    top_n=top_n,
)

if recommendations.empty:
    st.warning(
        f"No recommendation found for **{selected_item}** "
        f"with the current support/confidence settings."
    )
    st.info(
        "Try lowering Minimum Support or Minimum Confidence in the sidebar."
    )
else:
    st.success(
        f"Recommended items for a customer who ordered **{selected_item}**:"
    )

    display_df = recommendations.copy()
    display_df["support"] = display_df["support"].map(lambda x: f"{x:.2f}")
    display_df["confidence"] = display_df["confidence"].map(lambda x: f"{x:.2f}")
    display_df["lift"] = display_df["lift"].map(lambda x: f"{x:.2f}")

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True,
    )

# ---------------------------------------------------------
# Top frequent itemsets
# ---------------------------------------------------------
st.divider()
st.subheader("📊 Top Frequent Itemsets")

if frequent_itemsets.empty:
    st.info("No frequent itemsets found with the selected minimum support.")
else:
    chart_data = frequent_itemsets.head(10).copy()
    chart_data["Items"] = chart_data["itemsets"].apply(format_items)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(chart_data["Items"], chart_data["support"])
    ax.set_xlabel("Itemset")
    ax.set_ylabel("Support")
    ax.set_title("Top Frequent Itemsets")
    plt.xticks(rotation=60, ha="right")
    plt.tight_layout()

    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    itemset_table = chart_data[["Items", "support"]].copy()
    itemset_table["support"] = itemset_table["support"].map(lambda x: f"{x:.2f}")

    with st.expander("View frequent itemsets table"):
        st.dataframe(
            itemset_table,
            use_container_width=True,
            hide_index=True,
        )

# ---------------------------------------------------------
# Association rules
# ---------------------------------------------------------
st.divider()
st.subheader("🔗 Association Rules")

if rules.empty:
    st.info("No association rules found with the selected settings.")
else:
    rules_display = rules.copy()
    rules_display["Antecedent"] = rules_display["antecedents"].apply(format_items)
    rules_display["Consequent"] = rules_display["consequents"].apply(format_items)

    rules_display = rules_display[
        [
            "Antecedent",
            "Consequent",
            "support",
            "confidence",
            "lift",
        ]
    ].copy()

    rules_display["support"] = rules_display["support"].round(2)
    rules_display["confidence"] = rules_display["confidence"].round(2)
    rules_display["lift"] = rules_display["lift"].round(2)

    st.dataframe(
        rules_display,
        use_container_width=True,
        hide_index=True,
    )

# ---------------------------------------------------------
# Transaction data
# ---------------------------------------------------------
st.divider()
with st.expander("🧾 View Transaction Data"):
    transaction_df = pd.DataFrame(
        {
            "Transaction ID": range(1, len(transactions) + 1),
            "Items": [", ".join(t) for t in transactions],
        }
    )
    st.dataframe(
        transaction_df,
        use_container_width=True,
        hide_index=True,
    )

# ---------------------------------------------------------
# About
# ---------------------------------------------------------
st.divider()
st.caption(
    "Model: Apriori Association Rule Mining | "
    "Source: Zomato Food Recommendation Apriori Google Colab notebook"
)
