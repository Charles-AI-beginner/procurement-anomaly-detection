import streamlit as st
import pickle
import pandas as pd
import matplotlib.pyplot as plt

st.set_page_config(layout="wide")

# st.write("Priyanshu")
# x = st.text_input("Favourite game?")
# st.write(f"I like {x} too!!")

def load_models():
    lr = pickle.load(open("/Users/priyanshuari/Fraud Detection Model/models/logistic_model.pkl","rb"))
    iforest = pickle.load(open("/Users/priyanshuari/Fraud Detection Model/models/isolation_forest.pkl","rb"))
    lr_scaler = pickle.load(open("/Users/priyanshuari/Fraud Detection Model/models/lr_scaler.pkl","rb"))
    if_scaler = pickle.load(open("/Users/priyanshuari/Fraud Detection Model/models/if_scaler.pkl","rb"))
    
    return lr,iforest,lr_scaler,if_scaler

lr_model, if_model, lr_scaler, if_scaler = load_models()


uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])
if uploaded_file is not None:
    
    df = pd.read_csv(uploaded_file)
    
    st.write("Data Preview:", df.head())
    
    #Cleaning the data
    df = df[df["award.value.amount"].notna()].copy()

    df["award.date"] = pd.to_datetime(df["award.date"], errors="coerce")
    df = df[df["award.date"].notna()]

    df.fillna(
        {"tender.value.amount": df["tender.value.amount"].median()},
        inplace=True
    )

    df = df[df["award.status"] == "active"]

    #Evaluating Features
    
    def features_eval(df):

        #Buyer-based numerical features
        buyer_avg = df.groupby("buyer.name")["award.value.amount"].mean()
        df["buyer_avg_spend"] = df["buyer.name"].map(buyer_avg)

        df["buyer_spend_ratio"] = (
            df["award.value.amount"] / df["buyer_avg_spend"]
        )

        #Supplier-based numerical features

        import ast

        def get_supplier_name(x): #to extract the supplier's name from award.suppliers
            try:
                return ast.literal_eval(x)[0]["name"] #changes the string values into python list and then returns the "name" item from the first element of the list
            except:
                return None

        df["supplier_name"] = df["award.suppliers"].apply(get_supplier_name)

        df["supplier_name"] = df["supplier_name"].str.strip().str.lower()
        df["buyer.name"] = df["buyer.name"].str.strip().str.lower()



        supplier_counts = df.groupby(["buyer.name", "supplier_name"]).size()
        df["supplier_win_count"] = df.set_index(["buyer.name", "supplier_name"]).index.map(supplier_counts)

        buyer_counts = df.groupby("buyer.name").size()
        df["supplier_win_ratio"] = df["supplier_win_count"] / df["buyer.name"].map(buyer_counts)

        df = df[df["supplier_win_ratio"].notna()]

        # Price deviation features

        df["amount_percentile"] = (
            df["award.value.amount"].rank(pct=True)
        )


        df["buyer_price_deviation"] = (
            df["award.value.amount"] - df["buyer_avg_spend"]
        ) / df["buyer_avg_spend"]

        # Time-based numerical features

        df["award.date"] = pd.to_datetime(df["award.date"], errors="coerce")

        df["month"] = df["award.date"].dt.month
        df["year"] = df["award.date"].dt.year
        df["is_year_end"] = df["month"].isin([11, 12]).astype(int)

        #Filling missing features
        df.fillna({"buyer_spend_ratio": 1.0}, inplace=True)
        df.fillna({"buyer_price_deviation": 0.0}, inplace=True)

        df.fillna({"supplier_win_count": 1}, inplace=True)
        df.fillna({"supplier_win_ratio": 1 / len(df)}, inplace=True)

        features_lr = [
            "award.value.amount",
            "amount_percentile",
            "buyer_spend_ratio",
            "buyer_price_deviation",
            "supplier_win_ratio",
            "is_year_end"
        ]

        features_if = [
            "award.value.amount",
            "amount_percentile",
            "buyer_avg_spend",
            "buyer_spend_ratio",
            "buyer_price_deviation",
            "supplier_win_count",
            "supplier_win_ratio",
            "month",
            "is_year_end"
        ]
        return features_if,features_lr,df
    
    features_if,features_lr,df = features_eval(df)
    
    X_lr = df[features_lr]
    X_lr_scaled = lr_scaler.transform(X_lr) 

    X_if = df[features_if]
    X_if_scaled = if_scaler.transform(X_if)

    df["lr_risk_score"] = lr_model.predict_proba(X_lr_scaled)[:, 1]

    df["if_anomaly_score"] = -if_model.decision_function(X_if_scaled)
    df["if_risk_percentile"] = df["if_anomaly_score"].rank(pct=True)

    threshold = df["if_risk_percentile"].quantile(0.90)
    df["if_flag"] = (df["if_risk_percentile"] >= threshold).astype(int)

    #Final risk score using risk score and percentile
    df["final_risk_score"] = (
    0.6 * df["lr_risk_score"] +
    0.4 * df["if_risk_percentile"]
    )

    df["final_risk_percentile"] = df["final_risk_score"].rank(pct=True)

    threshold = df["final_risk_percentile"].quantile(0.90)
    df["final_flag"] = (df["final_risk_percentile"] >= threshold).astype(int)


       
    #1. Executive Summary

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Contracts", len(df))
    col2.metric("High Risk Contracts", (df["final_risk_score"] > 0.8).sum())
    col3.metric("Average Risk", round(df["final_risk_score"].mean(), 3))
    col4.metric("Top Risk Supplier", df.sort_values("final_risk_score", ascending=False)["supplier_name"].iloc[0])

    st.divider()

    col5, col6 = st.columns(2,gap = "medium")

    #2. Filters

    with col5:
        st.subheader("Filters")

        risk_threshold = st.slider("Minimum Risk Score", 0.0, 1.0, 0.7, 0.05)
        amount_min, amount_max = st.slider(
            "Contract Amount Range",
            float(df["award.value.amount"].min()),
            float(df["award.value.amount"].max()),
            (float(df["award.value.amount"].min()), float(df["award.value.amount"].max()))
        )

        filtered_df = df[
            (df["final_risk_score"] >= risk_threshold) &
            (df["award.value.amount"].between(amount_min, amount_max))
        ]

    # 3. Risk Table

    with col6: 
        st.subheader("Risk Ranked Contracts")

        display_cols = [
            "buyer.name", "supplier_name", "award.value.amount",
            "lr_risk_score", "if_risk_percentile", "final_risk_score"
        ]

        st.dataframe(
            filtered_df[display_cols].sort_values("final_risk_score", ascending=False),
            use_container_width=True
        )

    col7, col8 = st.columns(2,gap="medium")
    # 4. Risk Distribution

    with col7:
        st.subheader("Risk Score Distribution")

        fig, ax = plt.subplots(figsize=(5,4))
        ax.hist(df["final_risk_score"], bins=40)
        ax.axvline(0.8, linestyle="--", linewidth=1, label="High risk threshold")

        ax.set_xlabel("Final Risk Score")
        ax.set_ylabel("Number of Contracts")
        ax.legend()

        st.pyplot(fig)


    # 5. Buyer vs Amount Scatter

    with col8:
        st.subheader("Buyer Spending vs Contract Amount")

        fig, ax = plt.subplots(figsize=(5,4))

        sc = ax.scatter(
            df["buyer_avg_spend"],
            df["award.value.amount"],
            c=df["final_risk_score"],
            alpha=0.6
        )

        ax.set_xscale("log")
        ax.set_yscale("log")

        ax.set_xlabel("Buyer Average Spend (log)")
        ax.set_ylabel("Contract Amount (log)")
        plt.colorbar(sc, label="Risk Score")

        st.pyplot(fig)

    # 6. Supplier Concentration

    st.subheader("Top Suppliers by Win Ratio")

    supplier_stats = (
    df.groupby("supplier_name")
    .agg(
        win_ratio=("supplier_win_ratio", "mean"),
        wins=("supplier_win_count", "max")
    )
    )

    supplier_stats = supplier_stats[supplier_stats["wins"] >= 5]
    top_suppliers = supplier_stats.sort_values("win_ratio", ascending=False).head(10)


    fig, ax = plt.subplots(figsize=(7,4))
    ax.barh(top_suppliers.index, top_suppliers["win_ratio"])
    ax.set_xlabel("Win Ratio")

    for i, v in enumerate(top_suppliers["wins"]):
        ax.text(0.01, i, f"Wins: {v}", va="center", fontsize=9)

    st.pyplot(fig)


    # 7. Explanation Panel


    st.subheader("Explain a Contract")

    selected = st.selectbox("Select Contract Index", filtered_df.index)

    row = df.loc[selected]

    st.markdown(f"""
    ### Why this contract is risky:

    • Contract amount is **{round(row["award.value.amount"]/row["buyer_avg_spend"],2)}×** higher than buyer’s usual spend  
    • Supplier wins **{round(row["supplier_win_ratio"]*100,1)}%** of this buyer’s contracts  
    • Price deviation from buyer average: **{round(row["buyer_price_deviation"]*100,1)}%**  
    • Award month: **{row["month"]}**  
    • Logistic Risk: **{round(row["lr_risk_score"],3)}**  
    • Isolation Forest Risk: **{round(row["if_risk_percentile"],3)}**
    """)

