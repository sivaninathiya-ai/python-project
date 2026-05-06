import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Expense Intelligence",
    page_icon="💸",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Space Grotesk', sans-serif;
    }
    
    .main { background-color: #0d0f14; }
    
    .metric-card {
        background: linear-gradient(135deg, #1a1d2e 0%, #16192a 100%);
        border: 1px solid #2a2d45;
        border-radius: 16px;
        padding: 20px 24px;
        margin-bottom: 12px;
    }
    
    .metric-value { font-size: 2rem; font-weight: 700; color: #e2e8f0; }
    .metric-label { font-size: 0.8rem; color: #6b7280; text-transform: uppercase; letter-spacing: 1px; }
    .metric-delta-pos { color: #10b981; font-size: 0.9rem; }
    .metric-delta-neg { color: #ef4444; font-size: 0.9rem; }
    
    .section-title {
        font-size: 1.1rem;
        font-weight: 600;
        color: #e2e8f0;
        border-left: 3px solid #6366f1;
        padding-left: 12px;
        margin: 24px 0 12px 0;
    }
    
    .insight-box {
        background: #12151f;
        border: 1px solid #1e2235;
        border-radius: 12px;
        padding: 16px;
        margin: 8px 0;
        font-size: 0.9rem;
        color: #94a3b8;
    }
    
    .anomaly-badge {
        background: #450a0a;
        color: #fca5a5;
        border: 1px solid #7f1d1d;
        border-radius: 8px;
        padding: 4px 10px;
        font-size: 0.78rem;
        font-weight: 600;
        display: inline-block;
        margin: 2px;
    }
    
    .cluster-badge {
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.78rem;
        font-weight: 600;
    }
    
    div[data-testid="stSidebar"] {
        background: #0a0c14;
        border-right: 1px solid #1e2235;
    }
    
    div[data-testid="stSidebar"] * { color: #cbd5e1 !important; }
    
    .stMetric { background: #12151f; border-radius: 12px; padding: 12px; border: 1px solid #1e2235; }
    
    h1, h2, h3 { color: #f1f5f9; }
    
    .stSelectbox > div > div { background: #1a1d2e; border-color: #2a2d45; }
    
    .plotly-chart { border-radius: 12px; overflow: hidden; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("expenses.csv", parse_dates=["date"])
    df["month"] = df["date"].dt.to_period("M").astype(str)
    df["month_num"] = df["date"].dt.month
    df["week"] = df["date"].dt.isocalendar().week.astype(int)
    df["day_of_week"] = df["date"].dt.day_name()
    df["quarter"] = df["date"].dt.quarter
    return df

df = load_data()
CATEGORIES = sorted(df["category"].unique().tolist())
MONTHS = sorted(df["month"].unique().tolist())
PLOTLY_TEMPLATE = "plotly_dark"
ACCENT = "#6366f1"

# ─────────────────────────────────────────────
# ML MODELS
# ─────────────────────────────────────────────
@st.cache_resource
def run_ml(df):
    results = {}
    
    # 1. Anomaly Detection (Isolation Forest)
    iso = IsolationForest(contamination=0.1, random_state=42)
    features = df[["amount"]].copy()
    le = LabelEncoder()
    features["cat_enc"] = le.fit_transform(df["category"])
    iso.fit(features)
    df = df.copy()
    df["anomaly"] = iso.predict(features)
    df["anomaly_score"] = iso.decision_function(features)
    results["anomalies"] = df[df["anomaly"] == -1][["date", "category", "amount", "description"]].sort_values("amount", ascending=False)
    results["df_with_anomaly"] = df
    
    # 2. K-Means Spending Clusters
    monthly = df.groupby(["month", "category"])["amount"].sum().unstack(fill_value=0).reset_index()
    monthly_vals = monthly.drop("month", axis=1)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(monthly_vals)
    km = KMeans(n_clusters=min(3, len(monthly)), random_state=42, n_init=10)
    monthly["cluster"] = km.fit_predict(scaled)
    cluster_labels = {0: "Low Spend", 1: "Moderate Spend", 2: "High Spend"}
    centroids_spend = [monthly_vals.iloc[monthly["cluster"] == i].mean().sum() for i in range(3)]
    sorted_clusters = sorted(range(3), key=lambda i: centroids_spend[i])
    remap = {sorted_clusters[i]: i for i in range(3)}
    monthly["cluster_label"] = monthly["cluster"].map(remap).map(cluster_labels)
    results["monthly_clusters"] = monthly
    
    # 3. Linear Regression Forecast (next 3 months)
    monthly_total = df.groupby("month")["amount"].sum().reset_index()
    monthly_total["t"] = range(len(monthly_total))
    X = monthly_total[["t"]]
    y = monthly_total["amount"]
    reg = LinearRegression()
    reg.fit(X, y)
    future_t = pd.DataFrame({"t": [len(monthly_total), len(monthly_total)+1, len(monthly_total)+2]})
    preds = reg.predict(future_t)
    results["forecast"] = preds
    results["monthly_total"] = monthly_total
    results["reg_score"] = reg.score(X, y)
    
    # 4. Category Classifier (Random Forest)
    enc = LabelEncoder()
    df2 = df.copy()
    df2["cat_label"] = enc.fit_transform(df2["category"])
    df2["month_feat"] = df2["month_num"]
    df2["dow_enc"] = LabelEncoder().fit_transform(df2["day_of_week"])
    Xc = df2[["amount", "month_feat", "dow_enc"]]
    yc = df2["cat_label"]
    if len(Xc) > 10:
        Xt, Xv, yt, yv = train_test_split(Xc, yc, test_size=0.25, random_state=42)
        rf = RandomForestClassifier(n_estimators=50, random_state=42)
        rf.fit(Xt, yt)
        results["rf_accuracy"] = rf.score(Xv, yv)
        results["feature_importance"] = dict(zip(["Amount", "Month", "Day"], rf.feature_importances_))
    
    return results

ml = run_ml(df)

# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 💸 Expense Intelligence")
    st.markdown("---")
    
    selected_months = st.multiselect("📅 Filter Months", MONTHS, default=MONTHS)
    selected_cats = st.multiselect("🏷️ Filter Categories", CATEGORIES, default=CATEGORIES)
    
    st.markdown("---")
    budget = st.number_input("Monthly Budget (₹)", min_value=0, value=15000, step=500)
    
    st.markdown("---")
    st.markdown("**🤖 ML Models Active**")
    st.markdown("✅ Anomaly Detection")
    st.markdown("✅ K-Means Clustering")
    st.markdown("✅ Regression Forecast")
    st.markdown("✅ Category Classifier")

# Filter
filtered = df[df["month"].isin(selected_months) & df["category"].isin(selected_cats)]

# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
st.markdown("# 💸 Personal Expense Intelligence Dashboard")
st.markdown("*ML-powered spending analysis with anomaly detection, forecasting & clustering*")
st.markdown("---")

# ─────────────────────────────────────────────
# KPI ROW
# ─────────────────────────────────────────────
total_spend = filtered["amount"].sum()
avg_monthly = filtered.groupby("month")["amount"].sum().mean()
top_cat = filtered.groupby("category")["amount"].sum().idxmax()
top_cat_pct = (filtered.groupby("category")["amount"].sum().max() / total_spend * 100)
anomaly_count = len(ml["anomalies"])
budget_status = ((avg_monthly - budget) / budget * 100)

col1, col2, col3, col4, col5 = st.columns(5)
with col1:
    st.metric("Total Spent", f"₹{total_spend:,.0f}", help="All time total across selected filters")
with col2:
    delta_str = f"{budget_status:+.1f}% vs budget"
    st.metric("Avg Monthly", f"₹{avg_monthly:,.0f}", delta=delta_str)
with col3:
    st.metric("Top Category", top_cat, f"{top_cat_pct:.1f}% of spend")
with col4:
    st.metric("Transactions", len(filtered))
with col5:
    st.metric("⚠️ Anomalies", anomaly_count, help="Unusual transactions detected by Isolation Forest")

st.markdown("---")

# ─────────────────────────────────────────────
# ROW 1: Spending Over Time + Category Breakdown
# ─────────────────────────────────────────────
c1, c2 = st.columns([3, 2])

with c1:
    st.markdown('<div class="section-title">📈 Monthly Spending Trend + Forecast</div>', unsafe_allow_html=True)
    monthly_total = ml["monthly_total"]
    preds = ml["forecast"]
    
    import calendar
    last_month = pd.Period(monthly_total["month"].iloc[-1])
    future_months = [(last_month + i + 1).strftime("%Y-%m") for i in range(3)]
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=monthly_total["month"], y=monthly_total["amount"],
        mode="lines+markers", name="Actual",
        line=dict(color=ACCENT, width=3),
        marker=dict(size=8, color=ACCENT)
    ))
    fig.add_trace(go.Scatter(
        x=future_months, y=preds,
        mode="lines+markers", name="Forecast",
        line=dict(color="#f59e0b", width=2, dash="dash"),
        marker=dict(size=8, color="#f59e0b", symbol="diamond")
    ))
    fig.add_hline(y=budget, line_dash="dot", line_color="#ef4444", 
                  annotation_text=f"Budget ₹{budget:,}", annotation_position="bottom right")
    fig.update_layout(
        template=PLOTLY_TEMPLATE, paper_bgcolor="rgba(0,0,0,0)", 
        plot_bgcolor="rgba(0,0,0,0)", height=320,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        margin=dict(l=0, r=0, t=10, b=0)
    )
    st.plotly_chart(fig, use_container_width=True)

with c2:
    st.markdown('<div class="section-title">🏷️ Spend by Category</div>', unsafe_allow_html=True)
    cat_totals = filtered.groupby("category")["amount"].sum().reset_index()
    fig2 = px.pie(cat_totals, values="amount", names="category",
                  color_discrete_sequence=px.colors.sequential.Plasma_r,
                  hole=0.5)
    fig2.update_layout(
        template=PLOTLY_TEMPLATE, paper_bgcolor="rgba(0,0,0,0)", 
        height=320, margin=dict(l=0, r=0, t=10, b=0),
        showlegend=True, legend=dict(font=dict(size=11))
    )
    fig2.update_traces(textinfo="percent", hovertemplate="<b>%{label}</b><br>₹%{value:,.0f}<br>%{percent}")
    st.plotly_chart(fig2, use_container_width=True)

# ─────────────────────────────────────────────
# ROW 2: Anomalies + Heatmap
# ─────────────────────────────────────────────
c3, c4 = st.columns([2, 3])

with c3:
    st.markdown('<div class="section-title">⚠️ Anomaly Detection (Isolation Forest)</div>', unsafe_allow_html=True)
    anomalies = ml["anomalies"].head(8)
    if not anomalies.empty:
        for _, row in anomalies.iterrows():
            st.markdown(f"""
            <div class="insight-box">
                <span class="anomaly-badge">ANOMALY</span>
                <b style="color:#e2e8f0"> {row['description']}</b><br>
                <span style="color:#6b7280">{row['category']} • {row['date'].strftime('%b %d')}</span>
                <span style="color:#f87171; font-weight:700; float:right">₹{row['amount']:,}</span>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.success("No anomalies detected in selected range!")

with c4:
    st.markdown('<div class="section-title">🗓️ Spending Heatmap (Day of Week × Category)</div>', unsafe_allow_html=True)
    heatmap_data = filtered.groupby(["day_of_week", "category"])["amount"].sum().unstack(fill_value=0)
    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    heatmap_data = heatmap_data.reindex([d for d in day_order if d in heatmap_data.index])
    
    fig3 = px.imshow(heatmap_data, color_continuous_scale="Purples",
                     labels=dict(x="Category", y="Day", color="₹ Spent"))
    fig3.update_layout(
        template=PLOTLY_TEMPLATE, paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", height=300,
        margin=dict(l=0, r=0, t=10, b=0)
    )
    st.plotly_chart(fig3, use_container_width=True)

# ─────────────────────────────────────────────
# ROW 3: K-Means Clusters + Payment Methods
# ─────────────────────────────────────────────
c5, c6 = st.columns([3, 2])

with c5:
    st.markdown('<div class="section-title">🔵 K-Means Spending Clusters by Month</div>', unsafe_allow_html=True)
    cluster_df = ml["monthly_clusters"]
    cluster_totals = cluster_df.copy()
    cluster_totals["total"] = cluster_totals.drop(["month", "cluster", "cluster_label"], axis=1).sum(axis=1)
    
    color_map = {"Low Spend": "#10b981", "Moderate Spend": "#f59e0b", "High Spend": "#ef4444"}
    fig4 = px.bar(cluster_totals, x="month", y="total", color="cluster_label",
                  color_discrete_map=color_map,
                  labels={"total": "Total Spend (₹)", "month": "Month", "cluster_label": "Cluster"})
    fig4.update_layout(
        template=PLOTLY_TEMPLATE, paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", height=300,
        margin=dict(l=0, r=0, t=10, b=0),
        legend=dict(orientation="h", y=1.1)
    )
    st.plotly_chart(fig4, use_container_width=True)

with c6:
    st.markdown('<div class="section-title">💳 Payment Method Analysis</div>', unsafe_allow_html=True)
    pm = filtered.groupby("payment_method")["amount"].agg(["sum", "count"]).reset_index()
    pm.columns = ["Method", "Total", "Count"]
    
    fig5 = go.Figure(data=[
        go.Bar(name="Total Spend", x=pm["Method"], y=pm["Total"],
               marker_color=ACCENT, yaxis="y"),
        go.Scatter(name="# Transactions", x=pm["Method"], y=pm["Count"],
                   mode="markers+lines", marker=dict(size=10, color="#f59e0b"),
                   yaxis="y2")
    ])
    fig5.update_layout(
        template=PLOTLY_TEMPLATE, paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", height=300,
        margin=dict(l=0, r=0, t=10, b=0),
        yaxis=dict(title="Spend (₹)"),
        yaxis2=dict(title="Transactions", overlaying="y", side="right"),
        legend=dict(orientation="h", y=1.1)
    )
    st.plotly_chart(fig5, use_container_width=True)

# ─────────────────────────────────────────────
# ROW 4: Feature Importance + Budget Tracker
# ─────────────────────────────────────────────
c7, c8 = st.columns([2, 3])

with c7:
    st.markdown('<div class="section-title">🌲 RF Feature Importance</div>', unsafe_allow_html=True)
    if "feature_importance" in ml:
        fi = ml["feature_importance"]
        fig6 = go.Figure(go.Bar(
            x=list(fi.values()), y=list(fi.keys()),
            orientation="h",
            marker=dict(color=["#6366f1", "#8b5cf6", "#a78bfa"],
                        line=dict(width=0))
        ))
        fig6.update_layout(
            template=PLOTLY_TEMPLATE, paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)", height=220,
            margin=dict(l=0, r=0, t=10, b=0),
            xaxis=dict(title="Importance")
        )
        st.plotly_chart(fig6, use_container_width=True)
        acc = ml.get("rf_accuracy", 0)
        st.markdown(f'<div class="insight-box">🎯 Classifier Accuracy: <b style="color:#10b981">{acc:.1%}</b><br><small>Random Forest predicting expense category from amount, month & day</small></div>', unsafe_allow_html=True)

with c8:
    st.markdown('<div class="section-title">🎯 Budget Tracker by Category</div>', unsafe_allow_html=True)
    cat_avg = filtered.groupby("category")["amount"].sum() / max(len(selected_months), 1)
    cat_budget = budget / len(CATEGORIES)
    
    fig7 = go.Figure()
    cats = cat_avg.index.tolist()
    actuals = cat_avg.values.tolist()
    budgets = [cat_budget] * len(cats)
    
    colors = ["#ef4444" if a > b else "#10b981" for a, b in zip(actuals, budgets)]
    
    fig7.add_trace(go.Bar(name="Avg Monthly Spend", x=cats, y=actuals,
                          marker_color=colors, opacity=0.85))
    fig7.add_trace(go.Scatter(name="Budget Line", x=cats, y=budgets,
                              mode="lines", line=dict(color="#f59e0b", dash="dash", width=2)))
    fig7.update_layout(
        template=PLOTLY_TEMPLATE, paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", height=280,
        margin=dict(l=0, r=0, t=10, b=0),
        legend=dict(orientation="h", y=1.1)
    )
    st.plotly_chart(fig7, use_container_width=True)

# ─────────────────────────────────────────────
# RAW DATA
# ─────────────────────────────────────────────
st.markdown("---")
with st.expander("📋 View Raw Transaction Data"):
    st.dataframe(
        filtered.sort_values("date", ascending=False).style.format({"amount": "₹{:,.0f}"}),
        use_container_width=True
    )

st.markdown("---")
st.markdown(
    "<p style='text-align:center;color:#374151;font-size:0.8rem;'>Built with Streamlit · scikit-learn · Plotly | Anomaly Detection via Isolation Forest | Forecasting via Linear Regression</p>",
    unsafe_allow_html=True
)
