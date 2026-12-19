import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="FraudShield | Credit Card Fraud Detection", page_icon="🛡️", layout="wide")

BASE = Path(__file__).parent
DATA_DIR = BASE / "data"
MODEL_DIR = BASE / "models"

RED, ORANGE, VIOLET, PINK, MINT, BLUE = "#FF4D6D", "#FFB703", "#7C4DFF", "#FF7AB6", "#2EE6A6", "#4D9FFF"
PALETTE = [RED, ORANGE, VIOLET, PINK, MINT, BLUE, "#C77DFF", "#FF7A45"]

# ---------------------------------------------------------------- STYLE
st.markdown(
    """
<style>
@keyframes gradientMove { 0%{background-position:0% 50%} 50%{background-position:100% 50%} 100%{background-position:0% 50%} }
@keyframes scan { from{transform:translateY(-140px)} to{transform:translateY(110vh)} }
@keyframes fadeUp { from{opacity:0; transform:translateY(18px)} to{opacity:1; transform:translateY(0)} }
@keyframes pulse { 0%,100%{box-shadow:0 0 10px rgba(255,77,109,.30)} 50%{box-shadow:0 0 24px rgba(255,77,109,.70)} }

.stApp {
    background: linear-gradient(-45deg, #0A0710, #1A0B2E, #2B0A1E, #0A0710);
    background-size: 400% 400%;
    animation: gradientMove 20s ease infinite;
    color: #F3E9FF;
}
.stApp::before {
    content: ""; position: fixed; left: 0; top: 0; width: 100%; height: 140px; z-index: 1;
    pointer-events: none;
    background: linear-gradient(to bottom, rgba(255,77,109,0), rgba(255,77,109,.10), rgba(255,77,109,0));
    animation: scan 8s linear infinite;
}
header[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"], footer { visibility: hidden; }
section[data-testid="stSidebar"] { background: rgba(14,8,26,.80); border-right: 1px solid #7C4DFF; }
h1, h2, h3, h4 { color: #F3E9FF; }
.hero { font-size: 40px; font-weight: 800; letter-spacing: .5px;
        background: linear-gradient(90deg, #FF4D6D, #FFB703, #7C4DFF); -webkit-background-clip: text;
        -webkit-text-fill-color: transparent; animation: fadeUp .8s ease both; }
.sub { color: #B9A6D6; margin-bottom: 14px; }
.kpi { background: rgba(20,10,34,.60); border: 1px solid #FF4D6D; border-radius: 18px; padding: 16px 18px;
       backdrop-filter: blur(6px); box-shadow: 0 0 14px rgba(255,77,109,.30); animation: fadeUp .9s ease both;
       transition: transform .25s ease, box-shadow .25s ease; }
.kpi:hover { transform: translateY(-5px); box-shadow: 0 0 28px rgba(255,77,109,.70); }
.kpi .label { font-size: 13px; color: #B9A6D6; }
.kpi .value { font-size: 28px; font-weight: 700; color: #FFB703; }
.kpi.alert .value { color: #FF4D6D; }
.note { background: rgba(20,10,34,.60); border-left: 4px solid #7C4DFF; border-radius: 10px;
        padding: 12px 16px; margin: 8px 0 14px 0; color: #E4D6F7; }
.verdict { border-radius: 16px; padding: 18px 22px; font-size: 20px; font-weight: 700; text-align: center;
           animation: fadeUp .6s ease both; }
.v-high { background: rgba(255,77,109,.18); border: 1px solid #FF4D6D; color: #FF4D6D; animation: pulse 1.6s infinite; }
.v-med  { background: rgba(255,183,3,.16);  border: 1px solid #FFB703; color: #FFB703; }
.v-low  { background: rgba(46,230,166,.14); border: 1px solid #2EE6A6; color: #2EE6A6; }
span[data-baseweb="tag"] { background: linear-gradient(90deg, #FF4D6D, #7C4DFF) !important; border-radius: 10px !important; }
span[data-baseweb="tag"] span { color: #FFFFFF !important; font-weight: 600; }
div[data-baseweb="select"] > div { background: rgba(20,10,34,.75) !important; border-color: #7C4DFF !important; border-radius: 12px !important; }
div[data-testid="stPlotlyChart"] { border: 1px solid #7C4DFF; border-radius: 18px; overflow: hidden;
        box-shadow: 0 0 14px rgba(124,77,255,.25); animation: fadeUp .9s ease both; transition: box-shadow .25s ease; }
div[data-testid="stPlotlyChart"]:hover { box-shadow: 0 0 26px rgba(255,77,109,.55); }
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------- HELPERS
def show(fig):
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:
        st.plotly_chart(fig, use_container_width=True)


def style(fig, height=340):
    fig.update_layout(
        height=height, paper_bgcolor="rgba(20,10,34,.60)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#F3E9FF"), margin=dict(l=20, r=20, t=50, b=20),
        title_font=dict(size=16, color="#F3E9FF"), legend=dict(font=dict(color="#E4D6F7")),
    )
    fig.update_xaxes(gridcolor="#2A1B45", zerolinecolor="#2A1B45")
    fig.update_yaxes(gridcolor="#2A1B45", zerolinecolor="#2A1B45")
    return fig


def kpi(label, value, alert=False):
    cls = "kpi alert" if alert else "kpi"
    return f'<div class="{cls}"><div class="label">{label}</div><div class="value">{value}</div></div>'


@st.cache_data
def load_data():
    customers = pd.read_csv(DATA_DIR / "customers.csv")
    trans = pd.read_csv(DATA_DIR / "transactions.csv")
    trans["Transaction_DateTime"] = pd.to_datetime(trans["Transaction_DateTime"])
    df = trans.merge(customers[["Customer_ID", "Age", "Card_Type", "Credit_Limit_INR", "City"]]
                     .rename(columns={"City": "Home_City"}), on="Customer_ID", how="left")
    df["Class"] = df["Is_Fraud"].map({0: "Legitimate", 1: "Fraud"})
    return customers, df


@st.cache_resource
def load_model():
    bundle = joblib.load(MODEL_DIR / "fraud_model.joblib")
    metrics = json.load(open(MODEL_DIR / "metrics.json"))
    return bundle, metrics


customers, df = load_data()
bundle, metrics = load_model()

# ---------------------------------------------------------------- SIDEBAR
st.sidebar.markdown("## 🛡️ FraudShield")
page = st.sidebar.radio("Navigate", ["Overview", "Model Performance", "Fraud Check"])
st.sidebar.markdown("---")

if page == "Overview":
    st.sidebar.markdown("### Filters")
    d_min, d_max = df["Transaction_DateTime"].min().date(), df["Transaction_DateTime"].max().date()
    dr = st.sidebar.date_input("Date range", (d_min, d_max), min_value=d_min, max_value=d_max)
    cat_opts = sorted(df["Merchant_Category"].unique())
    cat_sel = st.sidebar.multiselect("Merchant Category", cat_opts, default=cat_opts)
    ch_opts = sorted(df["Transaction_Channel"].unique())
    ch_sel = st.sidebar.multiselect("Channel", ch_opts, default=ch_opts)
    ct_opts = sorted(df["Card_Type"].dropna().unique())
    ct_sel = st.sidebar.multiselect("Card Type", ct_opts, default=ct_opts)

st.sidebar.caption("Synthetic practice dataset. Not real customer data.")

# ================================================================ PAGE 1: OVERVIEW
if page == "Overview":
    st.markdown('<div class="hero">🛡️ FraudShield</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub">Credit card fraud analytics: patterns in the data</div>', unsafe_allow_html=True)

    start, end = (dr if isinstance(dr, (list, tuple)) and len(dr) == 2 else (d_min, d_max))
    f = df[df["Merchant_Category"].isin(cat_sel) & df["Transaction_Channel"].isin(ch_sel) & df["Card_Type"].isin(ct_sel)
           & (df["Transaction_DateTime"].dt.date >= start) & (df["Transaction_DateTime"].dt.date <= end)].copy()
    if f.empty:
        st.warning("No data for these filters. Change the filters in the sidebar.")
        st.stop()

    fraud = f[f["Is_Fraud"] == 1]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.markdown(kpi("Total Transactions", f"{len(f):,}"), unsafe_allow_html=True)
    c2.markdown(kpi("Fraud Cases", f"{len(fraud):,}", True), unsafe_allow_html=True)
    c3.markdown(kpi("Fraud Rate", f"{f['Is_Fraud'].mean() * 100:.2f}%", True), unsafe_allow_html=True)
    c4.markdown(kpi("Amount at Risk", f"₹{fraud['Amount_INR'].sum():,.0f}"), unsafe_allow_html=True)
    c5.markdown(kpi("Avg Fraud Amount", f"₹{fraud['Amount_INR'].mean() if len(fraud) else 0:,.0f}"), unsafe_allow_html=True)
    st.markdown("&nbsp;")

    a, b = st.columns([1, 2])
    with a:
        cnt = f["Class"].value_counts().reset_index()
        cnt.columns = ["Class", "Count"]
        fig = px.pie(cnt, names="Class", values="Count", hole=0.6, title="Fraud vs Legitimate",
                     color="Class", color_discrete_map={"Legitimate": MINT, "Fraud": RED})
        show(style(fig))
    with b:
        by_cat = (f.groupby("Merchant_Category")["Is_Fraud"].mean() * 100).reset_index(name="Fraud rate %").sort_values("Fraud rate %")
        fig = px.bar(by_cat, x="Fraud rate %", y="Merchant_Category", orientation="h", title="Fraud Rate by Merchant Category",
                     text=by_cat["Fraud rate %"].round(1).astype(str) + "%", color_discrete_sequence=[VIOLET])
        show(style(fig))

    a, b = st.columns(2)
    with a:
        by_ch = (f.groupby("Transaction_Channel")["Is_Fraud"].mean() * 100).reset_index(name="Fraud rate %")
        fig = px.bar(by_ch, x="Transaction_Channel", y="Fraud rate %", title="Fraud Rate by Channel",
                     text=by_ch["Fraud rate %"].round(1).astype(str) + "%", color_discrete_sequence=[ORANGE])
        show(style(fig))
    with b:
        f["Location"] = np.where(f["Is_International"] == 1, "International", "Domestic")
        by_loc = (f.groupby("Location")["Is_Fraud"].mean() * 100).reset_index(name="Fraud rate %")
        fig = px.bar(by_loc, x="Location", y="Fraud rate %", title="Fraud Rate: Domestic vs International",
                     text=by_loc["Fraud rate %"].round(1).astype(str) + "%", color_discrete_sequence=[RED])
        show(style(fig))

    a, b = st.columns(2)
    with a:
        fig = px.box(f, x="Class", y="Amount_INR", color="Class", log_y=True, title="Transaction Amount (log scale)",
                     color_discrete_map={"Legitimate": MINT, "Fraud": RED})
        show(style(fig))
    with b:
        by_hr = (f.groupby("Transaction_Hour")["Is_Fraud"].mean() * 100).reset_index(name="Fraud rate %")
        fig = px.line(by_hr, x="Transaction_Hour", y="Fraud rate %", markers=True, title="Fraud Rate by Hour of the Day",
                      color_discrete_sequence=[PINK])
        fig.update_traces(line=dict(width=3))
        show(style(fig))

    f["Month"] = f["Transaction_DateTime"].dt.strftime("%Y-%m")
    fig = px.scatter(f.sort_values("Month"), x="Distance_From_Home_KM", y="Amount_INR", color="Class", log_y=True,
                     animation_frame="Month", hover_data=["Merchant_Category", "Transaction_Channel"],
                     title="Distance vs Amount by Month (Press Play)",
                     color_discrete_map={"Legitimate": MINT, "Fraud": RED},
                     range_x=[-50, f["Distance_From_Home_KM"].max() * 1.05],
                     range_y=[f["Amount_INR"].min() * 0.8, f["Amount_INR"].max() * 1.3])
    show(style(fig, 520))

# ================================================================ PAGE 2: MODEL PERFORMANCE
elif page == "Model Performance":
    st.markdown('<div class="hero">📊 Model Performance</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub">How well each model finds fraud on transactions it has never seen</div>', unsafe_allow_html=True)

    mt = pd.DataFrame(metrics).set_index("model")
    best = bundle["model_name"]
    r = mt.loc[best]
    st.markdown(f"**Model used in the Fraud Check page:** {best}")
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(kpi("Precision", f"{r['precision']:.2f}"), unsafe_allow_html=True)
    c2.markdown(kpi("Recall", f"{r['recall']:.2f}"), unsafe_allow_html=True)
    c3.markdown(kpi("F1-score", f"{r['f1']:.2f}", True), unsafe_allow_html=True)
    c4.markdown(kpi("ROC-AUC", f"{r['roc_auc']:.2f}"), unsafe_allow_html=True)

    st.markdown(
        f"""<div class="note"><b>In plain words.</b> Precision {r['precision']:.2f}: of the transactions flagged as fraud, about
        {r['precision'] * 100:.0f}% really were. Recall {r['recall']:.2f}: the model caught about {r['recall'] * 100:.0f}% of all real fraud.
        Accuracy alone is misleading because most transactions are legitimate.</div>""",
        unsafe_allow_html=True,
    )

    a, b = st.columns(2)
    with a:
        long = mt.reset_index().melt(id_vars="model", value_vars=["precision", "recall", "f1"], var_name="Metric", value_name="Score")
        fig = px.bar(long, x="Metric", y="Score", color="model", barmode="group", title="Model Comparison",
                     text=long["Score"].round(2), color_discrete_sequence=[ORANGE, VIOLET])
        fig.update_yaxes(range=[0, 1.1])
        show(style(fig, 380))
    with b:
        mname = st.selectbox("Confusion matrix for", list(mt.index), index=list(mt.index).index(best))
        m = mt.loc[mname]
        cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]], dtype=int)
        fig = px.imshow(cm, text_auto=True, x=["Predicted legit", "Predicted fraud"], y=["Actual legit", "Actual fraud"],
                        color_continuous_scale=["#1A0B2E", "#7C4DFF", "#FF4D6D"], title=f"Confusion Matrix: {mname}")
        fig.update_coloraxes(showscale=False)
        show(style(fig, 380))

    model = bundle["model"]
    if hasattr(model, "feature_importances_"):
        names = [n.split("__", 1)[1] for n in bundle["preprocessor"].get_feature_names_out()]
        imp = pd.Series(model.feature_importances_, index=names).sort_values().tail(10).reset_index()
        imp.columns = ["Feature", "Importance"]
        fig = px.bar(imp, x="Importance", y="Feature", orientation="h", title="What the model looks at most (top 10)",
                     color_discrete_sequence=[RED])
        show(style(fig, 420))

    st.markdown("**All scores**")
    st.dataframe(mt[["accuracy", "precision", "recall", "f1", "roc_auc"]].round(3))

# ================================================================ PAGE 3: FRAUD CHECK
else:
    st.markdown('<div class="hero">🔍 Fraud Check</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub">Enter a transaction and the model estimates how likely it is to be fraud</div>', unsafe_allow_html=True)

    examples = {
        "Custom": dict(amount=2500, dist=10, tx24=1, hour=14, age=40, loc="Domestic", channel="POS", cat="Grocery", card="Classic"),
        "Normal grocery purchase": dict(amount=1800, dist=5, tx24=1, hour=13, age=35, loc="Domestic", channel="POS", cat="Grocery", card="Classic"),
        "Suspicious overseas online buy": dict(amount=65000, dist=6500, tx24=7, hour=2, age=29, loc="International", channel="Online", cat="Electronics", card="Gold"),
        "Large ATM withdrawal far from home": dict(amount=40000, dist=1200, tx24=5, hour=23, age=52, loc="Domestic", channel="ATM", cat="Utilities", card="Platinum"),
    }
    ex_name = st.selectbox("Load an example", list(examples))
    ex = examples[ex_name]
    k = ex_name  # new keys per example so the widgets reset to its values

    cat_list = sorted(df["Merchant_Category"].unique())
    ch_list = ["POS", "Online", "ATM", "Contactless"]
    card_list = ["Classic", "Gold", "Platinum"]
    limits = {"Classic": [50000, 75000, 100000], "Gold": [150000, 200000, 300000], "Platinum": [400000, 500000, 750000]}

    a, b, c = st.columns(3)
    with a:
        amount = st.number_input("Amount (INR)", 50.0, 250000.0, float(ex["amount"]), 100.0, key=f"amt_{k}")
        channel = st.selectbox("Channel", ch_list, index=ch_list.index(ex["channel"]), key=f"ch_{k}")
        cat = st.selectbox("Merchant Category", cat_list, index=cat_list.index(ex["cat"]), key=f"cat_{k}")
    with b:
        dist = st.number_input("Distance from home (km)", 0.0, 10000.0, float(ex["dist"]), 10.0, key=f"dist_{k}")
        loc = st.radio("Location", ["Domestic", "International"], index=["Domestic", "International"].index(ex["loc"]),
                       horizontal=True, key=f"loc_{k}")
        hour = st.slider("Hour of the day (0 = midnight)", 0, 23, int(ex["hour"]), key=f"hr_{k}")
    with c:
        tx24 = st.slider("Transactions in the last 24 hours", 1, 15, int(ex["tx24"]), key=f"tx_{k}")
        card = st.selectbox("Card Type", card_list, index=card_list.index(ex["card"]), key=f"card_{k}")
        limit = st.selectbox("Credit limit (INR)", limits[card], key=f"lim_{k}_{card}")
        age = st.slider("Customer age", 18, 80, int(ex["age"]), key=f"age_{k}")

    device = {"Online": "Mobile", "ATM": "ATM Machine"}.get(channel, "POS Terminal")
    row = pd.DataFrame([{
        "Amount_INR": amount, "Distance_From_Home_KM": dist, "Transactions_Last_24H": tx24, "Transaction_Hour": hour,
        "Age": age, "Credit_Limit_INR": limit,
        "Card_Present": 0 if channel == "Online" else 1, "Is_International": 1 if loc == "International" else 0,
        "Merchant_Category": cat, "Transaction_Channel": channel, "Device_Type": device, "Card_Type": card,
    }])
    cols = bundle["numeric_cols"] + bundle["flag_cols"] + bundle["category_cols"]
    X = bundle["preprocessor"].transform(row[cols])
    prob = float(bundle["model"].predict_proba(X)[0, 1])

    if prob >= 0.5:
        cls, text = "v-high", f"🚨 HIGH RISK: likely fraud ({prob * 100:.0f}%)"
    elif prob >= 0.25:
        cls, text = "v-med", f"⚠️ MEDIUM RISK: needs a review ({prob * 100:.0f}%)"
    else:
        cls, text = "v-low", f"✅ LOW RISK: looks normal ({prob * 100:.0f}%)"

    g, v = st.columns([1, 1])
    with g:
        gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=prob * 100, number={"suffix": "%", "font": {"color": "#F3E9FF"}},
            title={"text": "Fraud probability", "font": {"color": "#F3E9FF"}},
            gauge={"axis": {"range": [0, 100], "tickcolor": "#B9A6D6"}, "bar": {"color": "#FFFFFF", "thickness": 0.25},
                   "bgcolor": "rgba(0,0,0,0)",
                   "steps": [{"range": [0, 25], "color": "#1F7A5C"}, {"range": [25, 50], "color": "#B07F00"},
                             {"range": [50, 100], "color": "#B3243F"}]}))
        show(style(gauge, 320))
    with v:
        st.markdown("&nbsp;")
        st.markdown(f'<div class="verdict {cls}">{text}</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="note">Model: <b>{bundle["model_name"]}</b>. This is a practice model trained on synthetic data. '
                    f'It is a demonstration, not a real fraud-screening tool.</div>', unsafe_allow_html=True)