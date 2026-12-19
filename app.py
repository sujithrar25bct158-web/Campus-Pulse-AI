import streamlit as st
import pandas as pd
import plotly.express as px
import pickle

# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="CampusPulse AI",
    page_icon="🚀",
    layout="wide"
)

# --------------------------------
# LOAD DATA AND ML MODEL
# --------------------------------

dataset_df = pd.read_csv("dataset.csv")

with open("sentiment_model.pkl", "rb") as file:
    model = pickle.load(file)

# --------------------------------
# SESSION STORAGE
# --------------------------------

if "feedback_data" not in st.session_state:
    st.session_state.feedback_data = []

if "last_result" not in st.session_state:
    st.session_state.last_result = None

# --------------------------------
# CUSTOM CSS DESIGN
# --------------------------------

st.markdown("""
<style>

.stApp {
    background: linear-gradient(
        135deg,
        #10132D,
        #251447,
        #35145B
    );
    color: white;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

h1 {
    color: #FFFFFF !important;
    font-size: 44px !important;
    font-weight: 800 !important;
}

h2, h3 {
    color: #E9D5FF !important;
    font-weight: 700 !important;
}

p, label {
    color: #F3E8FF !important;
}

/* Metric Cards */

[data-testid="stMetric"] {
    background: linear-gradient(
        135deg,
        #292052,
        #52358A
    );
    padding: 22px;
    border-radius: 16px;
    border: 1px solid #A78BFA;
    box-shadow: 0 5px 18px rgba(0,0,0,0.25);
}

[data-testid="stMetricLabel"] {
    color: #E9D5FF !important;
}

[data-testid="stMetricValue"] {
    color: #FFFFFF !important;
    font-weight: 800 !important;
}

/* Chart Containers */

[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(49, 29, 83, 0.45);
    border: 1px solid #7955B5;
    border-radius: 16px;
    padding: 12px;
}

/* Dropdown */

[data-baseweb="select"] > div {
    background-color: #FFFFFF !important;
    border: 2px solid #A78BFA !important;
    border-radius: 10px !important;
}

[data-baseweb="select"] * {
    color: #241447 !important;
}

/* Dropdown Options */

[data-baseweb="popover"],
[data-baseweb="menu"] {
    background-color: #FFFFFF !important;
}

[role="option"] {
    color: #241447 !important;
    background-color: #FFFFFF !important;
}

/* Feedback Text Area */

.stTextArea textarea {
    background-color: #FFFFFF !important;
    color: #241447 !important;
    font-size: 16px !important;
    border: 2px solid #A78BFA !important;
    border-radius: 10px !important;
}

.stTextArea textarea::placeholder {
    color: #777777 !important;
}

/* Analyze Button */

.stButton button {
    background: linear-gradient(
        90deg,
        #7C3AED,
        #A855F7
    ) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    height: 48px !important;
    font-weight: bold !important;
}

.stButton button:hover {
    background: linear-gradient(
        90deg,
        #9333EA,
        #C084FC
    ) !important;
}

/* Divider */

hr {
    border-color: #7955B5 !important;
}
/* AI Prediction Result text visibility */
[data-testid="stAlert"] {
    background-color: #172554 !important;
    border: 1px solid #8b5cf6 !important;
    border-radius: 12px !important;
}

[data-testid="stAlert"] p,
[data-testid="stAlert"] span,
[data-testid="stAlert"] div {
    color: #ffffff !important;
    font-weight: bold !important;
}
[data-testid="stAlert"],
[data-testid="stAlert"] > div,
[data-testid="stAlert"] [data-testid="stMarkdownContainer"] {
    background-color: #172554 !important;
    color: #ffffff !important;
    border: 1px solid #9333ea !important;
    border-radius: 12px !important;
}

[data-testid="stAlert"] p,
[data-testid="stAlert"] span,
[data-testid="stAlert"] div {
    color: #ffffff !important;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------
# WEBSITE HEADER
# --------------------------------

st.title("🚀 CampusPulse AI")
page = st.sidebar.radio(
    "🚀 Navigation",
    ["Dashboard", "Analyze Feedback", "Feedback History"]
)
st.markdown(
    "### Every Feedback Matters"
)

st.caption(
    "AI-Powered Sentiment Analysis | College • Hotel • Product"
)

st.divider()

# --------------------------------
# COMBINE DATASET AND LIVE FEEDBACK
# --------------------------------

live_df = pd.DataFrame(
    st.session_state.feedback_data,
    columns=["Category", "Feedback", "Sentiment"]
)

base_df = dataset_df.rename(
    columns={
        "category": "Category",
        "feedback": "Feedback",
        "sentiment": "Sentiment"
    }
)

all_feedback = pd.concat(
    [base_df, live_df],
    ignore_index=True
)
if page == "Dashboard":
    # --------------------------------
    # DASHBOARD STATISTICS
    # --------------------------------

    st.header("📊 Feedback Analytics Dashboard")

    st.subheader("📚 Overall Feedback Statistics")

    total = len(all_feedback)

    positive = (
        all_feedback["Sentiment"] == "Positive"
    ).sum()

    negative = (
        all_feedback["Sentiment"] == "Negative"
    ).sum()

    neutral = (
        all_feedback["Sentiment"] == "Neutral"
    ).sum()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("📋 Total Records", total)
    c2.metric("😊 Positive", positive)
    c3.metric("😞 Negative", negative)
    c4.metric("😐 Neutral", neutral)

    # Percentages

    positive_percent = positive / total * 100 if total else 0
    negative_percent = negative / total * 100 if total else 0
    neutral_percent = neutral / total * 100 if total else 0

    st.markdown("### 📈 Sentiment Percentage")

    p1, p2, p3 = st.columns(3)

    p1.metric("Positive Rate", f"{positive_percent:.1f}%")
    p2.metric("Negative Rate", f"{negative_percent:.1f}%")
    p3.metric("Neutral Rate", f"{neutral_percent:.1f}%")

    st.divider()

    # --------------------------------
    # SENTIMENT DISTRIBUTION CHART
    # --------------------------------

    st.subheader("📊 Sentiment Distribution")

    left, right = st.columns(2)

    with left:
        with st.container(border=True):

            st.markdown("### 🍩 Sentiment Overview")

            sentiment_df = pd.DataFrame({
                "Sentiment": [
                    "Positive",
                    "Negative",
                    "Neutral"
                ],
                "Count": [
                    positive,
                    negative,
                    neutral
                ]
            })

            fig = px.pie(
                sentiment_df,
                names="Sentiment",
                values="Count",
                hole=0.55,
                color="Sentiment",
                color_discrete_map={
                    "Positive": "#22C55E",
                    "Negative": "#EF4444",
                    "Neutral": "#F59E0B"
                }
            )

            fig.update_traces(
                textinfo="label+percent",
                textfont=dict(
                    color="white",
                    size=14
                ),
                hovertemplate=(
                    "%{label}<br>"
                    "Count: %{value}<br>"
                    "Percentage: %{percent}"
                    "<extra></extra>"
                )
            )

            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(
                    color="white",
                    size=14,
                    family="Arial"
                ),
                legend=dict(
                    font=dict(color="white", size=14)
                ),
                margin=dict(t=25, b=20, l=20, r=20)
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    # --------------------------------
    # FEEDBACK BY CATEGORY CHART
    # --------------------------------

    with right:
        with st.container(border=True):

            st.markdown("### 🏷️ Feedback by Category")

            category_df = (
                all_feedback["Category"]
                .value_counts()
                .reindex(
                    ["College", "Hotel", "Product"],
                    fill_value=0
                )
                .rename_axis("Category")
                .reset_index(name="Feedback")
            )

            fig2 = px.bar(
                category_df,
                x="Category",
                y="Feedback",
                color="Category",
                text="Feedback",
                color_discrete_map={
                    "College": "#A78BFA",
                    "Hotel": "#22D3EE",
                    "Product": "#F472B6"
                }
            )

            fig2.update_traces(
                textposition="outside",
                textfont=dict(
                    color="white",
                    size=16
                )
            )

            fig2.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(
                    color="white",
                    size=14,
                    family="Arial"
                ),
                xaxis=dict(
                    title="Category",
                    tickfont=dict(color="white", size=13),
                    title_font=dict(color="white"),
                    gridcolor="#51416F"
                ),
                yaxis=dict(
                    title="Number of Feedbacks",
                    tickfont=dict(color="white"),
                    title_font=dict(color="white"),
                    gridcolor="#51416F"
                ),
                showlegend=False,
                margin=dict(t=30, b=40, l=30, r=20)
            )

            st.plotly_chart(
                fig2,
                use_container_width=True
            )

    st.divider()

    # --------------------------------
    # LIVE FEEDBACK ANALYTICS
    # --------------------------------

    st.subheader("⚡ Live Feedback Analytics")

    st.caption(
        "Statistics of feedback submitted during the current website session."
    )

    live_total = len(live_df)

    live_positive = (
        live_df["Sentiment"] == "Positive"
    ).sum()

    live_negative = (
        live_df["Sentiment"] == "Negative"
    ).sum()

    live_neutral = (
        live_df["Sentiment"] == "Neutral"
    ).sum()

    l1, l2, l3, l4 = st.columns(4)

    l1.metric("Live Total", live_total)
    l2.metric("Positive", live_positive)
    l3.metric("Negative", live_negative)
    l4.metric("Neutral", live_neutral)

    st.divider()

# --------------------------------
# FEEDBACK ANALYSIS
# --------------------------------
if page == "Analyze Feedback":
    st.header("💬 Analyze Your Feedback")

    choice = st.selectbox(
        "Select Feedback Category",
        ["College", "Hotel", "Product"]
    )

    review = st.text_area(
        "Enter Your Feedback",
        placeholder="Type your feedback here..."
    )

    if st.button("✨ Analyze Feedback", use_container_width=True):

        if review.strip():

            prediction = model.predict([review])[0]

            st.session_state.feedback_data.append({
                "Category": choice,
                "Feedback": review.strip(),
                "Sentiment": prediction
            })

            st.session_state.last_result = {
                "Category": choice,
                "Feedback": review.strip(),
                "Sentiment": prediction
            }

            st.rerun()

        else:
            st.warning("Please enter your feedback.")

    # --------------------------------
    # DISPLAY PREDICTION RESULT
    # --------------------------------

    if st.session_state.last_result:

        result = st.session_state.last_result

        st.subheader("🎯 AI Prediction Result")

        st.success("Feedback analyzed successfully!")

        if result["Sentiment"] == "Positive":
            st.success("😊 Positive Feedback")

        elif result["Sentiment"] == "Negative":
            st.error("😞 Negative Feedback")

        else:
            st.warning("😐 Neutral Feedback")

        st.write("**Category:**", result["Category"])
        st.write("**Your Feedback:**", result["Feedback"])
# FEEDBACK HISTORY
st.divider()
st.header("📜 Feedback History")

if st.session_state.feedback_data:
    history_df = pd.DataFrame(st.session_state.feedback_data)
    st.dataframe(history_df, width="stretch")
else:
    st.info("No feedback history available yet.")
# --------------------------------
# FOOTER
# --------------------------------

st.divider()

st.markdown(
    "<center>🚀 <b>CampusPulse AI</b> | "
    "Every Feedback Matters | Machine Learning Project</center>",
    unsafe_allow_html=True
)
st.markdown("""
<style>
[data-testid="stSidebar"] {
    color: black !important;
}

[data-testid="stSidebar"] * {
    color: black !important;
}
</style>
""", unsafe_allow_html=True)