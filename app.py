# ================================================================
# SMALL BUSINESS SALES PATTERN ANALYSIS & DEMAND FORECASTING
# Streamlit Dashboard | San Teodoro, Agusan del Sur
# ================================================================

import warnings
warnings.filterwarnings("ignore")

import io
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PROJECT_TITLE = (
    "Small Business Sales Pattern Analysis and Demand Forecasting "
    "Using Data Mining"
)
PROJECT_LOCATION = "San Teodoro, Agusan del Sur"

# ----------------------- LEDGER TEMPLATE ---------------------------
# August is a monthly summary row. September-November are daily rows.
# Enter only values verified from the original handwritten records.
ledger_rows = [{
    "Date": "2026-08-01",
    "Record Type": "Monthly Summary",
    "Sales": None,
    "Total": None,
    "Extra": None
}]
for d in pd.date_range("2026-09-01", "2026-11-30", freq="D"):
    ledger_rows.append({
        "Date": d.strftime("%Y-%m-%d"),
        "Record Type": "Daily",
        "Sales": None,
        "Total": None,
        "Extra": None
    })
DEFAULT_LEDGER = pd.DataFrame(ledger_rows)

# ----------------------- HELPERS -----------------------------------
def empty_chart(title, message="No data available yet"):
    fig = go.Figure()
    fig.update_layout(
        title=title,
        template="plotly_white",
        annotations=[dict(
            text=message, x=0.5, y=0.5,
            xref="paper", yref="paper",
            showarrow=False
        )]
    )
    return fig


def find_col(df, phrase):
    phrase = phrase.lower().strip()
    for col in df.columns:
        if phrase in str(col).replace("\u200e", "").strip().lower():
            return col
    return None


def read_survey(file_path):
    """Read a Streamlit-uploaded Google Forms CSV safely."""
    if file_path is None:
        return pd.DataFrame()

    try:
        file_path.seek(0)
        df = pd.read_csv(io.BytesIO(file_path.getvalue()))
        df.columns = [
            str(col).replace("\u200e", "").strip()
            for col in df.columns
        ]
        return df
    except Exception as e:
        st.error(f"Unable to read survey CSV: {e}")
        return pd.DataFrame()


def clean_ledger(data):
    df = pd.DataFrame(data).copy()
    needed = ["Date", "Record Type", "Sales", "Total", "Extra"]

    for col in needed:
        if col not in df.columns:
            df[col] = np.nan

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

    for col in ["Sales", "Total", "Extra"]:
        df[col] = pd.to_numeric(
            df[col].astype(str).str.replace(",", "", regex=False),
            errors="coerce"
        )

    df["Record Type"] = (
        df["Record Type"].fillna("Daily").astype(str).str.strip()
    )
    return df.dropna(subset=["Date"])


def survey_outputs(file_path):
    if file_path is None:
        return (
            "Upload the Google Forms CSV to view survey findings.",
            empty_chart("Business Type Distribution"),
            empty_chart("Best-Selling Products (Survey Mentions)"),
            empty_chart("Inventory Monitoring Methods"),
            empty_chart("Dashboard Usefulness")
        )

    df = read_survey(file_path)

    if df.empty:
        return (
            "The survey CSV could not be read or contains no records.",
            empty_chart("Business Type Distribution"),
            empty_chart("Best-Selling Products"),
            empty_chart("Inventory Monitoring Methods"),
            empty_chart("Dashboard Usefulness")
        )

    n = len(df)

    # Business types
    c = find_col(df, "Type of Business")
    if c:
        counts = (
            df[c].fillna("Not specified").value_counts()
            .rename_axis("Business Type").reset_index(name="Respondents")
        )
        f_business = px.pie(
            counts, names="Business Type", values="Respondents",
            hole=0.4, title="Business Type Distribution"
        )
    else:
        f_business = empty_chart("Business Type Distribution")

    # Best-selling products
    c = find_col(df, "top five best-selling products")
    items = []
    if c:
        for answer in df[c].dropna().astype(str):
            for item in answer.replace(";", ",").split(","):
                item = item.strip()
                if item:
                    items.append(item)

    if items:
        counts = (
            pd.Series(items).value_counts().head(15)
            .rename_axis("Product").reset_index(name="Mentions")
        )
        f_products = px.bar(
            counts, x="Mentions", y="Product", orientation="h",
            title="Best-Selling Products (Survey Mentions)"
        )
        f_products.update_layout(yaxis={"categoryorder": "total ascending"})
    else:
        f_products = empty_chart("Best-Selling Products (Survey Mentions)")

    # Inventory monitoring
    c = find_col(df, "How do you monitor your inventory")
    if c:
        counts = (
            df[c].fillna("Not answered").value_counts()
            .rename_axis("Method").reset_index(name="Respondents")
        )
        f_inventory = px.bar(
            counts, x="Method", y="Respondents",
            title="Inventory Monitoring Methods"
        )
    else:
        f_inventory = empty_chart("Inventory Monitoring Methods")

    # Dashboard feature perceptions
    records = []
    for phrase, label in [
        ("dashboard showing sales trends", "Sales Trends"),
        ("dashboard that predicts future product demand", "Demand Forecasting")
    ]:
        c = find_col(df, phrase)
        if c:
            for response, count in df[c].fillna("Not answered").value_counts().items():
                records.append({
                    "Feature": label,
                    "Response": str(response),
                    "Count": int(count)
                })

    if records:
        f_usefulness = px.bar(
            pd.DataFrame(records), x="Feature", y="Count",
            color="Response", barmode="group",
            title="Respondents' Views on Dashboard Features"
        )
    else:
        f_usefulness = empty_chart("Dashboard Usefulness")

    def frequency(phrase):
        col = find_col(df, phrase)
        if not col:
            return "Not available"
        return df[col].fillna("Not answered").value_counts().to_string()

    report = f"""## Survey Analysis

**Number of respondents:** {n}

**Business types**
{frequency("Type of Business")}

**Inventory monitoring**
{frequency("How do you monitor your inventory")}

**Restocking frequency**
{frequency("How often do you restock")}

**Difficulty determining restocking needs**
{frequency("How difficult is it to determine")}

**Survey interpretation:** These responses describe participating
businesses' reported practices and opinions. They are survey findings,
not transaction-level sales records.
"""
    return report, f_business, f_products, f_inventory, f_usefulness


def sales_outputs(ledger):
    df = clean_ledger(ledger)

    daily = df[
        (df["Record Type"].str.lower() == "daily") & df["Sales"].notna()
    ].copy()

    monthly_summary = df[
        (df["Record Type"].str.lower() == "monthly summary")
        & df["Sales"].notna()
    ].copy()

    if daily.empty:
        return (
            "### No daily sales entered yet.\n\nEnter verified figures in the ledger.",
            empty_chart("Daily Sales Trend"),
            empty_chart("Monthly Sales Performance"),
            empty_chart("Average Sales by Weekday"),
            pd.DataFrame(), df
        )

    daily = daily.sort_values("Date").drop_duplicates("Date", keep="last")

    total = daily["Sales"].sum()
    average = daily["Sales"].mean()
    highest = daily["Sales"].max()
    lowest = daily["Sales"].min()
    best_date = daily.loc[
        daily["Sales"].idxmax(), "Date"
    ].strftime("%b %d, %Y")

    daily["Day"] = daily["Date"].dt.day_name()
    daily["Month"] = daily["Date"].dt.to_period("M").astype(str)

    monthly = daily.groupby("Month", as_index=False)["Sales"].sum()

    f_monthly = px.bar(
        monthly, x="Month", y="Sales", text_auto=".2s",
        title="Monthly Sales Performance (from daily records)"
    )
    f_daily = px.line(
        daily, x="Date", y="Sales", markers=True,
        title="Daily Sales Trend"
    )

    order = [
        "Monday", "Tuesday", "Wednesday", "Thursday",
        "Friday", "Saturday", "Sunday"
    ]
    weekday = (
        daily.groupby("Day")["Sales"].mean()
        .reindex(order).dropna().reset_index()
    )
    f_weekday = px.bar(
        weekday, x="Day", y="Sales",
        title="Average Sales by Day of the Week"
    )

    metrics = f"""
    <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(165px,1fr));gap:12px">
      <div style="background:#eaf2ff;padding:18px;border-radius:12px"><small>Total recorded daily sales</small><h2>₱{total:,.2f}</h2></div>
      <div style="background:#eaf2ff;padding:18px;border-radius:12px"><small>Average daily sales</small><h2>₱{average:,.2f}</h2></div>
      <div style="background:#eaf2ff;padding:18px;border-radius:12px"><small>Highest daily sales</small><h2>₱{highest:,.2f}</h2></div>
      <div style="background:#eaf2ff;padding:18px;border-radius:12px"><small>Lowest daily sales</small><h2>₱{lowest:,.2f}</h2></div>
    </div>
    <p><b>Highest-sales date:</b> {best_date} &nbsp; | &nbsp;
    <b>Valid daily records:</b> {len(daily)} &nbsp; | &nbsp;
    <b>Monthly summary entries:</b> {len(monthly_summary)}</p>
    """

    return metrics, f_daily, f_monthly, f_weekday, daily, df


def make_features(dates, origin):
    dates = pd.Series(pd.to_datetime(dates))
    return pd.DataFrame({
        "Time_Index": (dates - origin).dt.days,
        "Day": dates.dt.day,
        "Weekday": dates.dt.dayofweek,
        "Month": dates.dt.month,
        "Day_of_Year": dates.dt.dayofyear,
        "Weekend": (dates.dt.dayofweek >= 5).astype(int)
    })


def forecast_outputs(ledger):
    df = clean_ledger(ledger)

    daily = df[
        (df["Record Type"].str.lower() == "daily") & df["Sales"].notna()
    ].copy()

    daily = daily.sort_values("Date").drop_duplicates("Date", keep="last")

    if len(daily) < 15:
        return (
            "### Not enough daily records for model evaluation.\n\n"
            "Enter at least 15 valid daily sales records. More historical "
            "data is recommended for more reliable evaluation.",
            empty_chart("Seven-Day Sales Forecast"),
            pd.DataFrame(), pd.DataFrame()
        )

    origin = daily["Date"].min()
    X = make_features(daily["Date"], origin)
    y = daily["Sales"].astype(float).reset_index(drop=True)

    split = int(len(daily) * 0.8)
    if split < 10 or len(daily) - split < 3:
        return (
            "### Not enough records for a chronological train/test split.",
            empty_chart("Seven-Day Sales Forecast"),
            pd.DataFrame(), pd.DataFrame()
        )

    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]

    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(
            max_depth=4, random_state=42
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=150, max_depth=5, random_state=42
        )
    }

    scores = []
    fitted = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)

        scores.append({
            "Model": name,
            "MAE": round(mean_absolute_error(y_test, pred), 2),
            "RMSE": round(np.sqrt(mean_squared_error(y_test, pred)), 2),
            "R2": round(r2_score(y_test, pred), 4)
                  if len(y_test) >= 2 and y_test.nunique() > 1
                  else np.nan
        })
        fitted[name] = model

    score_df = pd.DataFrame(scores)
    best_name = score_df.loc[score_df["RMSE"].idxmin(), "Model"]
    best_model = fitted[best_name]

    future_dates = pd.date_range(
        daily["Date"].max() + pd.Timedelta(days=1),
        periods=7, freq="D"
    )
    future_X = make_features(future_dates, origin)
    future_pred = np.maximum(best_model.predict(future_X), 0)

    forecast_df = pd.DataFrame({
        "Date": future_dates.strftime("%Y-%m-%d"),
        "Predicted Sales": np.round(future_pred, 2)
    })

    actual = daily[["Date", "Sales"]].copy()
    actual["Series"] = "Actual Sales"

    future = forecast_df.copy()
    future["Date"] = pd.to_datetime(future["Date"])
    future = future.rename(columns={"Predicted Sales": "Sales"})
    future["Series"] = "Forecast"

    combined = pd.concat([actual, future], ignore_index=True)

    fig = px.line(
        combined, x="Date", y="Sales", color="Series", markers=True,
        title="Actual Daily Sales and Seven-Day Forecast"
    )

    report = f"""## Demand Forecasting Results

**Selected model (lowest test RMSE):** {best_name}

- Training records: {len(X_train)}
- Testing records: {len(X_test)}
- Forecast horizon: 7 calendar days

**Metrics:** MAE is mean absolute error; RMSE is root mean squared error;
R² is the coefficient of determination.

**Important limitation:** This forecast estimates aggregate daily sales
revenue only. Product-level demand forecasting requires dated product
names and quantities sold. Forecasts are estimates, not guaranteed sales.
"""

    return report, fig, score_df, forecast_df


# ----------------------- STREAMLIT DASHBOARD -----------------------
st.set_page_config(
    page_title="Small Business Sales Dashboard",
    page_icon="📊",
    layout="wide"
)

st.markdown("""
<style>
.block-container {padding-top: 2rem; padding-bottom: 2rem;}
.main-title {
    background: linear-gradient(120deg,#123c69,#2874a6);
    color: white;
    padding: 25px;
    border-radius: 14px;
    text-align: center;
}
</style>
""", unsafe_allow_html=True)

st.markdown(
    f"""
    <div class="main-title">
      <h1>SMALL BUSINESS SALES DASHBOARD</h1>
      <h3>Sales Pattern Analysis and Demand Forecasting</h3>
      <p>{PROJECT_LOCATION}</p>
      <p>Interactive Decision Support Dashboard</p>
    </div>
    """,
    unsafe_allow_html=True
)

st.markdown("---")
st.header("1. Data Input")

survey_file = st.file_uploader(
    "Upload Google Forms Survey CSV",
    type=["csv"],
    help="Upload the survey response CSV exported from Google Forms."
)

st.subheader("Actual Sales Ledger — August to November 2026")
st.caption(
    "August is a monthly summary row. September–November are daily rows. "
    "Enter only verified values from the handwritten records."
)

ledger = st.data_editor(
    DEFAULT_LEDGER,
    use_container_width=True,
    num_rows="fixed",
    key="sales_ledger",
    column_config={
        "Date": st.column_config.TextColumn("Date (YYYY-MM-DD)"),
        "Record Type": st.column_config.SelectboxColumn(
            "Record Type",
            options=["Daily", "Monthly Summary"],
            required=True
        ),
        "Sales": st.column_config.NumberColumn(
            "Sales (₱)", min_value=0, step=0.01
        ),
        "Total": st.column_config.NumberColumn(
            "Total", min_value=0, step=0.01
        ),
        "Extra": st.column_config.NumberColumn(
            "Extra", min_value=0, step=0.01
        )
    }
)

st.markdown("---")

if st.button("UPDATE DASHBOARD", type="primary", use_container_width=True):
    try:
        (
            survey_report, f_business, f_products,
            f_inventory, f_usefulness
        ) = survey_outputs(survey_file)

        (
            metrics, f_daily, f_monthly, f_weekday,
            daily_records, cleaned
        ) = sales_outputs(ledger)

        (
            forecast_report, f_forecast,
            model_table, forecast_table
        ) = forecast_outputs(ledger)

        respondents = (
            len(read_survey(survey_file))
            if survey_file is not None else 0
        )

        st.header("2. Business Overview")
        col1, col2 = st.columns(2)
        col1.metric("Survey Respondents", respondents)
        col2.metric("Valid Daily Sales Records", len(daily_records))

        st.markdown(f"**Project:** {PROJECT_TITLE}")
        st.markdown(f"**Location:** {PROJECT_LOCATION}")

        st.markdown("---")
        st.header("3. Survey Data Analysis")
        st.markdown(survey_report)

        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(f_business, use_container_width=True)
            st.plotly_chart(f_inventory, use_container_width=True)
        with col2:
            st.plotly_chart(f_products, use_container_width=True)
            st.plotly_chart(f_usefulness, use_container_width=True)

        st.markdown("---")
        st.header("4. Sales Pattern Analysis")
        st.markdown(metrics, unsafe_allow_html=True)

        st.plotly_chart(f_daily, use_container_width=True)
        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(f_monthly, use_container_width=True)
        with col2:
            st.plotly_chart(f_weekday, use_container_width=True)

        st.markdown("---")
        st.header("5. Demand Forecasting")
        st.markdown(forecast_report)
        st.plotly_chart(f_forecast, use_container_width=True)

        st.subheader("Machine Learning Model Comparison")
        st.dataframe(model_table, use_container_width=True)

        st.subheader("Seven-Day Sales Forecast")
        st.dataframe(forecast_table, use_container_width=True)

        st.subheader("Processed Ledger")
        st.dataframe(cleaned, use_container_width=True)

        st.markdown("---")
        st.subheader("Research Limitations")
        st.markdown("""
        1. Survey results represent only respondents in the uploaded CSV.
        2. Handwritten ledger values must be encoded accurately.
        3. Aggregate sales forecasting is not product-level demand forecasting.
        4. Product-level forecasting requires product names, dates, and quantities sold.
        5. Model scores depend on the amount and quality of historical data.
        """)

        st.success("Dashboard updated successfully!")

    except Exception as e:
        st.error(f"Dashboard processing error: {type(e).__name__}: {e}")

else:
    st.info(
        "Upload your survey CSV and enter verified sales figures above. "
        "Then click UPDATE DASHBOARD to display the analysis."
    )

st.markdown("---")
st.caption(
    "Small Business Sales Pattern Analysis and Demand Forecasting "
    "| Research Decision Support Dashboard"
)






     
  
