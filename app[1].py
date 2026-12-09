# ================================================================
# SMALL BUSINESS SALES PATTERN ANALYSIS & DEMAND FORECASTING
# Interactive Decision Support Dashboard | San Teodoro, Agusan del Sur
# ================================================================
# Run in Google Colab or locally.
# Upload the Google Forms survey CSV in the dashboard.
# Enter verified handwritten ledger figures in the editable table.
# Blank/unreadable values are deliberately left blank, never invented.
# ================================================================

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import gradio as gr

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
# Enter values only after checking the original handwritten records.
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
    if file_path is None:
        return pd.DataFrame()
    if isinstance(file_path, str):
        return pd.read_csv(file_path)
    # Handles Gradio versions that return an uploaded file object.
    return pd.read_csv(file_path.name)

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
            "### Upload the Google Forms CSV to view survey findings.",
            empty_chart("Business Type Distribution"),
            empty_chart("Best-Selling Products (Survey Mentions)"),
            empty_chart("Inventory Monitoring Methods"),
            empty_chart("Dashboard Usefulness")
        )

    try:
        df = read_survey(file_path)
        df.columns = [str(c).replace("\u200e", "").strip() for c in df.columns]
    except Exception as e:
        msg = f"**Could not read CSV:** `{e}`"
        return msg, *(empty_chart(t) for t in [
            "Business Type Distribution", "Best-Selling Products",
            "Inventory Monitoring Methods", "Dashboard Usefulness"
        ])

    n = len(df)

    # Business types
    c = find_col(df, "Type of Business")
    if c:
        counts = df[c].fillna("Not specified").value_counts().rename_axis(
            "Business Type"
        ).reset_index(name="Respondents")
        f_business = px.pie(
            counts, names="Business Type", values="Respondents",
            hole=0.4, title="Business Type Distribution"
        )
    else:
        f_business = empty_chart("Business Type Distribution")

    # Top products - responses may be comma/semicolon separated
    c = find_col(df, "top five best-selling products")
    items = []
    if c:
        for answer in df[c].dropna().astype(str):
            for item in answer.replace(";", ",").split(","):
                item = item.strip()
                if item:
                    items.append(item)
    if items:
        counts = pd.Series(items).value_counts().head(15).rename_axis(
            "Product"
        ).reset_index(name="Mentions")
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
        counts = df[c].fillna("Not answered").value_counts().rename_axis(
            "Method"
        ).reset_index(name="Respondents")
        f_inventory = px.bar(
            counts, x="Method", y="Respondents",
            title="Inventory Monitoring Methods"
        )
    else:
        f_inventory = empty_chart("Inventory Monitoring Methods")

    # Perception of dashboard features
    records = []
    for phrase, label in [
        ("dashboard showing sales trends", "Sales Trends"),
        ("dashboard that predicts future product demand", "Demand Forecasting")
    ]:
        c = find_col(df, phrase)
        if c:
            for response, count in df[c].fillna("Not answered").value_counts().items():
                records.append({
                    "Feature": label, "Response": str(response), "Count": int(count)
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

**Survey interpretation:** These responses describe the participating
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
        (df["Record Type"].str.lower() == "monthly summary") & df["Sales"].notna()
    ].copy()

    if daily.empty:
        return (
            "<h3>No daily sales entered yet.</h3><p>Enter verified figures in the ledger and update.</p>",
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
    best_date = daily.loc[daily["Sales"].idxmax(), "Date"].strftime("%b %d, %Y")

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

    order = ["Monday", "Tuesday", "Wednesday", "Thursday",
             "Friday", "Saturday", "Sunday"]
    weekday = daily.groupby("Day")["Sales"].mean().reindex(order).dropna().reset_index()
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
            "Enter at least 15 valid daily sales records. A larger "
            "historical dataset is recommended for more reliable evaluation.",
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
        "Decision Tree": DecisionTreeRegressor(max_depth=4, random_state=42),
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
                 if len(y_test) >= 2 and y_test.nunique() > 1 else np.nan
        })
        fitted[name] = model

    score_df = pd.DataFrame(scores)
    best_name = score_df.loc[score_df["RMSE"].idxmin(), "Model"]
    best_model = fitted[best_name]

    future_dates = pd.date_range(
        daily["Date"].max() + pd.Timedelta(days=1), periods=7, freq="D"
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
revenue only. The handwritten ledger does not identify each product's
quantity sold. Product-level demand forecasting requires dated product
names and quantities sold. Forecasts are estimates, not guaranteed sales.
"""
    return report, fig, score_df, forecast_df

# ----------------------- MAIN UPDATE -------------------------------
def update_dashboard(survey_file, ledger):
    try:
        (survey_report, f_business, f_products,
         f_inventory, f_usefulness) = survey_outputs(survey_file)

        (metrics, f_daily, f_monthly, f_weekday,
         daily_records, cleaned) = sales_outputs(ledger)

        (forecast_report, f_forecast,
         model_table, forecast_table) = forecast_outputs(ledger)

        respondents = 0
        if survey_file is not None:
            respondents = len(read_survey(survey_file))

        overview = f"""# BUSINESS OVERVIEW

**Project:** {PROJECT_TITLE}

**Location:** {PROJECT_LOCATION}

- Survey respondents loaded: **{respondents}**
- Valid daily sales records: **{len(daily_records)}**

---

{survey_report}

---

### Sales analysis
The sales analysis uses only encoded daily records. The August monthly
summary is kept separate and is not added to September-November daily totals.

### Forecasting
{forecast_report}

### Data quality
Blank and unreadable ledger entries are excluded, not treated as zero.
"""
        return (
            overview, metrics, f_business, f_products, f_inventory,
            f_usefulness, f_daily, f_monthly, f_weekday,
            forecast_report, f_forecast, model_table, forecast_table, cleaned
        )
    except Exception as e:
        err = f"**Dashboard processing error:** `{type(e).__name__}: {e}`"
        empty = empty_chart("Unable to generate chart")
        return (
            err, err, empty, empty, empty, empty, empty, empty, empty,
            err, empty, pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
        )

# ----------------------- GRADIO DASHBOARD --------------------------
CSS = """
.gradio-container {max-width: 1500px !important; margin: auto !important;}
#header {
  background: linear-gradient(120deg,#123c69,#2874a6);
  color: white; text-align: center; padding: 28px; border-radius: 14px;
}
.section {
  border-left: 5px solid #2874a6; padding: 10px 14px;
  margin-top: 18px; background: #edf4fa; border-radius: 5px;
}
"""

with gr.Blocks(
    title="Small Business Sales Dashboard",
    theme=gr.themes.Soft(),
    css=CSS
) as demo:

    gr.HTML(f"""
    <div id="header">
      <h1>SMALL BUSINESS SALES DASHBOARD</h1>
      <h3>Sales Pattern Analysis and Demand Forecasting</h3>
      <p>{PROJECT_LOCATION}</p>
      <p>Interactive Decision Support Dashboard</p>
    </div>
    """)

    gr.Markdown("""
    ## DATA INPUT

    Upload the Google Forms survey CSV. Enter verified values from the
    handwritten ledger in the editable table. Do not guess unclear numbers.
    """)

    survey_file = gr.File(
        label="Upload Google Forms Survey CSV",
        file_types=[".csv"],
        type="filepath"
    )

    gr.Markdown("### ACTUAL SALES LEDGER — AUGUST TO NOVEMBER 2026")
    ledger_input = gr.Dataframe(
        value=DEFAULT_LEDGER,
        headers=["Date", "Record Type", "Sales", "Total", "Extra"],
        datatype=["str", "str", "number", "number", "number"],
        interactive=True,
        row_count=(len(DEFAULT_LEDGER), "fixed"),
        col_count=(5, "fixed"),
        label="Editable Sales Ledger"
    )

    update_btn = gr.Button("UPDATE DASHBOARD", variant="primary", size="lg")

    gr.HTML('<div class="section"><h2>BUSINESS OVERVIEW</h2></div>')
    overview_out = gr.Markdown()
    metrics_out = gr.HTML()

    gr.HTML('<div class="section"><h2>SURVEY DATA ANALYSIS</h2></div>')
    with gr.Row():
        business_plot = gr.Plot(label="Business Type Distribution")
        product_plot = gr.Plot(label="Best-Selling Products")
    with gr.Row():
        inventory_plot = gr.Plot(label="Inventory Monitoring")
        usefulness_plot = gr.Plot(label="Dashboard Usefulness")

    gr.HTML('<div class="section"><h2>SALES PATTERN ANALYSIS</h2></div>')
    daily_plot = gr.Plot(label="Daily Sales Trend")
    monthly_plot = gr.Plot(label="Monthly Sales Performance")
    weekday_plot = gr.Plot(label="Average Sales by Weekday")

    gr.HTML('<div class="section"><h2>DEMAND FORECASTING</h2></div>')
    forecast_report_out = gr.Markdown()
    forecast_plot = gr.Plot(label="Seven-Day Sales Forecast")
    gr.Markdown("### MACHINE LEARNING MODEL COMPARISON")
    model_table_out = gr.Dataframe(label="MAE, RMSE and R²", interactive=False)
    gr.Markdown("### SEVEN-DAY FORECAST")
    forecast_table_out = gr.Dataframe(label="Predicted Daily Sales", interactive=False)
    gr.Markdown("### PROCESSED LEDGER")
    cleaned_table_out = gr.Dataframe(label="Cleaned Ledger", interactive=False)

    gr.Markdown("""
    ---
    **Research limitations**
    1. Survey results represent only the respondents in the uploaded CSV.
    2. Handwritten ledger values must be encoded accurately.
    3. Aggregate sales forecasting does not equal product-level demand forecasting.
    4. Product-level forecasting requires product names, dates, and quantities sold.
    5. Model scores depend on the amount and quality of historical data.
    """)

    update_btn.click(
        fn=update_dashboard,
        inputs=[survey_file, ledger_input],
        outputs=[
            overview_out, metrics_out, business_plot, product_plot,
            inventory_plot, usefulness_plot, daily_plot, monthly_plot,
            weekday_plot, forecast_report_out, forecast_plot,
            model_table_out, forecast_table_out, cleaned_table_out
        ]
    )

print("Launching dashboard...")
demo.launch(share=True, debug=False)
