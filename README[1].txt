# Small Business Sales Dashboard

## Files
- `Small_Business_Sales_Dashboard.ipynb` — Google Colab notebook (run the single code cell).
- `app.py` — standalone Python dashboard application.
- `requirements.txt` — required Python packages.
- `sales_ledger_template.csv` — blank August-November 2026 ledger template.
- `survey_responses.csv` — copy of the uploaded Google Forms survey CSV.

## Google Colab instructions
1. Extract this ZIP file on your computer.
2. Open https://colab.research.google.com/
3. Upload/open `Small_Business_Sales_Dashboard.ipynb`.
4. Run the notebook cell.
5. In the dashboard, upload `survey_responses.csv`.
6. Enter verified figures from the handwritten ledger in the editable table.
7. Click **UPDATE DASHBOARD**.

## Important data notes
- The included survey CSV contains 4 survey respondents and 22 columns.
- Survey responses are not daily sales transactions.
- The August notebook image is a monthly summary; September-November are daily records.
- The handwritten sales values have not been automatically guessed or fabricated.
- The ledger template is blank so you can encode only figures you can verify.
- Current forecasting predicts aggregate daily sales revenue, not individual product quantities.
- Product-level demand forecasting requires dated product names and quantities sold.

## Run locally
Install packages:
`pip install -r requirements.txt`

Then run:
`python app.py`

The app uses Gradio share links when launched with `share=True`.
