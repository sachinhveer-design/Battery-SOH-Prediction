# Battery IQ — Lithium-Ion Battery SOH Prediction

A Streamlit dashboard for the MLDL course project using NASA battery ageing data.

## Features
- Battery selection (B0005, B0006, B0007, B0018)
- Actual SOH degradation visualization
- Random Forest, SVR and LSTM predictions
- ICA feature visualization
- Previously recorded cross-validation metrics
- Downloadable battery-level prediction CSV

## Run locally
1. Install Python 3.10 or 3.11.
2. Open a terminal in this folder.
3. Run `pip install -r requirements.txt`.
4. Run `streamlit run app.py`.

## Deploy
Push the contents of this folder to a GitHub repository. In Streamlit Community Cloud, create an app from that repository and set the main file path to `app.py`.

## Method note
The saved RF and SVR models and the saved LSTM model are final deployment models fitted using the available feature dataset. The metrics displayed in the app are the separately saved validation metrics from the project notebook. They are not training scores from the final deployment models.

The LSTM uses a 10-cycle input window. Its first nine cycle rows therefore have no LSTM prediction.
