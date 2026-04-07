# Linear Regression Learning Lab

An interactive Streamlit app for visualizing how linear regression learns a best-fit line, minimizes mean squared error, and responds to different learning rates, noise, and outliers.

## Run Locally

1. Create and activate a virtual environment:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Launch the app:

   ```bash
   streamlit run app.py
   ```

## Deploy on Streamlit Cloud

1. Push this repository to GitHub.
2. Go to https://streamlit.io/cloud and sign in.
3. Click **New app**.
4. Select the repository: `Tia-ani/Streamlit-Project`.
5. Set the branch to `main`.
6. Set the main file path to `app.py`.
7. Click **Deploy**.

## Files

- `app.py` contains the interactive visualization app.
- `requirements.txt` lists the Python dependencies.
- `.gitignore` excludes the virtual environment and Python cache files.