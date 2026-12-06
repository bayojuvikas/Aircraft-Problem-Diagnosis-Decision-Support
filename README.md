# Aircraft Problem Diagnosis Decision Support (APDDS)

**Live App:** [apdds-app.streamlit.app](https://apdds-app.streamlit.app/)

An interactive AI-assisted decision support system built with **Streamlit** and **Scikit-learn** to help aviation maintenance and avionics engineers diagnose aircraft faults by matching reported symptoms against historical problem-solution records.

## Key Features
- **Semantic Symptom Matching:** Uses `TfidfVectorizer` and cosine similarity (`linear_kernel`) to rank the most relevant historical aircraft problems and recommended corrective actions.
- **Operational Context Filtering:** Filter diagnoses by flight phase (`Any`, `Ground only`, `Air only`, `Both ground & air`).
- **Decision Support Workflow:** Accelerates root-cause analysis and maintenance troubleshooting with structured problem IDs, descriptions, and AMM-aligned solutions.

## Tech Stack
- **Frontend / UI:** Streamlit
- **ML / NLP:** Scikit-learn (`TfidfVectorizer`, `linear_kernel`), NumPy, Pandas

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
