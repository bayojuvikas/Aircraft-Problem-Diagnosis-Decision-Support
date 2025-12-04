import os
import numpy as np
import pandas as pd
import streamlit as st

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

# -----------------------------
# Configuration & constants
# -----------------------------
DATA_DIR = "data"
DATA_PATH = os.path.join(DATA_DIR, "aircraft_problems.csv")

CASE_LABELS = {
    "Any (All)": "any",
    "Ground only": "ground",
    "Air only": "air",
    "Both ground & air": "both",
}


# -----------------------------
# Data layer
# -----------------------------
def create_synthetic_dataset() -> pd.DataFrame:
    """Create a synthetic dataset to simulate historical aircraft problems."""
    records = [
        {
            "problem_id": "P001",
            "problem_description": "Engine vibration detected during takeoff roll on runway",
            "solution": "Inspect engine mounts, fan blades, and perform vibration analysis on the affected engine.",
            "case_type": "ground",
        },
        {
            "problem_id": "P002",
            "problem_description": "Cabin pressurization warning while climbing to cruise altitude",
            "solution": "Check outflow valve operation, pressure controller, and inspect for possible leaks in fuselage seals.",
            "case_type": "air",
        },
        {
            "problem_id": "P003",
            "problem_description": "Landing gear fails to retract after takeoff",
            "solution": "Verify hydraulic pressure, check landing gear actuator and position sensors, then perform retraction test on jacks.",
            "case_type": "air",
        },
        {
            "problem_id": "P004",
            "problem_description": "Autopilot disconnects frequently during cruise",
            "solution": "Examine autopilot servos, flight control computers, and check for intermittent electrical connections in the AFCS.",
            "case_type": "air",
        },
        {
            "problem_id": "P005",
            "problem_description": "Brakes overheating during taxi and after landing rollout",
            "solution": "Check brake wear indicators, hydraulic brake system, and ensure correct brake application technique during taxi.",
            "case_type": "ground",
        },
        {
            "problem_id": "P006",
            "problem_description": "Fuel imbalance between left and right wing tanks observed in flight",
            "solution": "Review fuel transfer pump operation, crossfeed valve status, and inspect for possible leaks or sensor miscalibration.",
            "case_type": "air",
        },
        {
            "problem_id": "P007",
            "problem_description": "Electrical burning smell in cockpit while on ground power",
            "solution": "Isolate cockpit electrical panels, inspect wiring harnesses and circuit breakers, and perform insulation resistance checks.",
            "case_type": "ground",
        },
        {
            "problem_id": "P008",
            "problem_description": "Navigation display intermittently blank both on ground and in air",
            "solution": "Check display unit connectors, data buses, and perform BIT (built-in test) on navigation computers.",
            "case_type": "both",
        },
        {
            "problem_id": "P009",
            "problem_description": "Frequent nuisance cargo door warning in climb and descent",
            "solution": "Inspect cargo door sensors, latching mechanism, and adjust position switches as per AMM.",
            "case_type": "both",
        },
        {
            "problem_id": "P010",
            "problem_description": "Engine oil pressure fluctuations noticed during taxi and cruise",
            "solution": "Verify oil quantity, inspect oil pressure transducer and lines, and check engine lubrication system for blockages.",
            "case_type": "both",
        },
    ]
    df = pd.DataFrame(records)
    df["helpful_count"] = 0
    df["not_helpful_count"] = 0
    return df


def load_dataset() -> pd.DataFrame:
    """Load dataset from disk or create a synthetic one if it doesn't exist."""
    os.makedirs(DATA_DIR, exist_ok=True)

    if os.path.exists(DATA_PATH):
        df = pd.read_csv(DATA_PATH)
    else:
        df = create_synthetic_dataset()
        df.to_csv(DATA_PATH, index=False)

    # Ensure required columns exist
    if "helpful_count" not in df.columns:
        df["helpful_count"] = 0
    if "not_helpful_count" not in df.columns:
        df["not_helpful_count"] = 0

    # Basic cleaning
    df["problem_description"] = df["problem_description"].fillna("")
    df["solution"] = df["solution"].fillna("")
    df["case_type"] = df["case_type"].fillna("both").str.lower()

    return df


def save_dataset(df: pd.DataFrame) -> None:
    """Persist the dataset to disk."""
    df.to_csv(DATA_PATH, index=False)


# -----------------------------
# AIML layer (TF-IDF search)
# -----------------------------
def train_search_model(df: pd.DataFrame):
    """Train a TF-IDF model on problem descriptions."""
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(df["problem_description"])
    return vectorizer, tfidf_matrix


def search_by_text(
    query: str,
    df: pd.DataFrame,
    vectorizer: TfidfVectorizer,
    tfidf_matrix,
    case_filter: str = "any",
    top_k: int = 5,
):
    """Search for similar problems by text query with optional case filter."""
    query = query.strip()
    if not query:
        return pd.DataFrame()

    # Filter by case if needed
    if case_filter != "any":
        mask = df["case_type"].str.lower() == case_filter
        df_sub = df[mask].copy()
        if df_sub.empty:
            return pd.DataFrame()
        tfidf_sub = tfidf_matrix[mask.values]
    else:
        df_sub = df.copy()
        tfidf_sub = tfidf_matrix

    # Compute cosine similarity between query and all problems
    query_vec = vectorizer.transform([query])
    cosine_similarities = linear_kernel(query_vec, tfidf_sub).flatten()

    # Simple reinforcement signal from feedback
    helpful = df_sub["helpful_count"].fillna(0).values
    not_helpful = df_sub["not_helpful_count"].fillna(0).values
    net_feedback = helpful - not_helpful

    # Combine similarity with feedback (small weight)
    scores = cosine_similarities + 0.05 * np.tanh(net_feedback)

    # Get top-k indices
    if len(scores) == 0:
        return pd.DataFrame()

    top_indices = scores.argsort()[::-1][:top_k]
    results = df_sub.iloc[top_indices].copy()
    results["similarity"] = cosine_similarities[top_indices]
    results["score"] = scores[top_indices]

    return results


# -----------------------------
# Streamlit app
# -----------------------------
def init_session_state():
    if "df" not in st.session_state:
        df = load_dataset()
        vectorizer, tfidf_matrix = train_search_model(df)
        st.session_state["df"] = df
        st.session_state["vectorizer"] = vectorizer
        st.session_state["tfidf_matrix"] = tfidf_matrix


def main():
    st.set_page_config(
        page_title="Aircraft Problem Diagnosis (Offline AIML)",
        layout="wide",
    )

    st.title("✈️ Aircraft Problem Diagnosis & Decision Support (Offline AIML)")
    st.caption(
        "Search historical troubleshooting data by Problem ID or description, "
        "and capture new problems & feedback for continuous improvement."
    )

    init_session_state()

    df = st.session_state["df"]
    vectorizer = st.session_state["vectorizer"]
    tfidf_matrix = st.session_state["tfidf_matrix"]

    # -------------------------
    # Sidebar controls
    # -------------------------
    st.sidebar.header("Search settings")

    mode = st.sidebar.radio(
        "Search mode",
        ["Search by Problem ID", "Search by Description / Keywords"],
    )

    case_label = st.sidebar.selectbox(
        "Operational context (case type)",
        list(CASE_LABELS.keys()),
    )
    case_filter = CASE_LABELS[case_label]

    st.sidebar.markdown("---")
    st.sidebar.subheader("Dataset info")
    st.sidebar.write(f"Total records: **{len(df)}**")
    st.sidebar.write(
        df["case_type"]
        .value_counts()
        .rename_axis("case_type")
        .reset_index(name="count")
    )

    # -------------------------
    # Main area: search
    # -------------------------
    st.markdown("## 🔍 Search for a problem")

    if mode == "Search by Problem ID":
        problem_id_input = st.text_input(
            "Enter Problem ID",
            placeholder="e.g. P001",
        )

        if st.button("Search by ID"):
            problem_id = problem_id_input.strip()
            if not problem_id:
                st.warning("Please enter a Problem ID.")
            else:
                result = df[df["problem_id"].str.upper() == problem_id.upper()]

                if result.empty:
                    st.error(f"No record found for Problem ID **{problem_id}**.")
                else:
                    row = result.iloc[0]
                    st.success(f"Match found for Problem ID **{row['problem_id']}**")

                    col1, col2 = st.columns(2)
                    with col1:
                        st.markdown("**Case type:**")
                        st.code(row["case_type"])
                    with col2:
                        st.markdown("**Historical helpful votes:**")
                        st.code(
                            f"👍 {row['helpful_count']}   👎 {row['not_helpful_count']}"
                        )

                    st.markdown("**Problem description:**")
                    st.write(row["problem_description"])

                    st.markdown("**Recommended solution:**")
                    st.write(row["solution"])

    else:
        query = st.text_area(
            "Describe the problem or enter keywords",
            placeholder=(
                "Example: engine oil pressure fluctuating during cruise, "
                "or 'autopilot disconnects repeatedly'"
            ),
        )

        top_k = st.slider("Number of suggestions to show", 1, 10, 5)

        if st.button("Search by description"):
            if not query.strip():
                st.warning("Please enter a problem description or some keywords.")
            else:
                results = search_by_text(
                    query,
                    df,
                    vectorizer,
                    tfidf_matrix,
                    case_filter=case_filter,
                    top_k=top_k,
                )

                if results is None or results.empty:
                    st.error(
                        "No matching historical problems found "
                        "for this description and selected case type."
                    )
                else:
                    st.success(
                        f"Found **{len(results)}** candidate solution(s). "
                        "Review and mark which one solved the issue."
                    )
                    for idx, (_, row) in enumerate(results.iterrows()):
                        with st.expander(
                            f"[{idx+1}] Problem ID: {row['problem_id']} "
                            f"(case: {row['case_type']}, "
                            f"similarity: {row['similarity']:.2f})",
                            expanded=(idx == 0),
                        ):
                            st.markdown("**Problem description:**")
                            st.write(row["problem_description"])

                            st.markdown("**Recommended solution:**")
                            st.write(row["solution"])

                            st.markdown(
                                f"Similarity score: `{row['similarity']:.3f}`  "
                                f" | Reinforced score: `{row['score']:.3f}`"
                            )
                            st.markdown(
                                f"Historical feedback: 👍 `{int(row['helpful_count'])}` "
                                f" | 👎 `{int(row['not_helpful_count'])}`"
                            )

                            # Feedback buttons
                            col_fb1, col_fb2 = st.columns(2)
                            with col_fb1:
                                if st.button(
                                    "👍 This solved the issue",
                                    key=f"helpful_{row['problem_id']}_{idx}",
                                ):
                                    mask = (
                                        st.session_state["df"]["problem_id"]
                                        == row["problem_id"]
                                    )
                                    st.session_state["df"].loc[
                                        mask, "helpful_count"
                                    ] += 1
                                    save_dataset(st.session_state["df"])
                                    st.success(
                                        "Feedback recorded as helpful. "
                                        "This will be prioritized in future searches."
                                    )

                            with col_fb2:
                                if st.button(
                                    "👎 Did not solve the issue",
                                    key=f"not_helpful_{row['problem_id']}_{idx}",
                                ):
                                    mask = (
                                        st.session_state["df"]["problem_id"]
                                        == row["problem_id"]
                                    )
                                    st.session_state["df"].loc[
                                        mask, "not_helpful_count"
                                    ] += 1
                                    save_dataset(st.session_state["df"])
                                    st.info(
                                        "Feedback recorded as not helpful. "
                                        "We will deprioritize this solution."
                                    )

    st.markdown("---")

    # -------------------------
    # Add new problem (reinforcement / continuous learning)
    # -------------------------
    st.markdown("## ➕ Add a new problem & solution (learning layer)")
    st.caption(
        "Use this when you encounter a new issue or a better solution "
        "that is not present in historical data. This will expand the knowledge base."
    )

    with st.form("add_problem_form", clear_on_submit=True):
        new_id = st.text_input("New Problem ID", placeholder="e.g. P011")
        new_desc = st.text_area(
            "Problem description",
            placeholder="Describe the fault, when it occurs (ground/air), and any relevant context.",
        )
        new_solution = st.text_area(
            "Solution / Recommended action",
            placeholder="Describe the troubleshooting steps or corrective action.",
        )
        new_case_label = st.selectbox(
            "Case type (where does this occur?)",
            ["Ground only", "Air only", "Both ground & air"],
        )

        submitted = st.form_submit_button("Save new problem & retrain model")
        if submitted:
            new_id_stripped = new_id.strip()
            if not new_id_stripped or not new_desc.strip() or not new_solution.strip():
                st.error("Problem ID, description, and solution are all required.")
            elif new_id_stripped.upper() in df["problem_id"].str.upper().values:
                st.error(
                    f"Problem ID '{new_id_stripped}' already exists. "
                    "Please choose a unique ID."
                )
            else:
                new_case_type = CASE_LABELS[new_case_label]  # ground / air / both
                new_row = {
                    "problem_id": new_id_stripped,
                    "problem_description": new_desc.strip(),
                    "solution": new_solution.strip(),
                    "case_type": new_case_type,
                    "helpful_count": 0,
                    "not_helpful_count": 0,
                }

                st.session_state["df"] = pd.concat(
                    [st.session_state["df"], pd.DataFrame([new_row])],
                    ignore_index=True,
                )
                save_dataset(st.session_state["df"])

                # Retrain TF-IDF model with new data
                vectorizer, tfidf_matrix = train_search_model(
                    st.session_state["df"]
                )
                st.session_state["vectorizer"] = vectorizer
                st.session_state["tfidf_matrix"] = tfidf_matrix

                st.success(
                    "New problem & solution added successfully. "
                    "Search model retrained on updated historical data."
                )


if __name__ == "__main__":
    main()