"""
app.py
------
Streamlit demo UI for the L1 assignment pipeline.

Run locally:      streamlit run app.py
Deploy for free:   push this repo to GitHub (WITHOUT data/messages.csv, see
                    .gitignore) and deploy on https://share.streamlit.io
                    (Streamlit Community Cloud) pointing at app.py. You will
                    need to re-add the CSV as a private upload at runtime
                    (the app supports uploading it through the sidebar)
                    since the raw dataset must not be published publicly.
"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st 

sys.path.insert(0, str(Path(__file__).parent / "src"))
from pipeline import load_messages, run as run_pipeline  # noqa: E402
from l2 import run_l2  # noqa: E402
from classify import classify_message  # noqa: E402
from extract import extract_item  # noqa: E402
from sensitive import detect_sensitive  # noqa: E402

st.set_page_config(page_title="L1 Message Intelligence Demo", layout="wide")
st.title("Message Intelligence System")
st.caption(
    "Classification • Task/Event Extraction • Sensitive Information Detection "
    "— fully local, rule-based, no message text sent to any external service."
)

# ---------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------
st.sidebar.header("Dataset")
default_path = Path("data/messages.csv")
uploaded = st.sidebar.file_uploader("Upload messages.csv", type=["csv"])

if uploaded is not None:
    df = pd.read_csv(uploaded, encoding="utf-8-sig")
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as l1_tmp:
        l1_tmp.write(uploaded.getvalue())
        l1_runtime_path = l1_tmp.name
elif default_path.exists():
    df = pd.read_csv(default_path, encoding="utf-8-sig")
    l1_runtime_path = str(default_path)
else:
    st.warning("Upload a messages.csv file (columns: message_id, timestamp, sender, message) to begin.")
    st.stop()

df = df.sort_values("timestamp").reset_index(drop=True)
st.sidebar.success(f"Loaded {len(df)} messages")

mandatory_ids = []
mand_path = Path("data/mandatory_demo_ids.csv")
mand_upload = st.sidebar.file_uploader("Upload mandatory_demo_ids.csv (optional)", type=["csv"])
if mand_upload is not None:
    mandatory_ids = pd.read_csv(mand_upload, encoding="utf-8-sig").iloc[:, 0].tolist()
elif mand_path.exists():
    mandatory_ids = pd.read_csv(mand_path, encoding="utf-8-sig").iloc[:, 0].tolist()

# ---------------------------------------------------------------------
# Run pipeline (cached)
# ---------------------------------------------------------------------
@st.cache_data(show_spinner="Running classification, extraction, and sensitive-info detection...")
def process(dataframe: pd.DataFrame):
    from datetime import datetime
    classifications, items, findings = [], [], []
    for _, row in dataframe.iterrows():
        mid, sender, text = row["message_id"], row["sender"], row["message"]
        try:
            ts = datetime.strptime(str(row["timestamp"]), "%Y-%m-%d %H:%M:%S")
        except Exception:
            ts = None
        c = classify_message(mid, sender, text)
        classifications.append(c)
        item = extract_item(mid, c.category, text, msg_ts=ts)
        if item:
            items.append(item)
        finding = detect_sensitive(mid, text)
        if finding:
            findings.append(finding)
    return classifications, items, findings


classifications, items, findings = process(df)

cls_df = pd.DataFrame([c.__dict__ for c in classifications])
items_df = pd.DataFrame([i.__dict__ for i in items])
sens_df = pd.DataFrame([f.__dict__ for f in findings])

# ---------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------
tab_overview, tab_classify, tab_extract, tab_sensitive, tab_mandatory = st.tabs(
    ["Overview", "Part 1 — Classification", "Part 2 — Tasks & Events",
     "Part 3 — Sensitive Info", "Mandatory Demo IDs"]
)

with tab_overview:
    st.subheader("Dataset overview")
    safe_preview = df.copy()
    safe_preview["message"] = [
        detect_sensitive(mid, msg).masked_text if detect_sensitive(mid, msg) else msg
        for mid, msg in zip(df["message_id"], df["message"])
    ]
    st.dataframe(safe_preview.head(10), use_container_width=True)
    st.caption("Preview only — any sensitive values above are already masked.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total messages", len(df))
    c2.metric("Tasks/Events extracted", len(items_df))
    c3.metric("Sensitive messages", len(sens_df))
    c4.metric("Categories", cls_df["category"].nunique())

    st.subheader("Category breakdown")
    st.bar_chart(cls_df["category"].value_counts())

with tab_classify:
    st.subheader("All classifications")
    category_filter = st.multiselect(
        "Filter by category", sorted(cls_df["category"].unique()),
        default=sorted(cls_df["category"].unique()),
    )
    st.dataframe(
        cls_df[cls_df["category"].isin(category_filter)].sort_values("confidence"),
        use_container_width=True, height=500,
    )

with tab_extract:
    st.subheader("Extracted tasks & events")
    type_filter = st.radio("Type", ["all", "task", "event"], horizontal=True)
    view = items_df if type_filter == "all" else items_df[items_df["type"] == type_filter]
    st.dataframe(view, use_container_width=True, height=500)
    st.caption("`date`, `time`, or `person` shown as None means it was not explicitly stated in the message.")

with tab_sensitive:
    st.subheader("Sensitive information findings (masked)")
    st.dataframe(sens_df, use_container_width=True, height=500)
    st.caption("`masked_text` is the only safe-to-display version — raw sensitive values are never shown here.")

with tab_mandatory:
    st.subheader("15 mandatory demo message IDs")
    if not mandatory_ids:
        st.info("Upload mandatory_demo_ids.csv in the sidebar to populate this tab.")
    else:
        merged = cls_df[cls_df["message_id"].isin(mandatory_ids)].merge(
            df[["message_id", "message"]], on="message_id", how="left"
        )
        merged["message"] = [
            detect_sensitive(r.message_id, r.message).masked_text
            if detect_sensitive(r.message_id, r.message) else r.message
            for r in merged.itertuples()
        ]
        st.dataframe(merged, use_container_width=True, height=500)

# ---------------------------------------------------------------------
# L2 extension
# ---------------------------------------------------------------------
st.divider()
st.header("L2 — Priority, Related Messages & Local Assistant")
st.caption("L2 is processed after L1 in timestamp order. Sensitive message text is masked before display or retrieval.")

l2_path = Path("L2_Candidate_Dataset/l2_messages.csv")
demo_path = Path("L2_Candidate_Dataset/l2_demo_messages.csv")
query_path = Path("L2_Candidate_Dataset/l2_demo_queries.csv")
l2_upload = st.sidebar.file_uploader("Upload l2_messages.csv", type=["csv"], key="l2_messages")
demo_upload = st.sidebar.file_uploader("Upload l2_demo_messages.csv", type=["csv"], key="l2_demo_messages")
query_upload = st.sidebar.file_uploader("Upload l2_demo_queries.csv", type=["csv"], key="l2_demo_queries")

if l2_upload is not None and demo_upload is not None:
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as l2_tmp:
        l2_tmp.write(l2_upload.getvalue())
        l2_runtime_path = l2_tmp.name
    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as demo_tmp:
        demo_tmp.write(demo_upload.getvalue())
        demo_runtime_path = demo_tmp.name
    if query_upload is not None:
        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as query_tmp:
            query_tmp.write(query_upload.getvalue())
            query_runtime_path = query_tmp.name
    else:
        query_runtime_path = str(query_path) if query_path.exists() else None
elif l2_path.exists() and demo_path.exists():
    l2_runtime_path = str(l2_path)
    demo_runtime_path = str(demo_path)
    query_runtime_path = str(query_path) if query_path.exists() else None
else:
    l2_runtime_path = None
    demo_runtime_path = None
    query_runtime_path = None

if l2_runtime_path and demo_runtime_path and query_runtime_path:
    try:
        l2_result = run_l2(
            l1_runtime_path, l2_runtime_path, "output",
            query_runtime_path, demo_runtime_path,
        )
    except (KeyError, ValueError) as error:
        st.error(
            "Could not process the L2 files. Upload message CSVs with columns "
            "message_id, timestamp, sender, message. Upload l2_demo_queries.csv "
            "only in the queries uploader. Details: " + str(error)
        )
        st.stop()
    demo_df = pd.DataFrame([row for row in l2_result["rows"] if row["message_id"].startswith("DEMO_")])
    l2_priority_df = pd.DataFrame(l2_result["priority_decisions"])
    l2_groups_df = pd.DataFrame(l2_result["related_groups"])
    l2_privacy_df = pd.DataFrame(l2_result["privacy_routing"])
    l2_answers_df = pd.DataFrame(l2_result["assistant_answers"])
    l2_tab_demo, l2_tab_priority, l2_tab_groups, l2_tab_assistant, l2_tab_privacy, l2_tab_benchmark = st.tabs(
        ["Demo Batch", "Priority", "Related Groups", "Assistant", "Privacy Routing", "Benchmark"]
    )
    with l2_tab_demo:
        st.success(f"Processed {len(demo_df)} unseen demo messages after the L1 and L2 batches.")
        st.dataframe(demo_df, use_container_width=True, height=450)
        st.caption("Sensitive values in the demo batch are masked before display.")
    with l2_tab_priority:
        st.dataframe(l2_priority_df, use_container_width=True, height=450)
    with l2_tab_groups:
        st.dataframe(l2_groups_df, use_container_width=True, height=450)
    with l2_tab_assistant:
        selected_query = st.selectbox("Demo query", l2_answers_df["query"].tolist())
        selected = l2_answers_df[l2_answers_df["query"] == selected_query].iloc[0]
        st.subheader("Answer")
        st.write(selected["answer"])
        st.json({
            "supporting_message_ids": selected["supporting_message_ids"],
            "related_group_ids": selected["related_group_ids"],
            "relevance_scores": selected["relevance_scores"],
            "reason": selected["reason"],
        })
        st.subheader("All supplied query results")
        st.dataframe(l2_answers_df[["query", "answer", "supporting_message_ids", "related_group_ids"]], use_container_width=True, height=400)
    with l2_tab_privacy:
        st.dataframe(l2_privacy_df, use_container_width=True, height=450)
    with l2_tab_benchmark:
        st.json(l2_result["benchmark_report"])
else:
    st.info("Upload both L2 message batches, or place the private L2 files in L2_Candidate_Dataset/, to enable the L2 tabs.")
