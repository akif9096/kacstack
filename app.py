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
elif default_path.exists():
    df = pd.read_csv(default_path, encoding="utf-8-sig")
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
