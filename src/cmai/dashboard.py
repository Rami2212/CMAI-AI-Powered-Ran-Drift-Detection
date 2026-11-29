"""Read-only Streamlit research monitor: python -m streamlit run src/cmai/dashboard.py."""
import json
from pathlib import Path
import pandas as pd
import streamlit as st

st.set_page_config(page_title="CMAI network monitoring", layout="wide")
st.title("CMAI network performance monitor")
st.caption("Retrospective research prototype · synthetic evaluation is not evidence of confirmed network failures")
root = Path(st.sidebar.text_input("Experiment folder", "data/results/research_v2"))
summary_path = root / "evaluation/evaluation_summary.json"
if not summary_path.exists():
    st.info("Run the research pipeline first to populate this monitor.")
    st.stop()
summary = json.loads(summary_path.read_text())
st.subheader("Detection experiment")
st.dataframe(pd.DataFrame(summary["methods"]).T, width="stretch")
@st.cache_data
def load_alerts(path, modified):
    return pd.read_parquet(path)
path = root / "detection/test_alerts.parquet"
alerts = load_alerts(str(path), path.stat().st_mtime)
cell = st.selectbox("Cell", sorted(alerts.cell_id.unique()))
kpis = summary["detector_config"]["kpis"]
kpi = st.selectbox("KPI", kpis)
group = alerts.loc[alerts.cell_id.eq(cell)].set_index("timestamp")
st.line_chart(group[[kpi]])
st.write("Flagged observations")
st.dataframe(group.loc[group[kpi + "__alert"], [kpi, kpi + "__zscore"]], width="stretch")
st.subheader("LLM performance reports")
report_dir = root / "reports"
evaluation = report_dir / "report_evaluation.json"
if evaluation.exists():
    st.json(json.loads(evaluation.read_text()))
reports = sorted(report_dir.glob("R[0-9][0-9][0-9].json")) if report_dir.exists() else []
if reports:
    selection = st.selectbox("Report", [p.stem for p in reports])
    record = json.loads((report_dir / (selection + ".json")).read_text(encoding="utf-8"))
    review_path = root / "report_review" / (selection + ".json")
    review = json.loads(review_path.read_text(encoding="utf-8")) if review_path.exists() else {}
    if record.get("audit", {}).get("publishable") and review.get("display_eligible"):
        st.caption(record.get("condition", ""))
        st.write(record["llm_report"]["summary"])
        st.dataframe(pd.DataFrame(record["llm_report"]["facts"]), width="stretch")
        st.caption("Structured checks and independent-model review passed. These automated checks do not replace expert review.")
    else:
        st.warning("Report withheld: automated validation/review failed or is pending.")
        st.json({k: record[k] for k in ("error", "audit") if k in record})
