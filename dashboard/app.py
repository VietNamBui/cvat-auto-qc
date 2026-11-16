"""QC Auto (Streamlit), served under CVAT at http://localhost:8080/qc/ and opened from the
"QC Auto" item injected into CVAT's top menu.

Dashboard of QC results. Rules and rule groups are managed on the QC Auto page
(service/static/qc-auto.html), which embeds this dashboard.

Run locally:  streamlit run dashboard/app.py --server.baseUrlPath qc
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dashboard import overview  # noqa: E402
from qc import storage  # noqa: E402

st.set_page_config(page_title="QC Auto", page_icon="✅", layout="wide")


con = storage.connect()
overview.render(con)
