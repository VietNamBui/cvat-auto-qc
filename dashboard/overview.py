"""Dashboard tab: QC results (KPIs, per job, per annotator, per rule, violations)."""

from __future__ import annotations

import os

import altair as alt
import pandas as pd
import streamlit as st

from dashboard import queries as q

CVAT = os.getenv("QC_PUBLIC_CVAT_URL", "http://localhost:8080").rstrip("/")
SEV_COLORS = alt.Scale(domain=["error", "warning"], range=["#d64545", "#e0a526"])
SHARE_ALERT = 0.3  # a rule hitting >= 30% of jobs suggests an unclear guideline or a wrong threshold



def job_url(task_id, job_id, frame=None) -> str | None:
    if task_id is None or job_id is None or pd.isna(task_id) or pd.isna(job_id):
        return None
    url = f"{CVAT}/tasks/{int(task_id)}/jobs/{int(job_id)}"
    return url + (f"?frame={int(frame)}" if frame is not None and not pd.isna(frame) else "")


ACTION_LABEL = {"rejected": "🔴 Bị trả lại", "validation": "🟢 Đạt → reviewer",
                "none": "🟢 Đạt (giữ completed)", None: "⚪ Chạy thử"}



def render(con) -> None:
    opts = q.options(con)

    # ---------------- filters (in page: the sidebar takes too much room inside CVAT) ----------------
    params = st.query_params
    job_param = params.get("job")
    job_filter = int(job_param) if job_param and job_param.isdigit() else None
    if job_filter is not None:
        info, clear = st.columns([5, 1])
        info.info(f"Đang xem riêng job #{job_filter}")
        if clear.button("Bỏ lọc job"):
            del st.query_params["job"]
            st.rerun()

    task_labels = {f"#{t[0]} {t[1] or ''}".strip(): t[0] for t in opts["tasks"]}
    fc = st.columns([2, 2, 2, 1.5, 2, 1])
    project = fc[0].selectbox("Project", ["Tất cả"] + opts["projects"])
    task = fc[1].selectbox("Task", ["Tất cả"] + list(task_labels))
    assignee = fc[2].selectbox("Annotator", ["Tất cả"] + opts["assignees"])
    since = fc[3].date_input("Từ ngày", value=None)
    latest_only = fc[4].toggle(
        "Chỉ lần QC mới nhất", value=True,
        help="Bật: trạng thái lỗi hiện tại của mỗi job. Tắt: cộng dồn mọi vòng nộp (lịch sử).",
    )
    if fc[5].button("🔄 Làm mới"):
        st.rerun()

    f = q.Filters(
        project=None if project == "Tất cả" else project,
        task_id=None if task == "Tất cả" else task_labels[task],
        assignee=None if assignee == "Tất cả" else assignee,
        job_id=job_filter,
        since=since.isoformat() if since else None,
        latest_only=latest_only,
    )

    # ---------------- header + KPIs ----------------
    st.subheader("Tổng hợp lỗi QC")
    st.caption(f"Dữ liệu từ các lần QC tự động. Bấm vào job hoặc frame để mở trong CVAT ({CVAT}).")

    k = q.kpis(con, f)
    if k.runs == 0:
        st.info("Chưa có lần QC nào khớp bộ lọc. Khi annotator chuyển job sang **completed**, kết quả QC sẽ hiện ở đây.")
        return  # not st.stop(): the other top-level tab must still render

    c = st.columns(6)
    c[0].metric("Job đã QC", k.jobs)
    c[1].metric("Job đạt (lần mới nhất)", k.passed_jobs)
    c[2].metric("Lượt QC", k.runs)
    c[3].metric("Tỉ lệ bị trả lại", f"{k.reject_rate:.0%}")
    c[4].metric("Error / Warning", f"{k.errors} / {k.warnings}")
    c[5].metric("Vòng nộp TB / job", f"{k.avg_rounds:.1f}")

    tab_overview, tab_jobs, tab_detail, tab_rules = st.tabs(["Tổng quan", "Theo job", "Chi tiết lỗi", "Thống kê theo luật"])

    # ---------------- overview ----------------
    with tab_overview:
        left, right = st.columns(2)
        rules_df = pd.DataFrame(q.by_rule(con, f))
        with left:
            st.subheader("Lỗi theo luật")
            if rules_df.empty:
                st.success("Không có vi phạm nào.")
            else:
                st.altair_chart(
                    alt.Chart(rules_df).mark_bar().encode(
                        x=alt.X("violations:Q", title="Số vi phạm"),
                        y=alt.Y("rule_id:N", sort="-x", title=None),
                        color=alt.Color("severity:N", scale=SEV_COLORS, title="Mức"),
                        tooltip=["rule_id", "severity", "violations", "jobs", "source"],
                    ),
                    width="stretch",
                )
        with right:
            st.subheader("Theo annotator")
            who = pd.DataFrame(q.by_assignee(con, f))
            if not who.empty:
                melted = who.melt(id_vars="assignee", value_vars=["errors", "warnings"],
                                  var_name="severity", value_name="n")
                melted["severity"] = melted["severity"].str.rstrip("s")
                st.altair_chart(
                    alt.Chart(melted).mark_bar().encode(
                        x=alt.X("n:Q", title="Số vi phạm"), y=alt.Y("assignee:N", title=None),
                        color=alt.Color("severity:N", scale=SEV_COLORS, title="Mức"),
                        tooltip=["assignee", "severity", "n"],
                    ),
                    width="stretch",
                )
                st.dataframe(
                    who.rename(columns={"assignee": "Annotator", "jobs": "Job", "runs": "Lượt QC", "errors": "Error",
                                        "warnings": "Warning", "rejected": "Bị trả lại", "max_round": "Vòng cao nhất"}),
                    hide_index=True, width="stretch",
                )

        days = pd.DataFrame(q.by_day(con, f))
        if len(days) > 1:
            st.subheader("Theo ngày (mọi vòng nộp)")
            st.altair_chart(
                alt.Chart(days.melt(id_vars="day", value_vars=["errors", "warnings", "rejected"]))
                .mark_line(point=True)
                .encode(x=alt.X("day:T", title=None), y=alt.Y("value:Q", title=None),
                        color=alt.Color("variable:N", title=None)),
                width="stretch",
            )

    # ---------------- per job ----------------
    with tab_jobs:
        jobs = pd.DataFrame(q.by_job(con, f))
        jobs["CVAT"] = [job_url(t, j) for t, j in zip(jobs["task_id"], jobs["job_id"])]
        jobs["Trạng thái"] = jobs["job_action"].map(lambda a: ACTION_LABEL.get(a, a))
        jobs["Dashboard"] = jobs["job_id"].map(lambda j: f"?job={j}")
        st.dataframe(
            jobs[["job_id", "CVAT", "Trạng thái", "task_name", "assignee", "rounds", "times_rejected",
                  "errors", "warnings", "frames", "objects", "time", "Dashboard"]],
            column_config={
                "job_id": st.column_config.NumberColumn("Job", format="%d"),
                "CVAT": st.column_config.LinkColumn("Mở trong CVAT", display_text="mở job"),
                "task_name": "Task", "assignee": "Annotator", "rounds": "Vòng nộp",
                "times_rejected": "Số lần bị trả", "errors": "Error", "warnings": "Warning",
                "frames": "Frame", "objects": "Object", "time": "QC lần cuối",
                "Dashboard": st.column_config.LinkColumn("Chi tiết", display_text="lọc job này"),
            },
            hide_index=True, width="stretch",
        )

    # ---------------- violation detail ----------------
    with tab_detail:
        a, b = st.columns([3, 1])
        pick_rules = a.multiselect("Luật", opts["rules"])
        pick_sev = b.multiselect("Mức", ["error", "warning"])
        det = pd.DataFrame(q.violations(con, f, pick_rules, pick_sev))
        if det.empty:
            st.success("Không có vi phạm nào khớp bộ lọc.")
        else:
            det["Mở frame"] = [job_url(t, j, fr) for t, j, fr in zip(det["task_id"], det["job_id"], det["frame"])]
            det["severity"] = det["severity"].map({"error": "🔴 error", "warning": "🟡 warning"})
            st.caption(f"{len(det)} vi phạm")
            st.dataframe(
                det[["job_id", "frame", "Mở frame", "severity", "rule_id", "label", "shape_uid", "points",
                     "message", "source", "assignee", "round", "time"]],
                column_config={
                    "job_id": st.column_config.NumberColumn("Job", format="%d"),
                    "frame": st.column_config.NumberColumn("Frame", format="%d"),
                    "Mở frame": st.column_config.LinkColumn("CVAT", display_text="mở"),
                    "severity": "Mức", "rule_id": "Luật", "label": "Label", "shape_uid": "Object",
                    "points": "Điểm", "message": "Mô tả", "source": "Nguồn (guideline)",
                    "assignee": "Annotator", "round": "Vòng", "time": "Thời điểm QC",
                },
                hide_index=True, width="stretch", height=520,
            )
            st.download_button("Tải CSV", det.to_csv(index=False).encode("utf-8-sig"), "qc_violations.csv", "text/csv")

    # ---------------- rules ----------------
    with tab_rules:
        if rules_df.empty:
            st.success("Không có vi phạm nào.")
        else:
            st.caption(
                f"Luật bị vi phạm ở ≥ {SHARE_ALERT:.0%} số job thường là dấu hiệu guideline viết chưa rõ "
                "hoặc ngưỡng chưa đúng, nên xem lại luật trước khi xem lại annotator."
            )
            view = rules_df.copy()
            view["Cảnh báo"] = view["job_share"].map(lambda s: "⚠️ xem lại luật/guideline" if s >= SHARE_ALERT else "")
            st.dataframe(
                view[["rule_id", "severity", "violations", "jobs", "job_share", "Cảnh báo", "source"]],
                column_config={
                    "rule_id": "Luật", "severity": "Mức", "violations": "Số vi phạm", "jobs": "Số job",
                    "job_share": st.column_config.ProgressColumn("% job bị ảnh hưởng", format="%.0f%%",
                                                                 min_value=0, max_value=1),
                    "source": "Nguồn (guideline)",
                },
                hide_index=True, width="stretch",
            )
