import os
import numpy as np
import pandas as pd
import streamlit as st

# =============================================================================
# PAGE CONFIGURATION
# =============================================================================
st.set_page_config(
    page_title="Public Service Appointments — Interactive Presentation",
    page_icon=":material/analytics:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =============================================================================
# DATA LOADING (CACHED)
# =============================================================================
@st.cache_data(show_spinner="Loading cleaned appointments dataset (419,990 rows)...")
def load_data() -> pd.DataFrame:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    gz_path = os.path.join(base_dir, "data", "cleaned_appointments.csv.gz")
    csv_path = os.path.join(base_dir, "data", "cleaned_appointments.csv")
    path = gz_path if os.path.exists(gz_path) else csv_path

    usecols = [
        "appointment_id",
        "appointment_type",
        "branch",
        "lead_time_days",
        "day_of_week",
        "reminder_sent",
        "cancellation_status",
        "attendance_outcome",
        "scheduled_year",
        "scheduled_month",
        "scheduled_month_name",
        "scheduled_quarter",
        "is_weekend",
        "scheduled_hour",
        "time_period",
        "lead_time_bucket",
        "client_total_bookings",
        "is_repeat_client",
        "reminder_sent_flag",
        "is_cancelled",
        "is_no_show",
        "is_attended",
    ]
    return pd.read_csv(path, usecols=usecols)


df_raw = load_data()

# =============================================================================
# SESSION STATE & SLIDE DEFINITIONS
# =============================================================================
SLIDES = [
    "Overview",
    "Branches & services",
    "Time & intraday",
    "Drivers & clients",
    "Impact scorecard",
    "Action simulator",
]

SLIDE_ICONS = {
    "Overview": ":material/dashboard:",
    "Branches & services": ":material/apartment:",
    "Time & intraday": ":material/schedule:",
    "Drivers & clients": ":material/notifications_active:",
    "Impact scorecard": ":material/compare_arrows:",
    "Action simulator": ":material/rocket_launch:",
}

if "slide" not in st.session_state:
    st.session_state.slide = SLIDES[0]

# =============================================================================
# SIDEBAR: PRESENTATION CONTROLS & INTERACTIVE FILTERS
# =============================================================================
with st.sidebar:
    st.markdown("## :material/analytics: DEPI Final Project")
    st.caption("Public service appointments analysis (2023–2024)")
    st.divider()

    st.markdown("#### :material/tune: Live filters")
    st.caption("Change any filter to animate all charts in real time.")

    years = sorted(df_raw["scheduled_year"].dropna().unique().tolist())
    sel_years = st.pills(
        "Year",
        options=years,
        default=years,
        selection_mode="multi",
        key="filter_years",
    )

    branches = sorted(df_raw["branch"].dropna().unique().tolist())
    sel_branches = st.pills(
        "Branch",
        options=branches,
        default=branches,
        selection_mode="multi",
        key="filter_branches",
    )

    sel_reminder = st.pills(
        "Reminder sent",
        options=["Yes", "No"],
        default=["Yes", "No"],
        selection_mode="multi",
        key="filter_reminder",
    )

    services = sorted(df_raw["appointment_type"].dropna().unique().tolist())
    sel_services = st.multiselect(
        "Service types",
        options=services,
        default=services,
        key="filter_services",
    )

    def reset_filters():
        st.session_state.filter_years = years
        st.session_state.filter_branches = branches
        st.session_state.filter_reminder = ["Yes", "No"]
        st.session_state.filter_services = services

    st.button(":material/restart_alt: Reset all filters", on_click=reset_filters, width="stretch")

    st.divider()
    st.caption(
        "**Unified denominator (Section 3):**\n"
        "- No-Show Rate = No-Show / All Appointments\n"
        "- Cancel Rate = Cancelled / All Appointments"
    )

# Filter dataset
if not sel_years or not sel_branches or not sel_reminder or not sel_services:
    st.warning(
        "Select at least one option in each sidebar filter to display the charts.",
        title="No active filter selection",
    )
    st.stop()

df = df_raw[
    df_raw["scheduled_year"].isin(sel_years)
    & df_raw["branch"].isin(sel_branches)
    & df_raw["reminder_sent"].isin(sel_reminder)
    & df_raw["appointment_type"].isin(sel_services)
]

if df.empty:
    st.warning("No appointments match the current filter combination.", title="Empty selection")
    st.stop()

# Shared KPIs
TOTAL = len(df)
ATT_RATE = float(df["is_attended"].mean() * 100)
NS_RATE = float(df["is_no_show"].mean() * 100)
CANC_RATE = float(df["is_cancelled"].mean() * 100)
ATT_CNT = int(df["is_attended"].sum())
NS_CNT = int(df["is_no_show"].sum())
CANC_CNT = int(df["is_cancelled"].sum())

# =============================================================================
# TOP PRESENTATION HEADER & SLIDE BAR
# =============================================================================
header_left, header_right = st.columns([3, 1], vertical_alignment="center")
with header_left:
    st.markdown("# Public service appointments analytics")
    st.caption("Interactive executive presentation — 419,990 cleaned appointments across 4 branches and 8 services")
with header_right:
    with st.container(horizontal=True, horizontal_alignment="right"):
        st.badge(f"{TOTAL:,} active records", icon=":material/database:", color="blue")
        st.badge(f"{NS_RATE:.2f}% No-Show", icon=":material/warning:", color="red")

st.segmented_control(
    "Presentation slides",
    options=SLIDES,
    format_func=lambda s: f"{SLIDE_ICONS[s]} {s}",
    key="slide",
    label_visibility="collapsed",
    width="stretch",
)
active_slide = st.session_state.slide or SLIDES[0]

st.divider()

# Shared animation defaults for all ECharts charts
ANIM = {
    "animation": True,
    "animationDuration": 850,
    "animationEasing": "cubicOut",
    "animationDurationUpdate": 550,
    "animationEasingUpdate": "cubicInOut",
}

# =============================================================================
# SLIDE 1: EXECUTIVE OVERVIEW
# =============================================================================
if active_slide == SLIDES[0]:
    # Monthly sparklines for KPI cards
    spark = (
        df.groupby(["scheduled_year", "scheduled_month"], as_index=False)
        .agg(
            vol=("appointment_id", "count"),
            att=("is_attended", "mean"),
            ns=("is_no_show", "mean"),
            canc=("is_cancelled", "mean"),
        )
        .sort_values(["scheduled_year", "scheduled_month"])
    )

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.metric(
            "Total appointments",
            f"{TOTAL:,}",
            delta=f"{len(sel_branches)} branches active",
            delta_color="off",
            chart_data=spark["vol"].tolist(),
            chart_type="area",
            border=True,
        )
    with k2:
        st.metric(
            "Attended rate",
            f"{ATT_RATE:.2f}%",
            delta=f"{ATT_CNT:,} completed",
            delta_color="normal",
            chart_data=(spark["att"] * 100).round(2).tolist(),
            chart_type="line",
            border=True,
        )
    with k3:
        st.metric(
            "No-Show rate",
            f"{NS_RATE:.2f}%",
            delta=f"{NS_CNT:,} missed slots",
            delta_color="inverse",
            chart_data=(spark["ns"] * 100).round(2).tolist(),
            chart_type="area",
            border=True,
        )
    with k4:
        st.metric(
            "Cancellation rate",
            f"{CANC_RATE:.2f}%",
            delta=f"{CANC_CNT:,} cancelled",
            delta_color="off",
            chart_data=(spark["canc"] * 100).round(2).tolist(),
            chart_type="line",
            border=True,
        )

    c_left, c_right = st.columns([1.35, 1])

    with c_left:
        with st.container(border=True):
            st.subheader("Attendance outcome distribution")
            outcome_df = (
                df["attendance_outcome"]
                .value_counts()
                .rename_axis("Outcome")
                .reset_index(name="Count")
            )
            outcome_df["Share"] = (outcome_df["Count"] / TOTAL * 100).round(2)

            st.echarts_chart(
                {
                    **ANIM,
                    "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                    "grid": {"left": 50, "right": 24, "top": 28, "bottom": 36},
                    "dataset": {"source": outcome_df},
                    "xAxis": {"type": "category"},
                    "yAxis": {"type": "value", "name": "% of all", "max": round(outcome_df["Share"].max() + 10, 0)},
                    "series": [
                        {
                            "type": "bar",
                            "name": "Share (%)",
                            "barMaxWidth": 56,
                            "encode": {"x": "Outcome", "y": "Share", "tooltip": ["Count", "Share"]},
                            "label": {"show": True, "position": "top", "formatter": "{@Share}%"},
                            "emphasis": {"focus": "series"},
                        }
                    ],
                },
                height=360,
                key="overview_outcomes",
                alt="Attendance outcome shares showing Attended at 72.19 percent and No-Show at 15.30 percent",
            )

    with c_right:
        with st.container(border=True):
            st.subheader("Cancellation source breakdown")
            canc_only = (
                df[df["is_cancelled"] == 1]["cancellation_status"]
                .value_counts()
                .rename_axis("Source")
                .reset_index(name="Count")
            )
            st.echarts_chart(
                {
                    **ANIM,
                    "tooltip": {"trigger": "item", "formatter": "{b}: {c} ({d}%)"},
                    "legend": {"bottom": 0},
                    "dataset": {"source": canc_only},
                    "series": [
                        {
                            "type": "pie",
                            "radius": ["48%", "74%"],
                            "center": ["50%", "46%"],
                            "padAngle": 4,
                            "itemStyle": {"borderRadius": 8},
                            "encode": {"itemName": "Source", "value": "Count"},
                            "label": {"show": True, "formatter": "{d}%"},
                            "emphasis": {
                                "scale": True,
                                "scaleSize": 8,
                                "label": {"show": True, "fontSize": 16, "fontWeight": "bold"},
                            },
                        }
                    ],
                },
                height=360,
                key="overview_cancel_donut",
                alt="Client cancellations account for 79.46 percent of all cancelled appointments",
            )

    # Animated Sankey Flow: Branch -> Service Type -> Attendance Outcome
    with st.container(border=True):
        st.subheader("Appointment journey flow: Branch → Service → Outcome")
        st.caption("Hover over any branch, service, or outcome to illuminate its full flow across all active appointments.")

        b_to_s = (
            df.groupby(["branch", "appointment_type"], as_index=False)["appointment_id"]
            .count()
            .rename(columns={"branch": "source", "appointment_type": "target", "appointment_id": "value"})
        )
        s_to_o = (
            df.groupby(["appointment_type", "attendance_outcome"], as_index=False)["appointment_id"]
            .count()
            .rename(columns={"appointment_type": "source", "attendance_outcome": "target", "appointment_id": "value"})
        )
        links_df = pd.concat([b_to_s, s_to_o], ignore_index=True)
        links_df = links_df[links_df["value"] > 0]

        outcome_colors = {
            "Attended": "#10B981",
            "No-Show": "#EF4444",
            "Cancelled": "#F59E0B",
            "Rescheduled": "#0EA5E9",
            "Unknown": "#64748B",
        }
        node_names = pd.unique(pd.concat([links_df["source"], links_df["target"]], ignore_index=True)).tolist()
        sankey_nodes = [
            {"name": str(n), **({"itemStyle": {"color": outcome_colors[n]}} if n in outcome_colors else {})}
            for n in node_names
        ]
        sankey_links = [
            {"source": str(r.source), "target": str(r.target), "value": int(r.value)}
            for r in links_df.itertuples(index=False)
        ]

        st.echarts_chart(
            {
                **ANIM,
                "tooltip": {"trigger": "item", "triggerOn": "mousemove"},
                "series": [
                    {
                        "type": "sankey",
                        "left": 16,
                        "right": 120,
                        "top": 12,
                        "bottom": 12,
                        "nodeWidth": 18,
                        "nodeGap": 12,
                        "draggable": True,
                        "emphasis": {"focus": "adjacency"},
                        "lineStyle": {"color": "gradient", "curveness": 0.5, "opacity": 0.42},
                        "label": {"fontSize": 12, "fontWeight": 500},
                        "data": sankey_nodes,
                        "links": sankey_links,
                    }
                ],
            },
            height=430,
            key="overview_sankey_flow",
            alt="Sankey flow diagram showing appointment volumes flowing from the four branches through eight service types to final attendance outcomes",
        )

    st.info(
        f"Nearly **1 in 4 appointments ({NS_RATE + CANC_RATE:.2f}%)** goes unfulfilled (**{NS_CNT + CANC_CNT:,}** lost slots). "
        f"**No-Shows ({NS_RATE:.2f}%)** are almost **2x larger** than Cancellations ({CANC_RATE:.2f}%), making No-Show reduction "
        f"the #1 operational lever. Among cancellations, **~79.5%** are initiated by clients — pointing directly to self-service rescheduling.",
        icon=":material/lightbulb:",
        title="Executive takeaway",
    )

# =============================================================================
# SLIDE 2: BRANCHES & SERVICE TYPES (WITH CLICK-TO-DRILLDOWN!)
# =============================================================================
elif active_slide == SLIDES[1]:
    branch_df = (
        df.groupby("branch", as_index=False)
        .agg(
            Total=("appointment_id", "count"),
            NoShow=("is_no_show", "mean"),
            Cancel=("is_cancelled", "mean"),
        )
        .sort_values("Total", ascending=False)
        .reset_index(drop=True)
    )
    branch_df["NoShow"] = (branch_df["NoShow"] * 100).round(2)
    branch_df["Cancel"] = (branch_df["Cancel"] * 100).round(2)

    svc_df = (
        df.groupby("appointment_type", as_index=False)
        .agg(
            Total=("appointment_id", "count"),
            NoShow=("is_no_show", "mean"),
            Cancel=("is_cancelled", "mean"),
            Attended=("is_attended", "mean"),
        )
        .sort_values("NoShow", ascending=True)
        .reset_index(drop=True)
    )
    svc_df["NoShow"] = (svc_df["NoShow"] * 100).round(2)
    svc_df["Cancel"] = (svc_df["Cancel"] * 100).round(2)
    svc_df["Attended"] = (svc_df["Attended"] * 100).round(2)

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.subheader("Branch volume vs. rates")
            st.echarts_chart(
                {
                    **ANIM,
                    "tooltip": {"trigger": "axis", "axisPointer": {"type": "cross"}},
                    "legend": {"top": 0},
                    "grid": {"left": 58, "right": 50, "top": 42, "bottom": 30},
                    "dataset": {"source": branch_df},
                    "xAxis": {"type": "category"},
                    "yAxis": [
                        {"type": "value", "name": "Volume"},
                        {"type": "value", "name": "Rate (%)", "min": 0, "max": 25},
                    ],
                    "series": [
                        {
                            "type": "bar",
                            "name": "Total appointments",
                            "yAxisIndex": 0,
                            "barMaxWidth": 42,
                            "encode": {"x": "branch", "y": "Total"},
                        },
                        {
                            "type": "line",
                            "name": "No-Show %",
                            "yAxisIndex": 1,
                            "smooth": True,
                            "symbolSize": 9,
                            "lineStyle": {"width": 3},
                            "encode": {"x": "branch", "y": "NoShow"},
                        },
                        {
                            "type": "line",
                            "name": "Cancel %",
                            "yAxisIndex": 1,
                            "smooth": True,
                            "symbolSize": 8,
                            "lineStyle": {"width": 2.5, "type": "dashed"},
                            "encode": {"x": "branch", "y": "Cancel"},
                        },
                    ],
                },
                height=340,
                key="branch_dual_axis",
                alt="Branch volumes led by Central Office while No-Show and Cancel rates remain flat across all four branches",
            )

    with c2:
        with st.container(border=True):
            st.subheader("Service type No-Show risk (click a bar to drill down)")
            svc_event = st.echarts_chart(
                {
                    **ANIM,
                    "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                    "grid": {"left": 150, "right": 48, "top": 20, "bottom": 28},
                    "dataset": {"source": svc_df},
                    "xAxis": {"type": "value", "name": "%", "max": round(svc_df["NoShow"].max() + 5, 0)},
                    "yAxis": {"type": "category"},
                    "series": [
                        {
                            "type": "bar",
                            "name": "No-Show %",
                            "selectedMode": "single",
                            "encode": {"x": "NoShow", "y": "appointment_type", "tooltip": ["NoShow", "Cancel", "Total"]},
                            "label": {"show": True, "position": "right", "formatter": "{@NoShow}%"},
                            "markLine": {
                                "silent": True,
                                "data": [{"xAxis": round(NS_RATE, 2), "name": "Avg"}],
                                "label": {"formatter": f"Avg {NS_RATE:.1f}%"},
                            },
                        }
                    ],
                },
                height=340,
                on_select="rerun",
                key="service_bar_select",
                alt="No-Show rate by service type showing a 3x spread from Property Registration to Tax Consultation",
            )

    # Interactive Drill-Down Card when a Service Bar is clicked!
    selected_svc = None
    if svc_event and svc_event.selection and svc_event.selection.selected:
        idxs = svc_event.selection.selected[0].get("data_indices", [])
        if idxs:
            selected_svc = svc_df.iloc[idxs[0]]["appointment_type"]

    if selected_svc:
        sub = df[df["appointment_type"] == selected_svc]
        with st.container(border=True):
            st.markdown(f"#### :material/search: Live drill-down: **{selected_svc}**")
            d1, d2, d3, d4 = st.columns(4)
            d1.metric("Appointments", f"{len(sub):,}", border=True)
            d2.metric("Attended rate", f"{sub['is_attended'].mean()*100:.2f}%", border=True)
            d3.metric("No-Show rate", f"{sub['is_no_show'].mean()*100:.2f}%", border=True)
            d4.metric("Cancellation rate", f"{sub['is_cancelled'].mean()*100:.2f}%", border=True)

    # Interactive Branch x Service Heatmap
    with st.container(border=True):
        st.subheader("Interactive heatmap: Service type × Branch (No-Show %)")
        svc_order = svc_df.sort_values("NoShow", ascending=True)["appointment_type"].tolist()
        br_order = branch_df["branch"].tolist()
        piv = (
            df.pivot_table(index="appointment_type", columns="branch", values="is_no_show", aggfunc="mean")
            .mul(100)
            .round(2)
            .reindex(index=svc_order, columns=br_order)
        )
        heat_data = [
            [x_i, y_i, float(piv.iloc[y_i, x_i])]
            for y_i in range(len(svc_order))
            for x_i in range(len(br_order))
            if pd.notna(piv.iloc[y_i, x_i])
        ]
        vmin = float(np.nanmin(piv.values)) if len(heat_data) else 0.0
        vmax = float(np.nanmax(piv.values)) if len(heat_data) else 30.0

        st.echarts_chart(
            {
                **ANIM,
                "tooltip": {"position": "top", "formatter": "{b}: {c}%"},
                "grid": {"left": 155, "right": 80, "top": 20, "bottom": 40},
                "xAxis": {"type": "category", "data": br_order, "splitArea": {"show": True}},
                "yAxis": {"type": "category", "data": svc_order, "splitArea": {"show": True}},
                "visualMap": {
                    "min": round(vmin, 1),
                    "max": round(vmax, 1),
                    "calculable": True,
                    "orient": "vertical",
                    "right": 8,
                    "top": "center",
                    "inRange": {"color": ["#FEF9C3", "#FDE047", "#FB923C", "#EF4444", "#991B1B"]},
                },
                "series": [
                    {
                        "name": "No-Show %",
                        "type": "heatmap",
                        "data": heat_data,
                        "label": {"show": True, "formatter": "{@[2]}%"},
                        "emphasis": {"itemStyle": {"shadowBlur": 12, "shadowColor": "rgba(0,0,0,0.35)"}},
                    }
                ],
            },
            height=360,
            key="branch_service_heatmap",
            alt="Heatmap showing strong horizontal striping by service type and minimal variation across branches",
        )

    st.info(
        "**Service Type creates a 3x spread** (**Tax Consultation 24.80%** vs. **Property Registration 8.15%**), while all 4 branches "
        "stay flat at **~15.1%–15.4%**. Click any bar above to inspect a service live, or drag the heatmap color slider on the right to isolate hotspots.",
        icon=":material/lightbulb:",
        title="Key finding",
    )

# =============================================================================
# SLIDE 3: TIME & INTRADAY PATTERNS
# =============================================================================
elif active_slide == SLIDES[2]:
    month_order = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    monthly_wide = (
        df.groupby(["scheduled_month", "scheduled_month_name", "scheduled_year"])["is_no_show"]
        .mean()
        .mul(100)
        .round(2)
        .unstack("scheduled_year")
        .reset_index()
        .sort_values("scheduled_month")
    )
    year_cols = [str(c) for c in monthly_wide.columns if c not in ["scheduled_month", "scheduled_month_name"]]
    monthly_wide.columns = ["scheduled_month", "Month"] + year_cols
    monthly_plot = monthly_wide[["Month"] + year_cols]

    day_order = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]
    dow = (
        df.groupby("day_of_week", as_index=False)
        .agg(NoShow=("is_no_show", "mean"), Total=("appointment_id", "count"))
    )
    dow["NoShow"] = (dow["NoShow"] * 100).round(2)
    dow["day_of_week"] = pd.Categorical(dow["day_of_week"], categories=day_order, ordered=True)
    dow = dow.sort_values("day_of_week").reset_index(drop=True)

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.subheader("Monthly No-Show stability (interactive zoom)")
            st.echarts_chart(
                {
                    **ANIM,
                    "tooltip": {"trigger": "axis"},
                    "legend": {"top": 0},
                    "grid": {"left": 48, "right": 24, "top": 40, "bottom": 62},
                    "dataZoom": [{"type": "slider", "height": 18, "bottom": 8}],
                    "dataset": {"source": monthly_plot},
                    "xAxis": {"type": "category"},
                    "yAxis": {"type": "value", "name": "%", "min": 10, "max": 22},
                    "series": [
                        {
                            "type": "line",
                            "name": yr,
                            "smooth": True,
                            "symbolSize": 8,
                            "lineStyle": {"width": 3},
                            "encode": {"x": "Month", "y": yr},
                        }
                        for yr in year_cols
                    ],
                },
                height=350,
                key="monthly_zoom_line",
                alt="Monthly No-Show rates remain flat between 14.9 and 16.0 percent across 2023 and 2024",
            )

    with c2:
        with st.container(border=True):
            st.subheader("Day of week (Monday outlier)")
            st.echarts_chart(
                {
                    **ANIM,
                    "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                    "grid": {"left": 48, "right": 24, "top": 28, "bottom": 32},
                    "dataset": {"source": dow},
                    "xAxis": {"type": "category"},
                    "yAxis": {"type": "value", "name": "%", "max": round(dow["NoShow"].max() + 3.5, 0)},
                    "series": [
                        {
                            "type": "bar",
                            "name": "No-Show %",
                            "barMaxWidth": 42,
                            "encode": {"x": "day_of_week", "y": "NoShow", "tooltip": ["NoShow", "Total"]},
                            "label": {"show": True, "position": "top", "formatter": "{@NoShow}%"},
                            "markLine": {
                                "silent": True,
                                "data": [{"yAxis": round(NS_RATE, 2)}],
                                "label": {"formatter": f"Avg {NS_RATE:.1f}%"},
                            },
                        }
                    ],
                },
                height=350,
                key="dow_bar",
                alt="Monday stands out at 17.77 percent No-Show while all other six days sit near 14.9 percent",
            )

    c3, c4 = st.columns([1, 1.15])
    with c3:
        with st.container(border=True):
            st.subheader("Hourly U-shaped No-Show curve")
            hourly = (
                df.dropna(subset=["scheduled_hour"])
                .groupby("scheduled_hour", as_index=False)
                .agg(NoShow=("is_no_show", "mean"), Total=("appointment_id", "count"))
                .sort_values("scheduled_hour")
            )
            hourly["NoShow"] = (hourly["NoShow"] * 100).round(2)
            hourly["Hour"] = hourly["scheduled_hour"].astype(int).map(lambda h: f"{h:02d}:00")

            st.echarts_chart(
                {
                    **ANIM,
                    "tooltip": {"trigger": "axis"},
                    "grid": {"left": 48, "right": 24, "top": 28, "bottom": 34},
                    "dataset": {"source": hourly[["Hour", "NoShow", "Total"]]},
                    "xAxis": {"type": "category"},
                    "yAxis": {"type": "value", "name": "%", "min": 11, "max": round(hourly["NoShow"].max() + 2.5, 0)},
                    "series": [
                        {
                            "type": "line",
                            "name": "No-Show %",
                            "smooth": 0.3,
                            "symbolSize": 10,
                            "lineStyle": {"width": 3.5},
                            "areaStyle": {"opacity": 0.16},
                            "encode": {"x": "Hour", "y": "NoShow", "tooltip": ["NoShow", "Total"]},
                            "label": {"show": True, "position": "top", "formatter": "{@NoShow}%"},
                            "markLine": {
                                "silent": True,
                                "data": [{"yAxis": round(NS_RATE, 2)}],
                                "label": {"formatter": f"Avg {NS_RATE:.1f}%"},
                            },
                        }
                    ],
                },
                height=360,
                key="hourly_u_curve",
                alt="Hourly No-Show rate forms a U-shape peaking at 08:00 (18.73%) and 16:00 (18.26%)",
            )

    with c4:
        with st.container(border=True):
            st.subheader("High-risk windows: Day × Time period")
            period_order = [
                "Early Morning (08:00-08:45)",
                "Morning Peak (09:00-11:45)",
                "Lunch Dip (12:00-12:45)",
                "Afternoon (13:00-15:45)",
                "Closing (16:00-16:45)",
            ]
            short_periods = ["08:00 Early", "09–11 Peak", "12:00 Lunch", "13–15 Aft.", "16:00 Close"]
            df_known = df[df["time_period"].isin(period_order)]
            piv_t = (
                df_known.pivot_table(index="day_of_week", columns="time_period", values="is_no_show", aggfunc="mean")
                .mul(100)
                .round(2)
                .reindex(index=day_order[::-1], columns=period_order)
            )
            t_data = [
                [x_i, y_i, float(piv_t.iloc[y_i, x_i])]
                for y_i in range(len(day_order))
                for x_i in range(len(period_order))
                if pd.notna(piv_t.iloc[y_i, x_i])
            ]
            tvmin = float(np.nanmin(piv_t.values)) if len(t_data) else 12.0
            tvmax = float(np.nanmax(piv_t.values)) if len(t_data) else 22.0

            st.echarts_chart(
                {
                    **ANIM,
                    "tooltip": {"position": "top", "formatter": "{b}: {c}%"},
                    "grid": {"left": 90, "right": 72, "top": 20, "bottom": 36},
                    "xAxis": {"type": "category", "data": short_periods, "splitArea": {"show": True}},
                    "yAxis": {"type": "category", "data": day_order[::-1], "splitArea": {"show": True}},
                    "visualMap": {
                        "min": round(tvmin, 1),
                        "max": round(tvmax, 1),
                        "calculable": True,
                        "orient": "vertical",
                        "right": 6,
                        "top": "center",
                        "inRange": {"color": ["#FEF9C3", "#FDE047", "#FB923C", "#EF4444", "#991B1B"]},
                    },
                    "series": [
                        {
                            "name": "No-Show %",
                            "type": "heatmap",
                            "data": t_data,
                            "label": {"show": True, "formatter": "{@[2]}%"},
                            "emphasis": {"itemStyle": {"shadowBlur": 12, "shadowColor": "rgba(0,0,0,0.35)"}},
                        }
                    ],
                },
                height=360,
                key="day_period_heatmap",
                alt="Monday Early Morning (21.66%) and Monday Closing (20.52%) are the highest-risk time windows",
            )

    st.info(
        "**Zero seasonality** across 2023–2024, but a sharp **Monday (+2.5 pp)** and **Edge-Hour (08:00 & 16:00)** risk spike. "
        "Targeting just **20% of daily slots** (opening + closing hours) addresses **24.2% of all No-Shows**.",
        icon=":material/lightbulb:",
        title="Key finding",
    )

# =============================================================================
# SLIDE 4: NO-SHOW DRIVERS & CLIENT BEHAVIOR
# =============================================================================
elif active_slide == SLIDES[3]:
    lt_order = ["Same-day (0)", "Short (1-7)", "Medium (8-14)", "Long (15-30)", "Very Long (31-90)"]

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.subheader("Reminder effectiveness")
            rem_df = (
                df.groupby("reminder_sent", as_index=False)
                .agg(NoShow=("is_no_show", "mean"), Attended=("is_attended", "mean"), Total=("appointment_id", "count"))
            )
            rem_df["NoShow"] = (rem_df["NoShow"] * 100).round(2)
            rem_df["Attended"] = (rem_df["Attended"] * 100).round(2)

            st.echarts_chart(
                {
                    **ANIM,
                    "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                    "legend": {"top": 0},
                    "grid": {"left": 48, "right": 24, "top": 40, "bottom": 30},
                    "dataset": {"source": rem_df},
                    "xAxis": {"type": "category"},
                    "yAxis": {"type": "value", "name": "%"},
                    "series": [
                        {
                            "type": "bar",
                            "name": "Attended %",
                            "barMaxWidth": 46,
                            "encode": {"x": "reminder_sent", "y": "Attended"},
                            "label": {"show": True, "position": "top", "formatter": "{@Attended}%"},
                        },
                        {
                            "type": "bar",
                            "name": "No-Show %",
                            "barMaxWidth": 46,
                            "encode": {"x": "reminder_sent", "y": "NoShow"},
                            "label": {"show": True, "position": "top", "formatter": "{@NoShow}%"},
                        },
                    ],
                },
                height=340,
                key="reminder_bar",
                alt="Reminders lower No-Show from 17.88 percent to 13.72 percent and raise Attendance to 73.71 percent",
            )

    with c2:
        with st.container(border=True):
            st.subheader("Lead time escalates No-Shows & cancellations")
            lt_df = (
                df.groupby("lead_time_bucket", as_index=False)
                .agg(NoShow=("is_no_show", "mean"), Cancel=("is_cancelled", "mean"))
            )
            lt_df["NoShow"] = (lt_df["NoShow"] * 100).round(2)
            lt_df["Cancel"] = (lt_df["Cancel"] * 100).round(2)
            lt_df["lead_time_bucket"] = pd.Categorical(lt_df["lead_time_bucket"], categories=lt_order, ordered=True)
            lt_df = lt_df.sort_values("lead_time_bucket").reset_index(drop=True)

            st.echarts_chart(
                {
                    **ANIM,
                    "tooltip": {"trigger": "axis"},
                    "legend": {"top": 0},
                    "grid": {"left": 48, "right": 24, "top": 40, "bottom": 34},
                    "dataset": {"source": lt_df},
                    "xAxis": {"type": "category"},
                    "yAxis": {"type": "value", "name": "%", "max": round(lt_df["NoShow"].max() + 5, 0)},
                    "series": [
                        {
                            "type": "line",
                            "name": "No-Show %",
                            "smooth": True,
                            "symbolSize": 9,
                            "lineStyle": {"width": 3},
                            "areaStyle": {"opacity": 0.14},
                            "encode": {"x": "lead_time_bucket", "y": "NoShow"},
                            "label": {"show": True, "position": "top", "formatter": "{@NoShow}%"},
                        },
                        {
                            "type": "line",
                            "name": "Cancel %",
                            "smooth": True,
                            "symbolSize": 8,
                            "lineStyle": {"width": 2.5},
                            "encode": {"x": "lead_time_bucket", "y": "Cancel"},
                            "label": {"show": True, "position": "bottom", "formatter": "{@Cancel}%"},
                        },
                    ],
                },
                height=340,
                key="lead_time_line",
                alt="Both No-Show and Cancellation rates climb steadily with longer booking lead times",
            )

    c3, c4 = st.columns([1.25, 1])
    with c3:
        with st.container(border=True):
            st.subheader("Reminder × Lead time interaction")
            inter_wide = (
                df.groupby(["lead_time_bucket", "reminder_sent"])["is_no_show"]
                .mean()
                .mul(100)
                .round(2)
                .unstack("reminder_sent")
                .reindex(lt_order)
                .reset_index()
            )
            rem_cols = [c for c in ["No", "Yes"] if c in inter_wide.columns]

            st.echarts_chart(
                {
                    **ANIM,
                    "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                    "legend": {"top": 0},
                    "grid": {"left": 48, "right": 20, "top": 40, "bottom": 34},
                    "dataset": {"source": inter_wide[["lead_time_bucket"] + rem_cols]},
                    "xAxis": {"type": "category"},
                    "yAxis": {"type": "value", "name": "No-Show %", "max": 28},
                    "series": [
                        {
                            "type": "bar",
                            "name": f"Reminder: {rc}",
                            "encode": {"x": "lead_time_bucket", "y": rc},
                            "label": {"show": True, "position": "top", "formatter": f"{{@{rc}}}%"},
                        }
                        for rc in rem_cols
                    ],
                },
                height=350,
                key="rem_lt_interaction",
                alt="Reminders cut No-Show by roughly 4 to 5 percentage points across every lead time bucket",
            )

    with c4:
        with st.container(border=True):
            st.subheader("First-time vs. repeat clients")
            rep_df = (
                df.groupby("is_repeat_client", as_index=False)
                .agg(NoShow=("is_no_show", "mean"), Attended=("is_attended", "mean"), Total=("appointment_id", "count"))
            )
            rep_df["Client"] = rep_df["is_repeat_client"].map({0: "First-time", 1: "Repeat"})
            rep_df["NoShow"] = (rep_df["NoShow"] * 100).round(2)
            rep_df["Attended"] = (rep_df["Attended"] * 100).round(2)

            st.echarts_chart(
                {
                    **ANIM,
                    "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                    "grid": {"left": 48, "right": 20, "top": 28, "bottom": 30},
                    "dataset": {"source": rep_df[["Client", "NoShow", "Attended", "Total"]]},
                    "xAxis": {"type": "category"},
                    "yAxis": {"type": "value", "name": "No-Show %", "max": 22},
                    "series": [
                        {
                            "type": "bar",
                            "name": "No-Show %",
                            "barMaxWidth": 64,
                            "encode": {"x": "Client", "y": "NoShow", "tooltip": ["NoShow", "Attended", "Total"]},
                            "label": {"show": True, "position": "top", "formatter": "{@NoShow}%"},
                        }
                    ],
                },
                height=350,
                key="repeat_client_bar",
                alt="First-time and repeat clients have virtually identical No-Show rates around 15.3 percent",
            )

    st.info(
        "Reminders lower No-Show by **~4.16 pp** across every lead-time tier, yet **38% of appointments** still receive no reminder. "
        "Long lead times (>30 days) push combined No-Show + Cancellation losses to **32.15%**, while repeat client status has **zero protective effect**.",
        icon=":material/lightbulb:",
        title="Key finding",
    )

# =============================================================================
# SLIDE 5: DRIVERS VS. NON-DRIVERS SCORECARD
# =============================================================================
elif active_slide == SLIDES[4]:
    def calc_spread(col: str) -> float:
        rates = df.groupby(col)["is_no_show"].mean() * 100
        return round(float(rates.max() - rates.min()), 2) if len(rates) > 1 else 0.0

    spreads = pd.DataFrame(
        [
            {"Factor": "Service type", "Spread": calc_spread("appointment_type")},
            {"Factor": "Booking lead time", "Spread": calc_spread("lead_time_bucket")},
            {"Factor": "Scheduled hour (08:00 / 16:00)", "Spread": calc_spread("scheduled_hour")},
            {"Factor": "Reminder sent", "Spread": calc_spread("reminder_sent")},
            {"Factor": "Day of week (Monday)", "Spread": calc_spread("day_of_week")},
            {"Factor": "Month / seasonality", "Spread": calc_spread("scheduled_month")},
            {"Factor": "Weekend vs. weekday", "Spread": calc_spread("is_weekend")},
            {"Factor": "Branch location", "Spread": calc_spread("branch")},
            {"Factor": "Repeat vs. first-time client", "Spread": calc_spread("is_repeat_client")},
        ]
    ).sort_values("Spread", ascending=True).reset_index(drop=True)

    with st.container(border=True):
        st.subheader("No-Show rate spread (max − min in percentage points) by factor")
        st.echarts_chart(
            {
                **ANIM,
                "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                "grid": {"left": 210, "right": 56, "top": 20, "bottom": 32},
                "dataset": {"source": spreads},
                "xAxis": {"type": "value", "name": "Spread (pp)", "max": round(spreads["Spread"].max() + 3, 0)},
                "yAxis": {"type": "category"},
                "series": [
                    {
                        "type": "bar",
                        "name": "No-Show spread (pp)",
                        "encode": {"x": "Spread", "y": "Factor"},
                        "label": {"show": True, "position": "right", "formatter": "{@Spread} pp"},
                    }
                ],
            },
            height=380,
            key="spread_scorecard",
            alt="Service type and booking lead time show the largest No-Show spreads while branch and repeat status are flat",
        )

    c1, c2 = st.columns(2)
    with c1:
        st.error(
            "- **Service type:** 3.04x spread (Tax 24.80% vs. Property 8.15%)\n"
            "- **Lead time:** +8.0 pp climb from Short (13.05%) to Very Long (21.04%)\n"
            "- **Edge hours:** 08:00 (18.73%) & 16:00 (18.26%) vs. midday (~14.5%)\n"
            "- **Reminders:** −4.16 pp drop when sent (38% uncovered)\n"
            "- **Monday spike:** 17.77% vs. ~14.9% on all other days",
            icon=":material/local_fire_department:",
            title="True high-impact drivers (focus budget here)",
        )
    with c2:
        st.success(
            "- **Branch location:** Flat across all 4 offices (15.14%–15.37%)\n"
            "- **Seasonality / months:** Stable year-round (14.9%–16.0%)\n"
            "- **Weekends (Fri–Sat):** 14.94%, matching non-Monday weekdays (14.86%)\n"
            "- **Repeat client status:** 15.29% vs. 15.36% for first-time clients",
            icon=":material/verified:",
            title="Non-drivers (avoid wasting budget here)",
        )

# =============================================================================
# SLIDE 6: RECOMMENDATIONS & LIVE ANIMATED SIMULATOR (FRAGMENT)
# =============================================================================
elif active_slide == SLIDES[5]:
    col_rec, col_sim = st.columns([1.15, 1])

    with col_rec:
        st.subheader(":material/checklist: Prioritized action plan")
        recs = [
            ("P1 · Quick win", "red", "Universal reminder coverage (100%)",
             "Cover the 37.99% uncovered bookings and send two-stage reminders (7d + 24h) for bookings >14 days."),
            ("P2 · Service-first", "orange", "Target top 3 high-risk services",
             "Add 24h confirmation prompts for Tax Consultation, Social Insurance & Driving License across all branches (pilot in Central Office)."),
            ("P3 · Time-targeted", "yellow", "Monday & edge-hour buffers (08:00 & 16:00)",
             "Deploy morning-before alerts and a 3%–5% overbooking buffer strictly on Monday opening/closing hours."),
            ("P4 · Queue control", "blue", "Cap >30-day lead-time queues",
             "Introduce rolling booking windows or waitlists to cut the 32.15% combined loss in 31–90 day bookings."),
            ("P5 · Self-service", "green", "One-click cancel & rebook links",
             "Clients drive 79.46% of cancellations; instant digital rebooking frees slots early for walk-ins."),
        ]
        for badge_txt, color, title, body in recs:
            with st.container(border=True):
                st.badge(badge_txt, color=color)
                st.markdown(f"**{title}**")
                st.caption(body)

    with col_sim:
        @st.fragment
        def impact_simulator():
            with st.container(border=True):
                st.subheader(":material/speed: Live what-if impact simulator")
                st.caption("Drag the sliders to animate the projected No-Show gauge in real time.")

                uncovered_count = int((df["reminder_sent"] == "No").sum())
                high_risk_svcs = ["Tax Consultation", "Social Insurance", "Driving License"]
                hr_no_shows = int(df[df["appointment_type"].isin(high_risk_svcs)]["is_no_show"].sum())

                rem_expand = st.slider(
                    "Expand reminders to uncovered bookings (%)",
                    min_value=0,
                    max_value=100,
                    value=85,
                    step=5,
                )
                hr_cut = st.slider(
                    "Extra No-Show cut on top 3 high-risk services (%)",
                    min_value=0,
                    max_value=30,
                    value=12,
                    step=2,
                )

                rec_rem = int(uncovered_count * (rem_expand / 100.0) * 0.0416)
                rem_hr = max(0, hr_no_shows - int(rec_rem * 0.45))
                rec_hr = int(rem_hr * (hr_cut / 100.0))
                total_rec = rec_rem + rec_hr
                new_ns_cnt = max(0, NS_CNT - total_rec)
                new_ns_rate = round((new_ns_cnt / TOTAL) * 100, 2)
                drop_pp = round(NS_RATE - new_ns_rate, 2)

                # Animated ECharts Speedometer Gauge
                st.echarts_chart(
                    {
                        **ANIM,
                        "series": [
                            {
                                "type": "gauge",
                                "min": 0,
                                "max": 25,
                                "startAngle": 200,
                                "endAngle": -20,
                                "progress": {"show": True, "width": 16, "roundCap": True},
                                "axisLine": {"lineStyle": {"width": 16}},
                                "pointer": {"show": True, "length": "58%", "width": 5},
                                "axisTick": {"show": False},
                                "splitLine": {"length": 8, "lineStyle": {"width": 2}},
                                "axisLabel": {"distance": 20, "fontSize": 11},
                                "detail": {
                                    "valueAnimation": True,
                                    "formatter": "{value}%",
                                    "fontSize": 28,
                                    "fontWeight": "bold",
                                    "offsetCenter": [0, "62%"],
                                },
                                "title": {"offsetCenter": [0, "86%"], "fontSize": 13},
                                "data": [{"value": new_ns_rate, "name": "Projected No-Show Rate"}],
                            }
                        ],
                    },
                    height=280,
                    key="sim_gauge",
                    alt=f"Projected No-Show rate drops to {new_ns_rate} percent under simulated interventions",
                )

                m1, m2 = st.columns(2)
                m1.metric(
                    "Recovered appointments",
                    f"+{total_rec:,}",
                    delta=f"+{rec_rem:,} rem / +{rec_hr:,} svc",
                    border=True,
                )
                m2.metric(
                    "Rate reduction",
                    f"−{drop_pp:.2f} pp",
                    delta=f"From {NS_RATE:.2f}% baseline",
                    delta_color="normal",
                    border=True,
                )

        impact_simulator()

# =============================================================================
# BOTTOM SLIDE NAVIGATION
# =============================================================================
st.divider()
def go_to_slide(new_idx: int):
    st.session_state.slide = SLIDES[new_idx]


idx = SLIDES.index(active_slide)
b_left, b_mid, b_right = st.columns([1, 2, 1], vertical_alignment="center")
with b_left:
    if idx > 0:
        st.button(
            ":material/arrow_back: Previous slide",
            on_click=go_to_slide,
            args=(idx - 1,),
            width="stretch",
        )
with b_mid:
    st.markdown(
        f"<div style='text-align:center; opacity:0.7;'>Slide <strong>{idx + 1}</strong> of <strong>{len(SLIDES)}</strong></div>",
        unsafe_allow_html=True,
    )
with b_right:
    if idx < len(SLIDES) - 1:
        st.button(
            "Next slide :material/arrow_forward:",
            type="primary",
            on_click=go_to_slide,
            args=(idx + 1,),
            width="stretch",
        )
