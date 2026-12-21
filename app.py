"""Streamlit UI for Subscription Leak Finder.

Keeps all parsing and detection logic in loader.py and detector.py, and optional
LLM summary generation in llm_helper.py. All uploaded data is processed strictly
in-session and never stored.
"""

from __future__ import annotations

import io
import os

import pandas as pd
import plotly.express as px
import streamlit as st

from detector import (
    DEFAULT_IGNORE_KEYWORDS,
    SubscriptionFinding,
    detect_subscriptions,
    summarize_findings,
)
from llm_helper import generate_summary_and_tips
from loader import StatementLoadError, load_transactions
from sample_data import generate_sample_dataframe

st.set_page_config(
    page_title="Subscription Leak Finder",
    page_icon="💸",
    layout="wide",
)


def _get_api_key(sidebar_key: str) -> str:
    """Resolve Gemini API key from sidebar input, Streamlit secrets, or environment."""
    if sidebar_key.strip():
        return sidebar_key.strip()
    try:
        secret_key = st.secrets.get("GEMINI_API_KEY", "")
        if secret_key:
            return str(secret_key).strip()
    except Exception:
        pass
    return os.environ.get("GEMINI_API_KEY", "").strip()


def _status_badge(finding: SubscriptionFinding) -> str:
    badges: list[str] = []
    if finding.price_hike and finding.old_price is not None and finding.new_price is not None:
        badges.append(f"📈 Price hike (${finding.old_price:.2f} → ${finding.new_price:.2f})")
    if finding.forgotten_trial:
        badges.append("🧪 Likely trial")
    if finding.confidence == "low":
        badges.append("⚠️ Low confidence (annual)")
    return " · ".join(badges) if badges else "✅ Steady"


def _status_category(finding: SubscriptionFinding) -> str:
    if finding.price_hike:
        return "Price hike"
    if finding.forgotten_trial:
        return "Likely trial"
    return "Steady"


def _findings_to_dataframe(findings: list[SubscriptionFinding]) -> pd.DataFrame:
    rows = []
    for f in findings:
        rows.append(
            {
                "Merchant": f.merchant,
                "Status": _status_badge(f),
                "Cycle": f.cycle.capitalize(),
                "Latest Charge ($)": f.latest_amount,
                "Monthly Cost ($)": f.monthly_cost,
                "Yearly Cost ($)": f.yearly_cost,
                "Charges": f.charge_count,
                "First Charge": f.first_charge_date.isoformat(),
                "Last Charge": f.last_charge_date.isoformat(),
                "Category": _status_category(f),
            }
        )
    return pd.DataFrame(rows)


def _render_chart(table_df: pd.DataFrame) -> None:
    chart_df = table_df.sort_values("Yearly Cost ($)", ascending=True)
    fig = px.bar(
        chart_df,
        x="Yearly Cost ($)",
        y="Merchant",
        color="Category",
        orientation="h",
        text=chart_df["Yearly Cost ($)"].map(lambda v: f"${v:,.2f}"),
        color_discrete_map={
            "Price hike": "#E5534B",
            "Likely trial": "#F59E0B",
            "Steady": "#3B82F6",
        },
        labels={"Yearly Cost ($)": "Projected Yearly Cost ($)", "Merchant": ""},
        title="Projected Yearly Cost by Subscription",
    )
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_layout(
        yaxis=dict(categoryorder="total ascending"),
        legend_title_text="Flag",
        margin=dict(l=10, r=40, t=50, b=20),
        height=max(320, 48 * len(chart_df) + 100),
    )
    st.plotly_chart(fig, use_container_width=True)


def main() -> None:
    st.title("💸 Subscription Leak Finder")
    st.caption(
        "Upload a bank statement CSV to uncover recurring subscriptions, silent price hikes, "
        "and forgotten trials."
    )
    st.info(
        "**Privacy note:** All CSV parsing and subscription detection run strictly in-session "
        "in memory—nothing is stored. The optional AI summary sends only aggregated subscription "
        "names and totals (never your raw statement) when you click to generate it."
    )

    # Sidebar controls
    with st.sidebar:
        st.header("Settings")
        exclude_essentials = st.checkbox(
            "Ignore rent & utilities",
            value=True,
            help="Filters out common non-subscription recurring bills like rent, mortgage, and utilities.",
        )
        custom_ignore_raw = st.text_input(
            "Extra merchants to ignore (comma-separated)",
            placeholder="e.g. gym, parking",
        )
        st.divider()
        st.subheader("AI Summary (Optional)")
        sidebar_api_key = st.text_input(
            "Gemini API key",
            type="password",
            help="Optional override. Leave blank if GEMINI_API_KEY is already set in secrets or environment.",
        )
        st.divider()
        st.markdown(
            "**Supported CSV layouts**\n"
            "1. `Date`, `Description`, `Amount` (debits negative)\n"
            "2. `Date`, `Description`, `Debit`, `Credit`"
        )

    # Input section: upload or one-click sample data
    col_upload, col_sample = st.columns([3, 1], vertical_alignment="bottom")
    with col_upload:
        uploaded = st.file_uploader(
            "Upload bank statement CSV",
            type=["csv"],
            help="Export a 3 to 12 month CSV from your bank or credit card.",
        )
    with col_sample:
        if st.button("Load sample data", type="primary", use_container_width=True):
            st.session_state["use_sample"] = True

    # If the user uploads a file, prefer it over sample mode
    if uploaded is not None:
        st.session_state["use_sample"] = False

    clean_df: pd.DataFrame | None = None
    source_label = ""

    if uploaded is not None:
        try:
            clean_df = load_transactions(uploaded)
            source_label = f"Uploaded file: **{uploaded.name}** ({len(clean_df):,} debit transactions)"
        except StatementLoadError as err:
            st.error(f"Could not process CSV: {err}")
            st.markdown(
                "**Tip:** Make sure your CSV has a header row with either "
                "`Date, Description, Amount` or `Date, Description, Debit, Credit`."
            )
            return
    elif st.session_state.get("use_sample", False):
        sample_raw = generate_sample_dataframe(layout="signed", seed=42)
        buf = io.StringIO()
        sample_raw.to_csv(buf, index=False)
        buf.seek(0)
        clean_df = load_transactions(buf)
        source_label = f"Sample 12-month synthetic statement ({len(clean_df):,} debit transactions)"
    else:
        st.markdown(
            "Upload a CSV above or click **Load sample data** to see a live demo "
            "with seeded subscriptions, a price hike, and a converted free trial."
        )
        return

    st.caption(source_label)

    # Build ignore list
    ignore_keywords: set[str] = set()
    if exclude_essentials:
        ignore_keywords.update(DEFAULT_IGNORE_KEYWORDS)
    if custom_ignore_raw.strip():
        ignore_keywords.update(
            kw.strip().lower() for kw in custom_ignore_raw.split(",") if kw.strip()
        )

    findings = detect_subscriptions(clean_df, ignore_keywords=ignore_keywords)
    if not findings:
        st.warning(
            "No recurring subscriptions were detected in this statement. "
            "Make sure the file spans at least 3 billing cycles."
        )
        return

    summary = summarize_findings(findings)

    # Summary card
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Active Subscriptions", f"{summary['subscription_count']}")
    m2.metric("Monthly Cost", f"${summary['monthly_cost']:,.2f}")
    m3.metric("Yearly Cost", f"${summary['yearly_cost']:,.2f}")
    m4.metric(
        "Potential Yearly Savings",
        f"${summary['potential_savings']:,.2f}",
        delta=f"{summary['price_hike_count']} hike · {summary['trial_count']} trial",
        delta_color="off",
    )

    # Highlight alerts
    hikes = [f for f in findings if f.price_hike]
    trials = [f for f in findings if f.forgotten_trial]
    if hikes or trials:
        alert_cols = st.columns(2)
        with alert_cols[0]:
            if hikes:
                lines = [
                    f"- **{f.merchant}**: ${f.old_price:.2f} → ${f.new_price:.2f} ({f.cycle})"
                    for f in hikes
                    if f.old_price is not None and f.new_price is not None
                ]
                st.error("**Price hikes detected**\n" + "\n".join(lines))
        with alert_cols[1]:
            if trials:
                lines = [
                    f"- **{f.merchant}**: now ${f.latest_amount:.2f}/{f.cycle} (started {f.first_charge_date.isoformat()})"
                    for f in trials
                ]
                st.warning("**Likely forgotten trials**\n" + "\n".join(lines))

    table_df = _findings_to_dataframe(findings)

    # Chart & table
    _render_chart(table_df)

    st.subheader("Detected Subscriptions")
    display_df = table_df.drop(columns=["Category"])
    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Latest Charge ($)": st.column_config.NumberColumn(format="$%.2f"),
            "Monthly Cost ($)": st.column_config.NumberColumn(format="$%.2f"),
            "Yearly Cost ($)": st.column_config.NumberColumn(format="$%.2f"),
        },
    )

    # Export findings to CSV
    csv_bytes = display_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Export findings to CSV",
        data=csv_bytes,
        file_name="subscription_leak_findings.csv",
        mime="text/csv",
    )

    # Optional AI summary & cancellation tips
    st.divider()
    st.subheader("✨ Plain-Language Summary & Cancellation Tips")
    st.caption(
        "Opt-in: only the detected subscription names, cycles, and amounts above are sent to Gemini—never raw bank rows."
    )

    findings_key = tuple((f.merchant, f.latest_amount, f.price_hike, f.forgotten_trial) for f in findings)
    if st.button("Generate AI summary & tips"):
        api_key = _get_api_key(sidebar_api_key)
        with st.spinner("Generating summary and cancellation tips..."):
            text, used_llm, warning = generate_summary_and_tips(
                findings,
                summary,
                api_key=api_key,
            )
        st.session_state["ai_summary_key"] = findings_key
        st.session_state["ai_summary_result"] = (text, used_llm, warning)

    if st.session_state.get("ai_summary_key") == findings_key:
        text, used_llm, warning = st.session_state["ai_summary_result"]
        if warning:
            st.caption(f"ℹ️ {warning}")
        st.markdown(text)


if __name__ == "__main__":
    main()