"""Streamlit UI for Subscription Leak Finder.

Keeps all parsing and detection logic in loader.py and detector.py, and optional
LLM features (summary, category overlap optimizer, tool-calling Q&A copilot) in
llm_helper.py. Supports multi-currency auto-detection (USD, INR, EUR, GBP, CAD,
AUD, JPY, SGD), an interactive Cancel? what-if savings simulator, and 1-click
.ics calendar renewal reminders.
"""

from __future__ import annotations

import io
import os
from datetime import date, timedelta

import pandas as pd
import plotly.express as px
import streamlit as st

from detector import (
    DEFAULT_IGNORE_KEYWORDS,
    SubscriptionFinding,
    detect_subscriptions,
    summarize_findings,
)
from llm_helper import (
    analyze_category_overlaps,
    ask_subscription_copilot,
    generate_summary_and_tips,
)
from loader import CURRENCY_SYMBOLS, StatementLoadError, load_transactions_with_meta
from sample_data import generate_sample_dataframe

st.set_page_config(
    page_title="Subscription Leak Finder",
    page_icon="💸",
    layout="wide",
)

_CYCLE_DAYS: dict[str, int] = {
    "weekly": 7,
    "monthly": 30,
    "quarterly": 90,
    "annual": 365,
}


def _get_api_key(sidebar_key: str) -> str:
    """Resolve Gemini API key from sidebar override, Streamlit secrets, or environment."""
    if sidebar_key.strip():
        return sidebar_key.strip()
    try:
        secret_key = st.secrets.get("GEMINI_API_KEY", "")
        if secret_key:
            return str(secret_key).strip()
    except Exception:
        pass
    return os.environ.get("GEMINI_API_KEY", "").strip()


def _next_renewal_date(finding: SubscriptionFinding, today: date | None = None) -> date:
    """Predict the next upcoming billing date from last_charge_date and cycle length."""
    step = _CYCLE_DAYS.get(finding.cycle, 30)
    nxt = finding.last_charge_date + timedelta(days=step)
    anchor = today or date.today()
    while nxt < anchor:
        nxt += timedelta(days=step)
    return nxt


def _build_renewal_ics(
    findings: list[SubscriptionFinding],
    sym: str,
    today: date | None = None,
) -> str:
    """Build an RFC 5545 .ics calendar file with 3-day-before renewal alarms."""
    lines = [
        "BEGIN:VCALENDAR",
        "VERSION:2.0",
        "PRODID:-//Subscription Leak Finder//Renewal Alerts//EN",
        "CALSCALE:GREGORIAN",
    ]
    stamp = (today or date.today()).strftime("%Y%m%dT090000Z")

    for idx, f in enumerate(findings):
        renewal = _next_renewal_date(f, today=today)
        dt_start = renewal.strftime("%Y%m%d")
        dt_end = (renewal + timedelta(days=1)).strftime("%Y%m%d")
        uid = f"sub-leak-{idx}-{dt_start}@subscription-leak-finder"
        flags: list[str] = []
        if f.price_hike:
            flags.append("Price hike flagged")
        if f.forgotten_trial:
            flags.append("Likely forgotten trial")
        flag_note = f" ({'; '.join(flags)})" if flags else ""
        summary = f"Renewal: {f.merchant} ({sym}{f.latest_amount:,.2f})"
        desc = (
            f"Projected {f.cycle} renewal for {f.merchant}: {sym}{f.latest_amount:,.2f} "
            f"({sym}{f.yearly_cost:,.2f}/yr){flag_note}. Review or cancel before renewal."
        )
        lines.extend(
            [
                "BEGIN:VEVENT",
                f"UID:{uid}",
                f"DTSTAMP:{stamp}",
                f"DTSTART;VALUE=DATE:{dt_start}",
                f"DTEND;VALUE=DATE:{dt_end}",
                f"SUMMARY:{summary}",
                f"DESCRIPTION:{desc}",
                "BEGIN:VALARM",
                "ACTION:DISPLAY",
                "TRIGGER:-P3D",
                f"DESCRIPTION:Upcoming renewal in 3 days: {f.merchant} ({sym}{f.latest_amount:,.2f})",
                "END:VALARM",
                "END:VEVENT",
            ]
        )

    lines.append("END:VCALENDAR")
    return "\r\n".join(lines) + "\r\n"


def _status_badge(finding: SubscriptionFinding, sym: str) -> str:
    badges: list[str] = []
    if finding.usage_creep and finding.old_price is not None and finding.new_price is not None:
        badges.append(f"📊 Usage creep ({sym}{finding.old_price:,.2f} → {sym}{finding.new_price:,.2f})")
    elif finding.price_hike and finding.old_price is not None and finding.new_price is not None:
        badges.append(f"📈 Price hike ({sym}{finding.old_price:,.2f} → {sym}{finding.new_price:,.2f})")
    if finding.forgotten_trial:
        badges.append("🧪 Likely trial")
    if finding.duplicate_charges > 0:
        badges.append(f"🔁 {finding.duplicate_charges} duplicate charge")
    if finding.confidence == "low":
        badges.append("⚠️ Low confidence (annual)")
    return " · ".join(badges) if badges else "✅ Steady"


def _status_category(finding: SubscriptionFinding) -> str:
    if finding.usage_creep:
        return "Usage creep"
    if finding.price_hike:
        return "Price hike"
    if finding.forgotten_trial:
        return "Likely trial"
    return "Steady"


def _findings_to_dataframe(findings: list[SubscriptionFinding], sym: str) -> pd.DataFrame:
    rows = []
    for f in findings:
        rows.append(
            {
                "Cancel?": bool(f.price_hike or f.forgotten_trial),
                "Merchant": f.merchant,
                "Status": _status_badge(f, sym),
                "Cycle": f.cycle.capitalize(),
                f"Latest Charge ({sym})": f.latest_amount,
                f"Monthly Cost ({sym})": f.monthly_cost,
                f"Yearly Cost ({sym})": f.yearly_cost,
                "Next Renewal": _next_renewal_date(f).isoformat(),
                "Confidence": f"{int(round(f.confidence_score * 100))}%",
                "Charges": f.charge_count,
                "First Charge": f.first_charge_date.isoformat(),
                "Last Charge": f.last_charge_date.isoformat(),
                "Category": _status_category(f),
            }
        )
    return pd.DataFrame(rows)


def _render_chart(table_df: pd.DataFrame, sym: str) -> None:
    yearly_col = f"Yearly Cost ({sym})"
    chart_df = table_df.sort_values(yearly_col, ascending=True)
    fig = px.bar(
        chart_df,
        x=yearly_col,
        y="Merchant",
        color="Category",
        orientation="h",
        text=chart_df[yearly_col].map(lambda v: f"{sym}{v:,.2f}"),
        color_discrete_map={
            "Price hike": "#E5534B",
            "Usage creep": "#D946EF",
            "Likely trial": "#F59E0B",
            "Steady": "#3B82F6",
        },
        labels={yearly_col: f"Projected Yearly Cost ({sym})", "Merchant": ""},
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


def _render_overlap_section(
    findings: list[SubscriptionFinding],
    findings_key: tuple[object, ...],
    sidebar_api_key: str,
    currency_code: str,
    sym: str,
) -> None:
    st.divider()
    st.subheader("🧩 Category Overlap & Bundle Optimizer")
    st.caption(
        "Classifies subscriptions by function via Gemini structured JSON, flags overlapping "
        "services (e.g. multiple cloud storage or streaming plans), and computes deterministic consolidation savings."
    )

    if st.button("Analyze category overlaps & bundle savings"):
        api_key = _get_api_key(sidebar_api_key)
        with st.spinner("Classifying subscriptions and checking for overlaps..."):
            result, used_llm, warning = analyze_category_overlaps(
                findings,
                api_key=api_key,
                currency_code=currency_code,
                currency_symbol=sym,
            )
        st.session_state["overlap_key"] = findings_key
        st.session_state["overlap_result"] = (result, used_llm, warning)

    if st.session_state.get("overlap_key") != findings_key:
        return

    result, used_llm, warning = st.session_state["overlap_result"]
    if warning:
        st.caption(f"ℹ️ {warning}")

    overlaps = result["overlaps"]
    cat_totals = result["category_totals"]
    total_savings = result["total_consolidation_savings"]

    col_left, col_right = st.columns([1.2, 1.3])
    with col_left:
        if cat_totals:
            cat_df = pd.DataFrame(cat_totals)
            fig = px.pie(
                cat_df,
                names="label",
                values="yearly_cost",
                hole=0.45,
                title=f"Yearly Spend by Category ({currency_code})",
            )
            fig.update_traces(textposition="inside", textinfo="percent+label")
            fig.update_layout(margin=dict(l=10, r=10, t=45, b=10), showlegend=False, height=320)
            st.plotly_chart(fig, use_container_width=True)

    with col_right:
        if overlaps:
            st.metric(
                "Estimated Consolidation Savings",
                f"{sym}{total_savings:,.2f}/yr",
                delta=f"{len(overlaps)} overlapping {'category' if len(overlaps) == 1 else 'categories'}",
                delta_color="off",
            )
            for item in overlaps:
                merchants_str = " + ".join(item["merchants"])
                st.warning(
                    f"**{item['label']} overlap:** {merchants_str} "
                    f"({sym}{item['combined_yearly_cost']:,.2f}/yr combined · "
                    f"save ~{sym}{item['estimated_savings']:,.2f}/yr)\n\n"
                    f"{item['recommendation']}"
                )
        else:
            st.success("No redundant category overlaps detected across your active subscriptions.")


def _render_copilot_section(
    findings: list[SubscriptionFinding],
    summary: dict[str, float | int],
    findings_key: tuple[object, ...],
    sidebar_api_key: str,
    currency_code: str,
    sym: str,
) -> None:
    st.divider()
    st.subheader("💬 Ask Your Subscription Copilot")
    st.caption(
        "Tool-calling Q&A: Gemini invokes deterministic Python calculators over your detected "
        "subscriptions (never raw bank rows) so every figure is exact."
    )

    presets = [
        "If I cancel every subscription with a price hike or trial, how much do I save over 3 years?",
        "Which subscriptions overlap, and how much can I save by consolidating?",
        "What are my top 3 most expensive yearly subscriptions?",
    ]
    btn_cols = st.columns(3)
    selected_prompt: str | None = None
    for idx, label in enumerate(
        [
            "3-yr savings if I cancel hikes & trials",
            "Which subscriptions overlap?",
            "Top 3 most expensive per year",
        ]
    ):
        with btn_cols[idx]:
            if st.button(label, use_container_width=True, key=f"preset_q_{idx}"):
                selected_prompt = presets[idx]

    custom_q = st.text_input(
        "Or ask your own question",
        placeholder="e.g. How much do I save in 2 years if I cancel Netflix and Dropbox?",
    )
    ask_clicked = st.button("Ask Copilot", type="secondary")

    active_question = selected_prompt or (custom_q.strip() if ask_clicked and custom_q.strip() else None)
    if active_question:
        api_key = _get_api_key(sidebar_api_key)
        with st.spinner("Running deterministic tools and drafting answer..."):
            answer, tools_called, used_llm, warning = ask_subscription_copilot(
                active_question,
                findings,
                summary,
                api_key=api_key,
                currency_code=currency_code,
                currency_symbol=sym,
            )
        st.session_state["copilot_key"] = findings_key
        st.session_state["copilot_result"] = (active_question, answer, tools_called, used_llm, warning)

    if st.session_state.get("copilot_key") == findings_key:
        q_text, answer, tools_called, used_llm, warning = st.session_state["copilot_result"]
        st.markdown(f"**Q:** {q_text}")
        if warning:
            st.caption(f"ℹ️ {warning}")
        st.markdown(answer)
        if tools_called:
            st.caption(f"🔧 Verified via Python tools: `{'`, `'.join(tools_called)}`")


def main() -> None:
    st.title("💸 Subscription Leak Finder")
    st.caption(
        "Upload a bank statement CSV to uncover recurring subscriptions, silent price hikes, "
        "usage creep, forgotten trials, and overlapping bundles."
    )
    st.info(
        "**Privacy note:** All CSV parsing and subscription detection run strictly in-session "
        "in memory—nothing is stored. Optional AI features send only aggregated subscription "
        "names and totals (never your raw statement) when you click to run them."
    )

    # Sidebar controls
    with st.sidebar:
        st.header("Settings")
        currency_options = ["Auto-detect"] + [
            f"{code} ({symbol})" for code, symbol in CURRENCY_SYMBOLS.items()
        ]
        currency_choice = st.selectbox(
            "Currency",
            options=currency_options,
            index=0,
            help="Auto-detects from CSV currency columns/symbols, or pick your bank's currency manually.",
        )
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
        with st.expander("Use your own API key (optional)"):
            sidebar_api_key = st.text_input(
                "Gemini API key",
                type="password",
                help="Leave blank to use the app's configured default key.",
            )
        st.divider()
        st.markdown(
            "**Supported CSV layouts**\n"
            "1. `Date`, `Description`, `Amount` (debits negative)\n"
            "2. `Date`, `Description`, `Debit`, `Credit`"
        )

    # Input section: upload or one-click sample data
    col_upload, col_sample = st.columns([3, 1])
    with col_upload:
        uploaded = st.file_uploader(
            "Upload bank statement CSV",
            type=["csv"],
            help="Export a 3 to 12 month CSV from your bank or credit card.",
        )
    with col_sample:
        if st.button("Load sample data", type="primary", use_container_width=True):
            st.session_state["use_sample"] = True

    if uploaded is not None:
        st.session_state["use_sample"] = False

    clean_df: pd.DataFrame | None = None
    detected_currency = "USD"
    source_label = ""

    if uploaded is not None:
        try:
            clean_df, detected_currency = load_transactions_with_meta(uploaded)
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
        clean_df, detected_currency = load_transactions_with_meta(buf)
        source_label = f"Sample 12-month synthetic statement ({len(clean_df):,} debit transactions)"
    else:
        st.markdown(
            "Upload a CSV above or click **Load sample data** to see a live demo "
            "with seeded subscriptions, a price hike, and a converted free trial."
        )
        return

    # Resolve active currency (auto-detected or user sidebar override)
    if currency_choice == "Auto-detect":
        currency_code = detected_currency
    else:
        currency_code = currency_choice.split(" ")[0]
    sym = CURRENCY_SYMBOLS.get(currency_code, "$")

    st.caption(f"{source_label} · Currency: **{currency_code} ({sym})**")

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
    m2.metric("Monthly Cost", f"{sym}{summary['monthly_cost']:,.2f}")
    m3.metric("Yearly Cost", f"{sym}{summary['yearly_cost']:,.2f}")
    m4.metric(
        "Potential Yearly Savings",
        f"{sym}{summary['potential_savings']:,.2f}",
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
                    f"- **{f.merchant}**: {sym}{f.old_price:,.2f} → {sym}{f.new_price:,.2f} "
                    f"({'usage creep' if f.usage_creep else f.cycle})"
                    for f in hikes
                    if f.old_price is not None and f.new_price is not None
                ]
                st.error("**Price hikes & creep detected**\n" + "\n".join(lines))
        with alert_cols[1]:
            if trials:
                lines = [
                    f"- **{f.merchant}**: now {sym}{f.latest_amount:,.2f}/{f.cycle} "
                    f"(started {f.first_charge_date.isoformat()})"
                    for f in trials
                ]
                st.warning("**Likely forgotten trials**\n" + "\n".join(lines))

    table_df = _findings_to_dataframe(findings, sym)

    # Chart
    _render_chart(table_df, sym)

    # Interactive What-If Cancellation Table + Renewal Radar
    st.subheader("Detected Subscriptions & What-If Cancellation Simulator")
    st.caption(
        "Tick **Cancel?** on any row to simulate savings live (flagged hikes & trials are pre-selected)."
    )
    display_df = table_df.drop(columns=["Category"])
    readonly_cols = [c for c in display_df.columns if c != "Cancel?"]
    edited_df = st.data_editor(
        display_df,
        use_container_width=True,
        hide_index=True,
        disabled=readonly_cols,
        column_config={
            "Cancel?": st.column_config.CheckboxColumn("Cancel?", help="Select to simulate cancelling"),
            f"Latest Charge ({sym})": st.column_config.NumberColumn(format=f"{sym}%.2f"),
            f"Monthly Cost ({sym})": st.column_config.NumberColumn(format=f"{sym}%.2f"),
            f"Yearly Cost ({sym})": st.column_config.NumberColumn(format=f"{sym}%.2f"),
        },
        key=f"sub_editor_{currency_code}_{len(findings)}",
    )

    selected_mask = edited_df["Cancel?"].astype(bool)
    selected_monthly = float(edited_df.loc[selected_mask, f"Monthly Cost ({sym})"].sum())
    selected_yearly = float(edited_df.loc[selected_mask, f"Yearly Cost ({sym})"].sum())
    selected_count = int(selected_mask.sum())

    s1, s2, s3 = st.columns(3)
    s1.metric("Selected to Cancel", f"{selected_count} of {len(findings)}")
    s2.metric(
        "Simulated Yearly Savings",
        f"{sym}{selected_yearly:,.2f}/yr",
        delta=f"{sym}{selected_monthly:,.2f}/mo",
        delta_color="off",
    )
    s3.metric("3-Year Cumulative Savings", f"{sym}{selected_yearly * 3:,.2f}")

    # Export findings (CSV) + Renewal Alerts (.ics)
    exp_col1, exp_col2 = st.columns(2)
    with exp_col1:
        csv_bytes = edited_df.drop(columns=["Cancel?"]).to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Export findings to CSV",
            data=csv_bytes,
            file_name="subscription_leak_findings.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with exp_col2:
        selected_findings = [f for f, keep in zip(findings, selected_mask.tolist()) if keep]
        ics_targets = selected_findings or findings
        ics_label = (
            f"Download renewal alerts (.ics) for {len(selected_findings)} selected"
            if selected_findings
            else f"Download renewal alerts (.ics) for all {len(findings)}"
        )
        ics_bytes = _build_renewal_ics(ics_targets, sym).encode("utf-8")
        st.download_button(
            label=ics_label,
            data=ics_bytes,
            file_name="subscription_renewal_alerts.ics",
            mime="text/calendar",
            use_container_width=True,
        )

    findings_key = (
        currency_code,
        tuple((f.merchant, f.latest_amount, f.price_hike, f.forgotten_trial) for f in findings),
    )

    # Semantic Category Overlap & Bundle Optimizer
    _render_overlap_section(findings, findings_key, sidebar_api_key, currency_code, sym)

    # Tool-Calling Financial Q&A Copilot
    _render_copilot_section(findings, summary, findings_key, sidebar_api_key, currency_code, sym)

    # Optional AI summary & cancellation tips
    st.divider()
    st.subheader("✨ Plain-Language Summary & Cancellation Tips")
    st.caption(
        "Opt-in: only the detected subscription names, cycles, and amounts above are sent to Gemini—never raw bank rows."
    )

    if st.button("Generate AI summary & tips"):
        api_key = _get_api_key(sidebar_api_key)
        with st.spinner("Generating summary and cancellation tips..."):
            text, used_llm, warning = generate_summary_and_tips(
                findings,
                summary,
                api_key=api_key,
                currency_code=currency_code,
                currency_symbol=sym,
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