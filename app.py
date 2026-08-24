"""
app.py  (v3 — with Recommendation System for minimizing food loss)
────────────────────────────────────────────────────────────────────
Run:  streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import os

st.set_page_config(
    page_title="Food Waste Predictor",
    # page_icon="🥗",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=DM+Mono&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%);
    border-right: 1px solid rgba(255,255,255,0.06);
}
[data-testid="stSidebar"] * { color: #e2e8f0 !important; }
[data-testid="stSidebar"] .stSelectbox label,
[data-testid="stSidebar"] .stSlider label,
[data-testid="stSidebar"] .stNumberInput label {
    color: #94a3b8 !important; font-size: 0.78rem !important;
    font-weight: 500 !important; letter-spacing: 0.05em !important;
    text-transform: uppercase !important;
}
.header-band {
    background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 50%, #0f172a 100%);
    border-radius: 16px; padding: 2.5rem 3rem; margin-bottom: 2rem;
    border: 1px solid rgba(59,130,246,0.15);
}
.header-title { font-size: 2.1rem; font-weight: 700; color: #f1f5f9; margin: 0 0 0.4rem 0; }
.header-sub   { color: #94a3b8; font-size: 1rem; margin: 0; }
.result-reg   { background: linear-gradient(135deg,#eff6ff,#dbeafe); border:2px solid #3b82f6; border-radius:14px; padding:2rem 2.4rem; text-align:center; }
.result-clf-leftover  { background:linear-gradient(135deg,#eff6ff,#dbeafe); border:2px solid #3b82f6; border-radius:14px; padding:2rem 2.4rem; text-align:center; }
.result-clf-overcooked{ background:linear-gradient(135deg,#fffbeb,#fef3c7); border:2px solid #f59e0b; border-radius:14px; padding:2rem 2.4rem; text-align:center; }
.result-clf-spoiled   { background:linear-gradient(135deg,#fef2f2,#fee2e2); border:2px solid #ef4444; border-radius:14px; padding:2rem 2.4rem; text-align:center; }
.result-value { font-size: 3rem; font-weight: 700; color: #1e293b; line-height: 1; }
.result-unit  { font-size: 1rem; color: #64748b; margin-top: 0.3rem; font-weight: 500; }
.result-label { font-size: 1.6rem; font-weight: 700; color: #1e293b; margin-top: 0.5rem; }
.prob-row   { display:flex; align-items:center; gap:1rem; margin:0.5rem 0; }
.prob-label { width:110px; font-size:0.85rem; font-weight:600; color:#374151; }
.prob-bar-bg   { flex:1; height:10px; background:#e5e7eb; border-radius:999px; overflow:hidden; }
.prob-bar-fill { height:100%; border-radius:999px; }
.prob-pct { width:42px; text-align:right; font-size:0.82rem; color:#6b7280; font-family:'DM Mono',monospace; }
.model-status { display:flex; align-items:center; gap:0.5rem; font-size:0.82rem; padding:0.4rem 0.8rem; border-radius:8px; margin-bottom:0.4rem; }
.status-ok  { background:#dcfce7; color:#15803d; }
.status-err { background:#fee2e2; color:#b91c1c; }
.status-dot { width:8px; height:8px; border-radius:50%; display:inline-block; }
.dot-ok  { background:#22c55e; }
.dot-err { background:#ef4444; }
hr.sec { border:none; border-top:1px solid #e2e8f0; margin:1.5rem 0; }
.rec-card {
    background: #ffffff; border: 1px solid #e2e8f0; border-radius: 12px;
    padding: 1.4rem 1.6rem; margin-bottom: 1rem;
    box-shadow: 0 1px 3px rgba(0,0,0,0.06);
    transition: transform 0.2s, box-shadow 0.2s;
}
.rec-card:hover { transform: translateY(-2px); box-shadow: 0 4px 12px rgba(0,0,0,0.1); }
.rec-card-critical { border-left: 4px solid #ef4444; }
.rec-card-high { border-left: 4px solid #f59e0b; }
.rec-card-medium { border-left: 4px solid #3b82f6; }
.rec-card-low { border-left: 4px solid #22c55e; }
.rec-title { font-size: 1.05rem; font-weight: 700; color: #1e293b; margin-bottom: 0.4rem; }
.rec-desc { font-size: 0.88rem; color: #475569; line-height: 1.5; margin-bottom: 0.5rem; }
.rec-badge {
    display: inline-block; padding: 0.15rem 0.6rem; border-radius: 999px;
    font-size: 0.72rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em;
}
.badge-critical { background: #fee2e2; color: #b91c1c; }
.badge-high { background: #fef3c7; color: #b45309; }
.badge-medium { background: #dbeafe; color: #1d4ed8; }
.badge-low { background: #dcfce7; color: #15803d; }
.severity-banner {
    border-radius: 12px; padding: 1.5rem 2rem; margin-bottom: 1.5rem; text-align: center;
}
.severity-low { background: linear-gradient(135deg, #dcfce7, #bbf7d0); border: 2px solid #22c55e; }
.severity-moderate { background: linear-gradient(135deg, #fef3c7, #fde68a); border: 2px solid #f59e0b; }
.severity-high { background: linear-gradient(135deg, #fee2e2, #fecaca); border: 2px solid #ef4444; }
.savings-card {
    background: linear-gradient(135deg, #f0fdf4, #dcfce7); border: 2px solid #22c55e;
    border-radius: 14px; padding: 1.5rem; text-align: center;
}
.savings-value { font-size: 2rem; font-weight: 700; color: #15803d; }
.savings-label { font-size: 0.85rem; color: #166534; font-weight: 500; }
.context-tip {
    background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px;
    padding: 1rem 1.2rem; margin-bottom: 0.8rem;
}
.context-tip-title { font-size: 0.9rem; font-weight: 600; color: #334155; margin-bottom: 0.3rem; }
.context-tip-text { font-size: 0.84rem; color: #64748b; line-height: 1.5; }
.qty-suggestion {
    background: linear-gradient(135deg, #eff6ff, #dbeafe); border: 2px solid #3b82f6;
    border-radius: 14px; padding: 1.5rem; text-align: center;
}
.action-step {
    display: flex; align-items: flex-start; gap: 0.5rem; margin: 0.3rem 0;
    font-size: 0.82rem; color: #475569;
}
.action-num {
    background: #e2e8f0; color: #334155; font-weight: 700; font-size: 0.7rem;
    width: 18px; height: 18px; border-radius: 50%; display: flex;
    align-items: center; justify-content: center; flex-shrink: 0; margin-top: 1px;
}
.food-tip-box {
    background: linear-gradient(135deg, #fefce8, #fef9c3); border: 1px solid #facc15;
    border-radius: 10px; padding: 1rem 1.2rem; margin-bottom: 1rem;
}
.expected-reduction {
    font-size: 0.78rem; color: #059669; font-weight: 600;
    margin-top: 0.4rem; font-style: italic;
}
</style>
""", unsafe_allow_html=True)

# ── Import predictor ──────────────────────────────────────────────────────────
try:
    from predict import (
        predict_waste_quantity, predict_waste_reason,
        get_regression_model, get_classification_model,
        get_ui_categories,
        NUMERIC_COLS,
    )
    PREDICTOR_LOADED = True
    PREDICTOR_ERROR  = ""
except ImportError as e:
    PREDICTOR_LOADED = False
    PREDICTOR_ERROR  = str(e)

# ── Import recommendation engine ─────────────────────────────────────────────
try:
    from recommendation import generate_recommendations
    RECOMMENDER_LOADED = True
except ImportError as e:
    RECOMMENDER_LOADED = False


# ── Load category lists from the actual saved models ─────────────────────────
@st.cache_resource(show_spinner=False)
def load_reg_cats():
    return get_ui_categories(get_regression_model) if PREDICTOR_LOADED else {}

@st.cache_resource(show_spinner=False)
def load_clf_cats():
    return get_ui_categories(get_classification_model) if PREDICTOR_LOADED else {}

reg_cats = load_reg_cats()
clf_cats = load_clf_cats()

def _get_cats(key, default):
    return reg_cats.get(key) or clf_cats.get(key) or default

DOW_LIST      = _get_cats("Day_of_Week",   ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"])
SEASON_LIST   = _get_cats("Season",        ["Autumn","Spring","Summer","Winter"])
CATEGORY_LIST = _get_cats("Food Category", ["Dairy","Grains","Protein","Vegetables"])
FOOD_LIST     = _get_cats("Food Name",     ["Bread","Butter","Cheese","Chicken","Corn","Egg","Fish","Lamb","Lentils",
                                             "Lettuce","Milk","Mushroom","Pasta","Potato","Quinoa","Rice","Salad",
                                             "Salmon","Shrimp","Soup","Spinach","Steak","Tofu","Tomato","Tuna",
                                             "Turkey","Vegetable Curry","Yogurt","Zucchini"])

def _model_ok(getter):
    try:
        getter()
        return True
    except Exception:
        return False


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## Food Waste Predictor")
    st.markdown("---")

    st.markdown("### Time Context")
    col_y, col_m = st.columns(2)
    with col_y:
        year  = st.selectbox("Year",  [2021,2022,2023,2024], index=2)
    with col_m:
        month = st.selectbox("Month", list(range(1,13)), index=6,
                             format_func=lambda x: ["Jan","Feb","Mar","Apr","May","Jun",
                                                     "Jul","Aug","Sep","Oct","Nov","Dec"][x-1])
    day         = st.slider("Day", 1, 31, 15)
    day_of_week = st.selectbox("Day of Week", DOW_LIST)
    season      = st.selectbox("Season",      SEASON_LIST)

    st.markdown("---")
    st.markdown("### Food Details")
    food_category = st.selectbox("Food Category", CATEGORY_LIST)
    food_name = st.selectbox("Food Name", FOOD_LIST)

    st.markdown("---")
    st.markdown("### Quantity & Cost")
    qty_purchased = st.number_input("Quantity Purchased (kg)", min_value=0.1, max_value=100.0,
                                    value=5.0, step=0.1, format="%.1f")
    cost_per_kg   = st.number_input("Cost per kg ($)",        min_value=1.0,  max_value=5000.0,
                                    value=120.0, step=0.5, format="%.1f")

    st.markdown("---")
    predict_btn = st.button("Predict & Recommend", use_container_width=True, type="primary")

# ── Raw input dict ────────────────────────────────────────────────────────────
raw_input = {
    "Year": year, "Month": month, "Day": day,
    "Day_of_Week": day_of_week, "Season": season,
    "Food Category": food_category, "Food Name": food_name,
    "Quantity Purchased (kg)": qty_purchased,
    "Cost_per_kg": cost_per_kg,
}

# ── Main panel ────────────────────────────────────────────────────────────────
st.markdown("""
<div class="header-band">
  <p class="header-title"> Food Waste Prediction & Recommendation System</p>
  <p class="header-sub">
    ML-powered forecasting for waste quantity, waste reason, and
    <strong>actionable strategies to minimize food loss</strong>.
  </p>
</div>
""", unsafe_allow_html=True)

# Model status
if PREDICTOR_LOADED:
    sc1, sc2, sc3 = st.columns(3)
    with sc1:
        ok = _model_ok(get_regression_model)
        cls = "status-ok" if ok else "status-err"
        dot = "dot-ok" if ok else "dot-err"
        txt = "Regression model loaded" if ok else "Regression model not found"
        st.markdown(f'<div class="model-status {cls}"><span class="status-dot {dot}"></span> {txt}</div>', unsafe_allow_html=True)
    with sc2:
        ok = _model_ok(get_classification_model)
        cls = "status-ok" if ok else "status-err"
        dot = "dot-ok" if ok else "dot-err"
        txt = "Classification model loaded" if ok else "Classification model not found"
        st.markdown(f'<div class="model-status {cls}"><span class="status-dot {dot}"></span> {txt}</div>', unsafe_allow_html=True)
    with sc3:
        rec_cls = "status-ok" if RECOMMENDER_LOADED else "status-err"
        rec_dot = "dot-ok" if RECOMMENDER_LOADED else "dot-err"
        rec_txt = "Recommendation engine loaded" if RECOMMENDER_LOADED else "Recommendation engine not found"
        st.markdown(f'<div class="model-status {rec_cls}"><span class="status-dot {rec_dot}"></span> {rec_txt}</div>', unsafe_allow_html=True)
else:
    st.error(f"predict.py import failed: {PREDICTOR_ERROR}")

st.markdown('<hr class="sec">', unsafe_allow_html=True)

# Input summary
with st.expander("Current Input Summary", expanded=True):
    ci1, ci2, ci3 = st.columns(3)
    with ci1:
        st.metric("Food Item",      f"{food_name} ({food_category})")
        st.metric("Season",         season)
    with ci2:
        st.metric("Date",           f"{day}/{month}/{year}  ({day_of_week})")
        st.metric("Qty Purchased",  f"{qty_purchased:.1f} kg")
    with ci3:
        st.metric("Cost / kg",      f"$ {cost_per_kg:.1f}")

st.markdown('<hr class="sec">', unsafe_allow_html=True)

# ── Result area ───────────────────────────────────────────────────────────────
if not predict_btn:
    st.info("Configure inputs in the sidebar, then click **Predict & Recommend** to see results and strategies.")

elif not PREDICTOR_LOADED:
    st.error("Cannot run prediction — predict.py failed to import.")

else:
    # ── Run BOTH models ──────────────────────────────────────────────────
    try:
        with st.spinner("Running regression model..."):
            qty_wasted = predict_waste_quantity(raw_input)
    except Exception as e:
        st.error(f"Regression error: {e}")
        qty_wasted = None

    try:
        with st.spinner("Running classification model..."):
            clf_result = predict_waste_reason(raw_input)
    except Exception as e:
        st.error(f"Classification error: {e}")
        clf_result = None

    if qty_wasted is not None and clf_result is not None:
        # ── Create Tabs ──────────────────────────────────────────────────
        tab1, tab2, tab3 = st.tabs([
            "Regression Result",
            "Classification Result",
            "Recommendations & Strategies",
        ])

        # ── TAB 1: Regression ────────────────────────────────────────────
        with tab1:
            waste_pct = qty_wasted / qty_purchased * 100 if qty_purchased > 0 else 0
            saved_kg  = max(0, qty_purchased - qty_wasted)

            st.markdown("## Waste Quantity Prediction")
            r1, r2, r3 = st.columns(3)
            with r1:
                st.markdown(f'<div class="result-reg"><div class="result-value">{qty_wasted:.2f}</div><div class="result-unit">kg predicted waste</div></div>', unsafe_allow_html=True)
            with r2:
                st.metric("Waste Rate",    f"{waste_pct:.1f}%")
                st.metric("Qty Purchased", f"{qty_purchased:.1f} kg")
            with r3:
                st.metric("Estimated Saved", f"{saved_kg:.2f} kg")
                st.metric("Cost of Waste",   f"$ {qty_wasted * cost_per_kg:.2f}")

            st.markdown('<hr class="sec">', unsafe_allow_html=True)
            if waste_pct < 10:
                st.success(f"Low waste ({waste_pct:.1f}%). Purchasing looks well-calibrated.")
            elif waste_pct < 25:
                st.warning(f"Moderate waste ({waste_pct:.1f}%). Consider adjusting order quantities.")
            else:
                st.error(f"High waste predicted ({waste_pct:.1f}%). Review procurement for {food_name} in {season}.")

        # ── TAB 2: Classification ────────────────────────────────────────
        with tab2:
            label = clf_result["label"]
            emoji = clf_result["emoji"]
            proba = clf_result["probabilities"]
            css_map = {"Leftover": "result-clf-leftover", "Overcooked": "result-clf-overcooked", "Spoiled": "result-clf-spoiled"}
            css_cls = css_map.get(label, "result-clf-leftover")

            st.markdown("## Waste Reason Prediction")
            cl1, cl2 = st.columns([1, 1.6])
            with cl1:
                st.markdown(f'<div class="{css_cls}"><div style="font-size:3.5rem">{emoji}</div><div class="result-label">{label}</div><div class="result-unit">predicted waste reason</div></div>', unsafe_allow_html=True)
            with cl2:
                if proba:
                    st.markdown("**Class Probabilities**")
                    prob_colors = {"Leftover": "#3b82f6", "Overcooked": "#f59e0b", "Spoiled": "#ef4444"}
                    for lbl, pct in sorted(proba.items(), key=lambda x: -x[1]):
                        bc = prob_colors.get(lbl, "#6b7280")
                        w  = round(pct * 100, 1)
                        bold = "font-weight:700;" if lbl == label else ""
                        st.markdown(f'<div class="prob-row"><span class="prob-label" style="{bold}">{lbl}</span><div class="prob-bar-bg"><div class="prob-bar-fill" style="width:{w}%;background:{bc};"></div></div><span class="prob-pct">{w:.1f}%</span></div>', unsafe_allow_html=True)

        # ── TAB 3: RECOMMENDATIONS ───────────────────────────────────────
        with tab3:
            if not RECOMMENDER_LOADED:
                st.error("recommendation.py not found. Place it alongside app.py.")
            else:
                with st.spinner("Generating recommendations..."):
                    recs = generate_recommendations(raw_input, qty_wasted, clf_result)

                st.markdown("## Strategies to Minimize Food Loss")

                # ── Severity Banner ──────────────────────────────────────
                sev = recs["severity"]
                sev_cls = f"severity-{sev}"
                sev_icons = {"low": "✅", "moderate": "⚠️", "high": "🚨"}
                sev_labels = {"low": "Low Risk", "moderate": "Moderate Risk", "high": "High Risk"}
                st.markdown(
                    f'<div class="severity-banner {sev_cls}">'
                    f'<div style="font-size:2.5rem;">{sev_icons[sev]}</div>'
                    f'<div style="font-size:1.3rem; font-weight:700; color:#1e293b;">{sev_labels[sev]} — Waste Rate: {recs["waste_rate"]:.1f}%</div>'
                    f'<div style="font-size:0.9rem; color:#475569; margin-top:0.3rem;">Primary cause: <strong>{recs["waste_reason"]}</strong></div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

                # ── Summary ──────────────────────────────────────────────
                st.markdown(f"> {recs['summary']}")
                st.markdown('<hr class="sec">', unsafe_allow_html=True)

                # ── Cost Impact & Suggested Quantity ─────────────────────
                st.markdown("### Financial Impact & Purchase Optimization")
                f1, f2, f3 = st.columns(3)
                ci = recs["cost_impact"]
                with f1:
                    st.markdown(f'<div class="result-reg"><div class="result-value" style="color:#ef4444;">${ci["waste_cost"]:.2f}</div><div class="result-unit">Cost of Predicted Waste</div></div>', unsafe_allow_html=True)
                with f2:
                    st.markdown(
                        f'<div class="savings-card">'
                        f'<div class="savings-value">${ci["potential_monthly_savings"]:.2f}</div>'
                        f'<div class="savings-label">Potential Monthly Savings</div>'
                        f'<div style="font-size:0.75rem; color:#166534; margin-top:0.5rem;">Weekly: ${ci["potential_weekly_savings"]:.2f} | Annual: ${ci["potential_annual_savings"]:.2f}</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                with f3:
                    reduction_text = f"(reduce by {recs['reduction_kg']} kg)" if recs["reduction_kg"] > 0 else "(no change needed)"
                    st.markdown(
                        f'<div class="qty-suggestion">'
                        f'<div style="font-size:0.8rem; color:#1d4ed8; font-weight:600; text-transform:uppercase;">Suggested Purchase Quantity</div>'
                        f'<div style="font-size:2.2rem; font-weight:700; color:#1e3a5f;">{recs["suggested_quantity"]:.1f} kg</div>'
                        f'<div style="font-size:0.8rem; color:#64748b;">Current: {recs["current_quantity"]:.1f} kg {reduction_text}</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

                st.markdown('<hr class="sec">', unsafe_allow_html=True)

                # ── Food-Specific Tip ────────────────────────────────────
                st.markdown(
                    f'<div class="food-tip-box">'
                    f'<div style="font-size:0.9rem; font-weight:700; color:#92400e; margin-bottom:0.3rem;">🔬 Food-Specific Insight: {recs["food_name"]}</div>'
                    f'<div style="font-size:0.85rem; color:#78350f; line-height:1.5;">{recs["food_specific_tip"]}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

                # ── Primary Strategies ───────────────────────────────────
                st.markdown(f"### Recommended Strategies for _{recs['waste_reason']}_ Waste")
                for strat in recs["primary_strategies"]:
                    impact = strat["impact"]
                    steps_html = "".join(
                        f'<div class="action-step"><div class="action-num">{i}</div><div>{step}</div></div>'
                        for i, step in enumerate(strat.get("action_steps", []), 1)
                    )
                    card_html = (
                        f'<div class="rec-card rec-card-{impact}">'
                        f'<div class="rec-title">{strat["icon"]} {strat["title"]}</div>'
                        f'<div class="rec-desc">{strat["description"]}</div>'
                        f'{steps_html}'
                        f'<div class="expected-reduction">Expected: {strat["expected_reduction"]}</div>'
                        f'<div style="margin-top:0.6rem;">'
                        f'<span class="rec-badge badge-{impact}">{impact} impact</span>'
                        f'<span class="rec-badge" style="background:#f1f5f9;color:#475569;margin-left:0.4rem;">{strat["category"]}</span>'
                        f'</div></div>'
                    )
                    st.markdown(card_html, unsafe_allow_html=True)

                # ── Secondary Strategies (if any) ────────────────────────
                if recs["secondary_strategies"]:
                    st.markdown('<hr class="sec">', unsafe_allow_html=True)
                    st.markdown("### Secondary Risk — Additional Strategies")
                    st.caption("These address secondary waste causes that have notable probability.")
                    for sec in recs["secondary_strategies"]:
                        strat = sec["strategy"]
                        impact = strat["impact"]
                        steps_html = "".join(
                            f'<div class="action-step"><div class="action-num">{i}</div><div>{step}</div></div>'
                            for i, step in enumerate(strat.get("action_steps", []), 1)
                        )
                        st.markdown(f"**Secondary cause: {sec['reason']}** ({sec['probability']}% probability)")
                        card_html = (
                            f'<div class="rec-card rec-card-{impact}">'
                            f'<div class="rec-title">{strat["icon"]} {strat["title"]}</div>'
                            f'<div class="rec-desc">{strat["description"]}</div>'
                            f'{steps_html}'
                            f'<div class="expected-reduction">Expected: {strat["expected_reduction"]}</div>'
                            f'<div style="margin-top:0.6rem;">'
                            f'<span class="rec-badge badge-{impact}">{impact} impact</span>'
                            f'<span class="rec-badge" style="background:#f1f5f9;color:#475569;margin-left:0.4rem;">{strat["category"]}</span>'
                            f'</div></div>'
                        )
                        st.markdown(card_html, unsafe_allow_html=True)

                st.markdown('<hr class="sec">', unsafe_allow_html=True)

                # ── Contextual Insights ──────────────────────────────────
                st.markdown("### Contextual Insights")
                cx1, cx2, cx3 = st.columns(3)
                with cx1:
                    si = recs["seasonal_insight"]
                    st.markdown(
                        f'<div class="context-tip">'
                        f'<div class="context-tip-title">{si["icon"]} Seasonal — {recs["season"]}</div>'
                        f'<div class="context-tip-text">{si["insight"]}</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                with cx2:
                    di = recs["day_insight"]
                    st.markdown(
                        f'<div class="context-tip">'
                        f'<div class="context-tip-title">{di["icon"]} Day Pattern — {recs["day_of_week"]}</div>'
                        f'<div class="context-tip-text">{di["insight"]}</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                with cx3:
                    cti = recs["category_insight"]
                    st.markdown(
                        f'<div class="context-tip">'
                        f'<div class="context-tip-title">{cti["icon"]} Category — {recs["food_category"]}</div>'
                        f'<div class="context-tip-text">{cti["insight"]}</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

st.markdown("---")
st.markdown("<p style='text-align:center;color:#94a3b8;font-size:0.82rem;'>Food Waste Prediction & Recommendation System | ML Deployment | Regression + Classification + Recommendation Engine</p>", unsafe_allow_html=True)
