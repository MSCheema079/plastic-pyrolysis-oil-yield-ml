"""
Stage 3 – Hosted web application (frontend)
Prediction of liquid oil yield from thermal & catalytic pyrolysis of waste plastics.

Run locally:  streamlit run app.py
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import backend as be

st.set_page_config(page_title="Plastic Pyrolysis Oil-Yield Predictor", page_icon="🧪",
                   layout="wide")

BLUE, ORANGE, AQUA, YELLOW, VIOLET, RED, GREEN = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2", "#ec4647", "#008a17")
POLY_COL = {"HDPE": BLUE, "LDPE": AQUA, "PP": ORANGE, "PS": VIOLET, "PVC": YELLOW, "PET": RED}
GRID = "#ececec"

st.markdown("""
<style>
.block-container {padding-top: 1.6rem; max-width: 1250px;}
.hero {background: linear-gradient(120deg,#1f3864,#257de0); color: white; padding: 1.4rem 1.8rem;
       border-radius: 12px; margin-bottom: 1rem;}
.hero h1 {color: white; font-size: 2.0rem; margin: 0 0 .3rem 0;}
.hero p {color: #e6eefb; margin: 0; font-size: 1.05rem;}
.sec {border-left: 5px solid #257de0; padding-left: .7rem; margin: 1.6rem 0 .6rem 0;}
.sec h2 {margin: 0; font-size: 1.45rem;}
.interp {background: #f4f7fc; border: 1px solid #dbe5f5; border-radius: 8px; padding: .8rem 1rem;
         font-size: .96rem; line-height: 1.5;}
.big {font-size: 3.0rem; font-weight: 700; color: #1f3864; line-height: 1.1;}
.small {color: #666; font-size: .9rem;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Training the models on 263 pyrolysis experiments…")
def get_models():
    return be.train_all()


R = get_models()
df, final, base = R["df"], R["final"], R["baseline"]
M = R["metrics"].set_index("Model")
FIN = M.loc["Gradient Boosting – tuned (final)"]


def style(fig, h=380, xt=None, yt=None):
    fig.update_layout(template="simple_white", height=h, margin=dict(l=10, r=10, t=45, b=10),
                      font=dict(size=13), legend=dict(orientation="h", yanchor="top", y=-0.2, x=0),
                      hoverlabel=dict(bgcolor="white"))
    fig.update_xaxes(showgrid=True, gridcolor=GRID, title=xt)
    fig.update_yaxes(showgrid=True, gridcolor=GRID, title=yt)
    return fig


def section(title):
    st.markdown(f"<div class='sec'><h2>{title}</h2></div>", unsafe_allow_html=True)


def interp(text):
    import re
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    st.markdown(f"<div class='interp'>{text}</div>", unsafe_allow_html=True)


# =====================================================================
# HERO
# =====================================================================
st.markdown("""
<div class='hero'>
<h1>🧪 Plastic Pyrolysis Oil-Yield Predictor</h1>
<p>Machine-learning tool that predicts the liquid oil yield of thermal and catalytic pyrolysis
of waste plastics from feed composition and operating conditions.</p>
</div>""", unsafe_allow_html=True)
c = st.columns(4)
c[0].metric("Experiments in database", f"{len(df)}", f"from {df['paper_id'].nunique()} published studies",
            delta_color="off", delta_arrow="off")
c[1].metric("Final model", "Tuned GBR", "Gradient Boosting Regressor", delta_color="off", delta_arrow="off")
c[2].metric("Test R²", f"{FIN['Test R²']:.2f}", f"CV R² {FIN['CV R²']:.2f}", delta_color="off", delta_arrow="off")
c[3].metric("Typical error (RMSE)", f"± {FIN['Test RMSE']:.1f} wt %", f"MAE {FIN['Test MAE']:.1f} wt %",
            delta_color="off", delta_arrow="off")

# =====================================================================
# 1. INTRODUCTION & FEATURES
# =====================================================================
section("1. Introduction, system boundary and features")
left, right = st.columns([1.15, 1])
with left:
    st.markdown("""
**The engineering problem.** Pyrolysis converts waste plastics into fuel by heating them to
300–850 °C without oxygen. The polymer chains break by **free-radical scission** into
three products:

* **Liquid oil**: condensable C<sub>5</sub>–C<sub>20</sub> hydrocarbons; this is the valuable product.
* **Gas**: H<sub>2</sub> and C<sub>1</sub>–C<sub>4</sub>, which can be burned to heat the reactor.
* **Char**: coke, fillers and unconverted solid.

How the feed splits between these products depends non-linearly on the polymer mix,
temperature, heat transfer, catalyst and reactor. Running experiments for every waste stream is
slow and costly. This tool predicts the oil yield in milliseconds, so that operating windows
can be screened before any experiment is run.

**Key features of the tool**
* Process inputs with engineering units: feed composition (wt %), temperature (°C), heating
  rate (°C/min), particle size (mm), feed mass (g), catalyst and reactor type.
* **Live prediction** of oil yield from the trained backend model, with an uncertainty band,
  oil produced per tonne of feed, and a baseline-model comparison.
* **Applicability check**, which warns when inputs fall outside the range of the experiments
  the model was trained on.
* **Engineering analysis**: temperature and parameter sensitivity, polymer ranking, parity and
  residual plots, and feature importance. Each graph comes with a chemical-engineering
  interpretation.
""", unsafe_allow_html=True)
with right:
    st.markdown("**System boundary (control volume = pyrolysis reactor)**")
    st.graphviz_chart("""
digraph G {
  rankdir=LR; bgcolor="transparent"; node [fontname="Helvetica", fontsize=11];
  feed [label="Plastic feed\\nHDPE · LDPE · PP\\nPS · PVC · PET", shape=box, style="rounded,filled",
        fillcolor="#e8f0fc", color="#257de0"];
  n2 [label="N₂ (inert)", shape=box, style="rounded,filled", fillcolor="#f2f2f2", color="#999999"];
  cat [label="Catalyst\\n(optional)", shape=box, style="rounded,filled", fillcolor="#f2f2f2", color="#999999"];
  R [label="PYROLYSIS REACTOR\\n300–850 °C\\nbatch / fixed / fluidized\\nbed / tubular",
     shape=box, style="filled,bold", fillcolor="#1f3864", fontcolor="white", color="#1f3864",
     width=2.2, height=1.3];
  oil [label="Liquid oil  (ML target)", shape=box, style="rounded,filled", fillcolor="#fde3d5", color="#f47230", penwidth=2];
  gas [label="Gas  H₂, C₁–C₄", shape=box, style="rounded,filled", fillcolor="#f2f2f2", color="#999999"];
  char [label="Char / residue", shape=box, style="rounded,filled", fillcolor="#f2f2f2", color="#999999"];
  feed -> R; n2 -> R; cat -> R [style=dashed];
  R -> oil; R -> gas; R -> char;
  heat [label="Heat Q", shape=plaintext, fontcolor="#ec4647"]; heat -> R [color="#ec4647"];
}""")
    st.caption("Mass balance: oil + gas + char (+ HCl for PVC) ≈ 100 wt % of feed. "
               "Experiments that violated this balance by more than ±10 % were removed in Stage 2.")
    with st.expander("How the model was built (Stage 2 pipeline)"):
        st.markdown(f"""
1. **Data:** 315 literature experiments were cleaned to {len(df)} (text ranges parsed, mass-balance
   outliers and duplicates removed).
2. **Preprocessing:** median imputation with missing-value flags, log₁₀ of feed mass and particle
   size, standard scaling, and one-hot encoding of reactor type.
3. **Split:** 80/20, stratified on oil yield, with 5-fold cross-validation.
4. **Models:** Ridge (reference), default Random Forest (baseline), and tuned Random Forest and
   Gradient Boosting. The final model was chosen by the lowest cross-validation error.
""")

# =====================================================================
# 2. INPUTS
# =====================================================================
section("2. Process inputs")
i1, i2, i3 = st.columns([1.1, 1, 1])
with i1:
    st.markdown("**Feed composition (wt %)**")
    preset = st.selectbox("Load a typical feed", ["Mixed municipal plastic waste", "Pure HDPE",
                                                  "Pure PP", "Pure PS", "Packaging mix with PET",
                                                  "Custom"], index=0)
    presets = {"Mixed municipal plastic waste": dict(HDPE=35, LDPE=25, PP=25, PS=15, PVC=0, PET=0),
               "Pure HDPE": dict(HDPE=100, LDPE=0, PP=0, PS=0, PVC=0, PET=0),
               "Pure PP": dict(HDPE=0, LDPE=0, PP=100, PS=0, PVC=0, PET=0),
               "Pure PS": dict(HDPE=0, LDPE=0, PP=0, PS=100, PVC=0, PET=0),
               "Packaging mix with PET": dict(HDPE=20, LDPE=20, PP=20, PS=10, PVC=0, PET=30),
               "Custom": dict(HDPE=40, LDPE=20, PP=20, PS=20, PVC=0, PET=0)}
    p = presets[preset]
    a, b = st.columns(2)
    comp = {}
    for k, poly in enumerate(be.POLYMERS):
        col = a if k % 2 == 0 else b
        comp[poly] = col.number_input(f"{poly} (wt %)", 0.0, 100.0, float(p[poly]), 5.0,
                                      key=f"{preset}-{poly}")
    total = sum(comp.values())
    if total == 0:
        st.error("Enter at least one polymer.")
        st.stop()
    if abs(total - 100) > 0.01:
        st.info(f"Total = {total:.1f} wt %. The composition is normalised to 100 wt % automatically.")
with i2:
    st.markdown("**Operating conditions**")
    T = st.slider("Pyrolysis temperature (°C)", 300, 850, 500, 10)
    hr = st.slider("Heating rate (°C/min)", 1, 50, 10, 1)
    particle = st.select_slider("Particle size (mm)", [0.25, 0.5, 1, 2, 3, 5, 10, 20, 50], value=3)
    feed = st.select_slider("Feed mass per batch (g)", [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000],
                            value=20)
with i3:
    st.markdown("**Reactor & catalyst**")
    reactor = st.selectbox("Reactor type", be.REACTORS, index=0)
    catalyst = st.toggle("Catalyst used (e.g. zeolite, FCC)", value=False)
    st.markdown(
        "<div class='small'>Feed mass reflects the reactor scale: small charges (1–20 g) are "
        "laboratory reactors; 200–1000 g are bench or pilot scale, with slower heat-up and longer "
        "vapour residence times.</div>", unsafe_allow_html=True)

row = be.make_input(comp, T, hr, particle, feed, catalyst, reactor)

# =====================================================================
# 3. LIVE PREDICTION
# =====================================================================
section("3. Live model prediction")
pred = float(np.clip(final.predict(row)[0], 0, 100))
pred_b = float(np.clip(base.predict(row)[0], 0, 100))
rmse = FIN["Test RMSE"]
lo, hi = max(0, pred - rmse), min(100, pred + rmse)

p1, p2 = st.columns([1, 1.4])
with p1:
    st.markdown("<div class='small'>Predicted liquid oil yield</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='big'>{pred:.1f} wt %</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='small'>Likely range {lo:.0f}–{hi:.0f} wt % (± test RMSE)</div>",
                unsafe_allow_html=True)
    st.write("")
    m1, m2 = st.columns(2)
    m1.metric("Oil per tonne of feed", f"{pred * 10:.0f} kg")
    m2.metric("Gas + char (by difference)", f"{100 - pred:.1f} wt %")
    m1.metric("Baseline model (default RF)", f"{pred_b:.1f} wt %",
              f"{pred_b - pred:+.1f} vs final", delta_color="off", delta_arrow="off")
    for w in be.domain_warnings(row, df):
        st.warning(w)
with p2:
    fig = go.Figure()
    fig.add_bar(y=["Product split"], x=[pred], orientation="h", name="Liquid oil",
                marker_color=ORANGE, text=[f"Oil {pred:.0f} %"], textposition="inside",
                hovertemplate="Oil: %{x:.1f} wt %<extra></extra>")
    fig.add_bar(y=["Product split"], x=[100 - pred], orientation="h", name="Gas + char",
                marker_color="#b9c4d6", text=[f"Gas + char {100 - pred:.0f} %"], textposition="inside",
                hovertemplate="Gas + char: %{x:.1f} wt %<extra></extra>")
    fig.update_layout(barmode="stack", showlegend=False)
    style(fig, 150, "wt % of feed").update_xaxes(range=[0, 100])
    st.plotly_chart(fig, use_container_width=True)

    # dynamic engineering interpretation of the current prediction
    if T < 400:
        regime = ("**Low-temperature regime (&lt;400 °C):** the cracking rate is slow, and part of the "
                  "polymer leaves as heavy wax or stays as unconverted residue. Conversion is incomplete.")
    elif T <= 550:
        regime = ("**Primary-cracking regime (400–550 °C):** random chain scission produces mainly "
                  "C<sub>5</sub>–C<sub>20</sub> vapours, which condense to oil. This is normally the "
                  "window of maximum liquid yield.")
    elif T <= 700:
        regime = ("**Onset of secondary cracking (550–700 °C):** oil vapours crack further into "
                  "C<sub>1</sub>–C<sub>4</sub> gases before leaving the hot zone, so oil yield starts to fall.")
    else:
        regime = ("**Gas-dominant regime (&gt;700 °C):** vapour-phase secondary cracking and "
                  "aromatisation dominate. Gas and light aromatics increase at the expense of liquid oil.")
    f = row.iloc[0]
    notes = []
    if f["PET"] >= 20:
        notes.append(f"PET makes up {f['PET']:.0f} % of the feed. Its oxygen-containing ester groups form "
                     "CO, CO<sub>2</sub>, benzoic acid and char instead of hydrocarbon oil, which lowers the yield.")
    if f["PS"] >= 30:
        notes.append(f"PS makes up {f['PS']:.0f} % of the feed. Polystyrene depolymerises ('unzips') to "
                     "styrene monomer, which condenses easily, so PS-rich feeds give high oil yields.")
    if f["PVC"] > 0:
        notes.append("PVC releases HCl (dehydrochlorination at ≈300 °C). This is corrosive and "
                     "lowers the hydrocarbon yield.")
    if catalyst:
        notes.append("The catalyst's acid sites crack chains to lighter products and lower the "
                     "temperature needed, but over-cracking can turn oil into gas.")
    if feed >= 200:
        notes.append("A large feed mass (pilot scale) means slower heating and a longer vapour residence "
                     "time, which favours secondary cracking to gas.")
    interp(regime + ("<br><br>" + "<br>".join("• " + n for n in notes) if notes else ""))

# =====================================================================
# 4. ENGINEERING ANALYSIS
# =====================================================================
section("4. Engineering analysis and interpretation")
tabs = st.tabs(["🌡️ Temperature sensitivity", "🧬 Polymer effect", "⚙️ Operating parameters",
                "📈 Model performance", "🔍 Feature importance", "⚠️ Limitations"])

# ---- Temperature -------------------------------------------------------
with tabs[0]:
    Tg = np.arange(300, 851, 10)
    th = row.copy(); th["catalyst"] = 0
    ca = row.copy(); ca["catalyst"] = 1
    y_th = be.sweep(final, th, "T_C", Tg)
    y_ca = be.sweep(final, ca, "T_C", Tg)
    t1, t2 = st.columns(2)
    with t1:
        fig = go.Figure()
        fig.add_scatter(x=Tg, y=y_th, name="Thermal (no catalyst)", line=dict(color=BLUE, width=3),
                        hovertemplate="%{x} °C → %{y:.1f} wt %<extra>thermal</extra>")
        fig.add_scatter(x=Tg, y=y_ca, name="Catalytic", line=dict(color=ORANGE, width=3, dash="dash"),
                        hovertemplate="%{x} °C → %{y:.1f} wt %<extra>catalytic</extra>")
        fig.add_scatter(x=[T], y=[pred], mode="markers", name="Your conditions",
                        marker=dict(size=14, color="#1f3864", line=dict(color="white", width=2)))
        st.plotly_chart(style(fig, 380, "Temperature (°C)", "Predicted oil yield (wt %)")
                        .update_layout(title="Model: oil yield vs temperature for your feed"),
                        use_container_width=True)
    with t2:
        bins = pd.cut(df["T_C"], [249, 400, 450, 500, 550, 600, 700, 850])
        g = df.groupby(bins, observed=True)[["oil_yield", "gas_yield", "char_yield"]].mean()
        lab = ["≤400", "400–450", "450–500", "500–550", "550–600", "600–700", ">700"][:len(g)]
        fig = go.Figure()
        for colname, nm, colr in [("oil_yield", "Oil", ORANGE), ("gas_yield", "Gas", BLUE),
                                  ("char_yield", "Char", "#7a7a7a")]:
            fig.add_bar(x=lab, y=g[colname], name=nm, marker_color=colr,
                        hovertemplate=nm + ": %{y:.1f} wt %<extra>%{x} °C</extra>")
        fig.update_layout(barmode="group")
        st.plotly_chart(style(fig, 380, "Temperature band (°C)", "Mean measured yield (wt %)")
                        .update_layout(title="Data: measured product split by temperature"),
                        use_container_width=True)
    best_T = int(Tg[np.argmax(y_th)])
    n_low = int((df["T_C"] < 400).sum())
    n_low_p = df.loc[df["T_C"] < 400, "paper_id"].nunique()
    low_note = (f" Note: only {n_low} experiments from {n_low_p} studies were run below 400 °C, so the "
                "model's predictions in that region rest on few data and are less certain."
                if best_T < 400 else "")
    interp(f"""
**Interpretation.** For your feed, the model predicts maximum thermal oil yield at about
<b>{best_T} °C</b> ({y_th.max():.0f} wt %).{low_note} Above roughly 700 °C the yield falls clearly.
The measured data on the right show why. Up to 700 °C, oil stays at about
{g['oil_yield'].iloc[:-1].min():.0f}–{g['oil_yield'].iloc[:-1].max():.0f} wt %. Above 700 °C, the
<b>gas fraction jumps to {g['gas_yield'].iloc[-1]:.0f} wt % while oil drops to {g['oil_yield'].iloc[-1]:.0f} wt %</b>.
At these temperatures the oil vapours undergo <b>secondary cracking</b> (C–C scission in the vapour
phase) to C<sub>1</sub>–C<sub>4</sub> gases. Their rate constant follows Arrhenius behaviour,
k = A·e<sup>−Ea/RT</sup>, so it rises steeply with temperature.<br>
Char is highest below 450 °C ({g['char_yield'].iloc[:2].mean():.0f} wt % vs
{g['char_yield'].iloc[2:].mean():.0f} wt % above), because the polymer is not fully converted.
The catalytic curve is {'lower than' if y_ca.mean() < y_th.mean() else 'similar to or higher than'}
the thermal curve for this feed. Zeolite acid sites promote β-scission and over-cracking toward gas and
light aromatics, so their main benefit is lighter, higher-quality oil, not a larger amount of it.<br>
<i>The steps in the curve are expected: tree-based models give piece-wise constant predictions.</i>
""")

# ---- Polymer effect ----------------------------------------------------
with tabs[1]:
    rows_ = []
    for poly in be.POLYMERS:
        r_ = row.copy()
        for q in be.POLYMERS:
            r_[q] = 100.0 if q == poly else 0.0
        rows_.append(r_)
    pure = pd.concat(rows_, ignore_index=True)
    y_pure = final.predict(pure[be.FEATURES])
    order = np.argsort(-y_pure)
    fig = go.Figure(go.Bar(x=[be.POLYMERS[i] for i in order], y=y_pure[order],
                           marker_color=[POLY_COL[be.POLYMERS[i]] for i in order],
                           text=[f"{v:.0f}" for v in y_pure[order]], textposition="outside",
                           hovertemplate="Pure %{x}: %{y:.1f} wt % oil<extra></extra>"))
    style(fig, 380, None, "Predicted oil yield (wt %)").update_yaxes(range=[0, 105])
    fig.update_layout(title=f"Pure polymers at {T} °C, {reactor.lower()} reactor, "
                            f"{'catalytic' if catalyst else 'thermal'}")
    k1, k2 = st.columns([1.2, 1])
    with k1:
        st.plotly_chart(fig, use_container_width=True)
    with k2:
        interp("""
**Interpretation by polymer chemistry**<br>
• <b>PS</b>: its weak tertiary C–H bonds and the stable benzylic radical make it
<i>depolymerise</i> (unzip) to styrene monomer, which gives a very high liquid yield
at moderate temperature.<br>
• <b>PP</b>: every second carbon is tertiary, so radicals form easily and β-scission gives
branched C<sub>9</sub>–C<sub>15</sub> liquids. Oil yield is high.<br>
• <b>HDPE / LDPE</b>: linear (HDPE) or branched (LDPE) polyethylene cracks by <i>random</i>
scission, which needs higher temperature and gives waxy paraffins and olefins. LDPE's branches
make it crack slightly more easily than HDPE.<br>
• <b>PET</b>: an oxygen-containing polyester. Ester cleavage yields CO<sub>2</sub>, CO,
benzoic acid (which sublimes and blocks condensers) and char, so it gives the least
hydrocarbon oil.<br>
• <b>PVC</b>: loses ≈58 wt % as HCl and leaves a char-forming polyene, so its oil yield is low.
Only one PVC-rich run is in the database, so treat its prediction with caution.
""")

# ---- Operating parameters ---------------------------------------------
with tabs[2]:
    o1, o2, o3 = st.columns(3)
    hr_g = np.arange(1, 51, 1)
    ps_g = np.array([0.25, 0.5, 1, 2, 3, 5, 10, 20, 50])
    fm_g = np.array([1, 2, 5, 10, 20, 50, 100, 200, 500, 1000])
    y_hr = be.sweep(final, row, "HR_Cmin", hr_g)
    y_ps = be.sweep(final, row, "log_particle_mm", ps_g, np.log10)
    y_fm = be.sweep(final, row, "log_feed_g", fm_g, np.log10)
    for colx, x, y, nm, xt, cur, logx in [
        (o1, hr_g, y_hr, "Heating rate", "Heating rate (°C/min)", hr, False),
        (o2, ps_g, y_ps, "Particle size", "Particle size (mm, log scale)", particle, True),
        (o3, fm_g, y_fm, "Feed mass", "Feed mass (g, log scale)", feed, True)]:
        fig = go.Figure()
        fig.add_scatter(x=x, y=y, line=dict(color=BLUE, width=3), name=nm,
                        hovertemplate="%{x} → %{y:.1f} wt %<extra></extra>")
        cur_y = float(be.sweep(final, row, *{"Heating rate": ("HR_Cmin", [cur]),
                                               "Particle size": ("log_particle_mm", [cur], np.log10),
                                               "Feed mass": ("log_feed_g", [cur], np.log10)}[nm])[0])
        fig.add_scatter(x=[cur], y=[cur_y], mode="markers", marker=dict(size=13, color="#1f3864",
                        line=dict(color="white", width=2)), hovertemplate="Your setting<extra></extra>")
        style(fig, 300, xt, "Oil yield (wt %)").update_layout(title=nm, showlegend=False)
        if logx:
            fig.update_xaxes(type="log", tickvals=list(x), ticktext=[f"{v:g}" for v in x])
        colx.plotly_chart(fig, use_container_width=True)

    d_fm = y_fm[-1] - y_fm[0]
    d_ps = y_ps[-1] - y_ps[0]
    span_hr = y_hr.max() - y_hr.min()
    fm_txt = (f"For your conditions, predicted oil changes by <b>{d_fm:+.0f} wt %</b> from a 1 g to a 1 kg charge. "
              + ("This agrees with theory: larger, pilot-scale charges heat slowly and the vapours stay "
                 "longer in the hot zone, so secondary cracking to gas increases."
                 if d_fm < 0 else
                 "Theory expects larger charges to lose oil to secondary cracking. For this feed the data do "
                 "not show that, so the scale effect is weak here."))
    ps_txt = (f"Predicted change from 0.25 mm to 50 mm: <b>{d_ps:+.0f} wt %</b>. Theory: large particles have "
              "a high Biot number, so their centres lag the surface temperature, and volatiles released "
              "inside must cross hot outer layers, where they crack further. That should <i>lower</i> oil "
              "for large particles. ")
    if d_ps > 0:
        ps_txt += ("The model shows the opposite trend because of <b>confounding in the literature data</b>: "
                   "almost all fine-particle (≤1 mm) experiments come from one fluidized-bed study run at high "
                   "temperature, where most of the product leaves as gas. The low oil predicted for fine "
                   "particles reflects that study's conditions, not particle physics.")
    else:
        ps_txt += "The model trend agrees with this heat-transfer argument."
    hr_txt = (f"Across 1–50 °C/min, the prediction varies by only <b>{span_hr:.0f} wt %</b> with no consistent "
              "direction, so heating rate is a weak variable in this database. In theory, fast heating releases "
              "vapours quickly and sweeps them out before they over-crack. Most experiments here, however, "
              "are slow-pyrolysis runs (5–20 °C/min), where this effect is small.")
    interp("**Interpretation: heat and mass transfer.** Plastics are poor heat conductors "
           "(k ≈ 0.2–0.5 W m<sup>-1</sup> K<sup>-1</sup>), so reactor scale, particle size and heating rate "
           "control how fast the polymer reaches cracking temperature and how long vapours stay hot.<br>"
           f"• <b>Feed mass:</b> {fm_txt}<br>• <b>Particle size:</b> {ps_txt}<br>"
           f"• <b>Heating rate:</b> {hr_txt}<br>The dark dot marks your current setting.")

# ---- Model performance -------------------------------------------------
with tabs[3]:
    show = M.reset_index().copy()
    st.dataframe(show.style.format({c_: "{:.2f}" for c_ in show.columns if c_ != "Model"})
                 .highlight_min(subset=["CV RMSE", "Test RMSE"], color="#dde6f3"),
                 hide_index=True, use_container_width=True)
    q1, q2 = st.columns(2)
    with q1:
        which = st.radio("Parity plot for", ["Final model (tuned GB)", "Baseline (default RF)"],
                         horizontal=True)
        pte = R["pred_te"] if which.startswith("Final") else R["pred_te_base"]
        fig = go.Figure()
        fig.add_scatter(x=[0, 100, 100, 0], y=[-10, 90, 110, 10], fill="toself", mode="lines",
                        fillcolor="rgba(120,120,120,0.10)", line=dict(width=0), name="±10 wt % band",
                        hoverinfo="skip")
        fig.add_scatter(x=[0, 100], y=[0, 100], mode="lines", line=dict(color="#191919", width=1),
                        name="Perfect prediction", hoverinfo="skip")
        fig.add_scatter(x=R["y_te"], y=pte, mode="markers", name="Test experiments",
                        marker=dict(size=10, color=ORANGE if which.startswith("Final") else BLUE,
                                    line=dict(color="white", width=1)),
                        hovertemplate="Measured %{x:.1f} | Predicted %{y:.1f}<extra></extra>")
        style(fig, 400, "Measured oil yield (wt %)", "Predicted oil yield (wt %)")
        fig.update_xaxes(range=[0, 100]); fig.update_yaxes(range=[0, 100])
        st.plotly_chart(fig, use_container_width=True)
    with q2:
        res = R["y_te"].values - R["pred_te"]
        fig = go.Figure()
        fig.add_scatter(x=R["X_te"]["T_C"], y=res, mode="markers", marker=dict(size=10, color=ORANGE,
                        line=dict(color="white", width=1)), name="Residual",
                        hovertemplate="%{x} °C, residual %{y:.1f} wt %<extra></extra>")
        fig.add_hline(y=0, line=dict(color="#191919", width=1))
        style(fig, 400, "Temperature (°C)", "Residual: measured − predicted (wt %)")
        fig.update_layout(title="Residuals of final model vs temperature", showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    base_m = M.loc["Random Forest – default (baseline)"]
    interp(f"""
**What the numbers mean physically.**<br>
• <b>R² = {FIN['Test R²']:.2f}</b>: with only 12 inputs, the model explains about
{FIN['Test R²'] * 100:.0f} % of the variation in oil yield across {df['paper_id'].nunique()}
different laboratories and reactors.<br>
• <b>RMSE = {FIN['Test RMSE']:.1f} wt %</b>: for 1 tonne of plastic, a typical error is
±{FIN['Test RMSE'] * 10:.0f} kg of oil. This is good enough to <i>screen</i> conditions, not for a
final plant mass balance. <b>MAE = {FIN['Test MAE']:.1f} wt %</b>: half of the predictions are
within about 6 wt %.<br>
• <b>Baseline vs optimised:</b> tuning reduced the cross-validation RMSE from {base_m['CV RMSE']:.1f}
to {FIN['CV RMSE']:.1f} wt % and narrowed the train–CV gap (less overfitting). Ridge regression
performs worst because a straight line cannot follow the temperature optimum.<br>
• <b>Residuals</b> show no trend with temperature, so the model has no systematic bias with
temperature. About three-quarters of the points lie inside the ±10 wt % band. The few large misses
come from individual studies whose reported yields differ strongly from the rest of the database.
""")

# ---- Feature importance ------------------------------------------------
with tabs[4]:
    imp = R["importance"]
    fig = go.Figure(go.Bar(x=imp["importance"], y=imp["feature"], orientation="h",
                           marker_color=BLUE, error_x=dict(array=imp["std"], color="#999999"),
                           hovertemplate="%{y}: +%{x:.2f} wt % RMSE<extra></extra>"))
    style(fig, 440, "Increase in test RMSE when the input is shuffled (wt %)", None)
    fig.update_layout(title="Permutation feature importance (final model)")
    f1, f2 = st.columns([1.1, 1])
    with f1:
        st.plotly_chart(fig, use_container_width=True)
    with f2:
        interp("""
**Interpretation.** Permutation importance shuffles one input at a time and measures how much
the prediction error increases.<br>
1. <b>Feed mass (reactor scale)</b>: governs heat transfer and vapour residence time, and
therefore the extent of secondary cracking.<br>
2. <b>PET content</b>: introduces oxygen chemistry (CO<sub>2</sub>, benzoic acid, char), a
completely different decomposition pathway from polyolefins.<br>
3. <b>Temperature</b>: sets the primary and secondary cracking rates (Arrhenius).<br>
4. <b>Particle size</b>: intra-particle heat-transfer limitation.<br>
5. <b>PS and PP content</b>: unzipping (PS) and tertiary-carbon scission (PP) raise liquid yield.<br><br>
<b>Catalyst</b> and <b>reactor type</b> rank lower. Their effect is partly captured by feed mass,
and a yes/no catalyst flag cannot represent the large differences between catalysts
(ZSM-5, Y-zeolite, FCC, clays). This ranking agrees with pyrolysis theory: the
<i>thermal history of the vapour</i> and the <i>chemistry of the polymer</i> dominate the product split.
""")

# ---- Limitations -------------------------------------------------------
with tabs[5]:
    interp(f"""
**Applicability domain and limitations**<br>
• The model was trained on {len(df)} experiments covering {df['T_C'].min():.0f}–{df['T_C'].max():.0f} °C.
It is reliable for <b>interpolation</b> inside these conditions. The app warns you when your inputs
fall outside them.<br>
• <b>Lab-to-lab variability:</b> when whole studies were hidden from training (leave-papers-out test,
Stage 2), accuracy dropped sharply (R² ≈ 0). At the same temperature and feed, different reactors
report yields that differ by 20–50 wt %. The causes are variables that are <i>not recorded</i> in the
literature data: vapour residence time, condenser temperature, reactor geometry, and whether wax is
counted as oil.<br>
• PVC-rich and PET-rich feeds have very few experiments, so their predictions are uncertain.<br>
• The catalyst is represented only as yes/no. Catalyst type, acidity (Si/Al ratio) and
catalyst-to-plastic ratio would improve the catalytic predictions.<br>
• <b>Recommended use:</b> screening and comparing operating windows and feed mixes, before
confirming with experiments. It is not a substitute for detailed kinetic reactor design.
""")
    fig = go.Figure()
    for poly in be.POLYMERS:
        fig.add_bar(x=[poly], y=[(df[poly] >= 50).sum()], marker_color=POLY_COL[poly], name=poly,
                    hovertemplate="%{y} experiments with ≥50 % " + poly + "<extra></extra>")
    style(fig, 300, None, "Experiments with ≥50 wt % of polymer").update_layout(
        showlegend=False, title="Data coverage by dominant polymer")
    st.plotly_chart(fig, use_container_width=True)

st.divider()
st.caption("ML course project – Stage 3 | Muhammad Saad Cheema | Data: 315 published pyrolysis "
           "experiments (1996–2020) | Backend: scikit-learn Gradient Boosting · Frontend: Streamlit | "
           "Code: github.com/MSCheema079/plastic-pyrolysis-oil-yield-ml")
