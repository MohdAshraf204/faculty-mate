import gradio as gr
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

# Configuration

THEORY_SUBJECTS = ["SE", "FSWD", "AI", "MC", "CN"]
LAB_SUBJECTS = ["SE", "FSWD", "AI"]

THEORY_PASS = 40      # 40 % of 100
LAB_PASS = 38        # 50 % of 75
MAX_OVERALL = 725      # 5×100 + 3×75
ATTENDANCE_THRESH = 75

PAL = {
    "pri":       "#2563EB",
    "pri_lt":    "#60A5FA",
    "sec":       "#10B981",
    "sec_lt":    "#6EE7B7",
    "warn":      "#F59E0B",
    "danger":    "#EF4444",
    "danger_lt": "#FCA5A5",
    "text":      "#1E293B",
    "muted":     "#64748B",
    "pass":      "#10B981",
    "fail":      "#EF4444",
}

sns.set_theme(style="whitegrid", font_scale=1.05)

# Data processing

def _read_file(path):
    if path is None:
        return None
    path = str(path)
    try:
        return pd.read_csv(path) if path.endswith(".csv") else pd.read_excel(path)
    except Exception:
        return None


def process_section(path, section_label):
    df = _read_file(path)
    if df is None:
        return None

    df["Roll No"] = df["Roll No"].astype(str).str.strip()
    df["Section"] = section_label
    num_cols = df.select_dtypes(include=[np.number]).columns
    df[num_cols] = df[num_cols].fillna(0)

    for s in THEORY_SUBJECTS:
        avg = (df[f"CIE-1 {s}"] + df[f"CIE-2 {s}"]) / 2.0
        df[f"T_Avg_{s}"] = avg
        df[f"T_Total_{s}"] = avg + df[f"SEE {s}"]
        df[f"T_Pass_{s}"] = df[f"T_Total_{s}"] >= THEORY_PASS

    for s in LAB_SUBJECTS:
        best = np.maximum(df[f"Lab1 {s}"], df[f"Lab2 {s}"])
        df[f"L_Best_{s}"] = best
        df[f"L_Total_{s}"] = best + df[f"Lab External {s}"]
        df[f"L_Pass_{s}"] = df[f"L_Total_{s}"] >= LAB_PASS

    df["Theory_Sum"] = sum(df[f"T_Total_{s}"] for s in THEORY_SUBJECTS)
    df["Lab_Sum"] = sum(df[f"L_Total_{s}"] for s in LAB_SUBJECTS)
    df["Grand_Total"] = df["Theory_Sum"] + df["Lab_Sum"]
    df["Overall_Pct"] = (df["Grand_Total"] / MAX_OVERALL) * 100

    df["Theory_Pass_N"] = sum(df[f"T_Pass_{s}"].astype(int) for s in THEORY_SUBJECTS)
    df["Lab_Pass_N"] = sum(df[f"L_Pass_{s}"].astype(int) for s in LAB_SUBJECTS)
    df["All_Clear"] = (df["Theory_Pass_N"] == 5) & (df["Lab_Pass_N"] == 3)
    return df


def run_pipeline(fa, fb, fc):
    frames = []
    for path, label in [(fa, "CSD-A"), (fb, "CSD-B"), (fc, "CSD-C")]:
        d = process_section(path, label)
        if d is not None:
            frames.append(d)
    if not frames:
        return None, []
    master = pd.concat(frames, ignore_index=True)
    return master, sorted(master["Section"].unique().tolist())

 # Chart helpers  (matplotlib / seaborn → gr.Plot)

def _finish(fig):
    fig.tight_layout()
    return fig


def chart_attendance_pie(pct):
    fig, ax = plt.subplots(figsize=(4, 4))
    sizes = [pct, 100 - pct]
    colors = [PAL["sec"], PAL["danger_lt"]]
    wedges, texts, autotexts = ax.pie(
        sizes, labels=["Attended", "Missed"], colors=colors,
        autopct="%1.1f%%", startangle=90, explode=(0.04, 0),
        textprops={"fontsize": 11, "fontweight": "bold"},
    )
    ax.set_title("Attendance Breakdown", fontsize=14, fontweight="bold", pad=14)
    return _finish(fig)


def chart_vertical_compare(v1, v2, l1, l2, title, c1=None, c2=None):
    c1 = c1 or PAL["pri"]
    c2 = c2 or PAL["pri_lt"]
    fig, ax = plt.subplots(figsize=(4.5, 4))
    cats = [l1, l2]
    vals = [v1, v2]
    bars = ax.bar(cats, vals, color=[c1, c2], width=0.48,
                  edgecolor="white", linewidth=1.5, zorder=3)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1,
                f"{v:.1f}", ha="center", va="bottom", fontweight="bold", fontsize=12)
    diff = v2 - v1
    if abs(diff) > 0.5:
        sym = "▲" if diff > 0 else "▼"
        col = PAL["sec"] if diff > 0 else PAL["danger"]
        ax.text(1, max(vals) * 1.12, f"{sym} {abs(diff):.1f}",
                ha="center", fontsize=12, fontweight="bold", color=col)
    ax.set_ylabel("Total Marks", fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_ylim(0, max(vals) * 1.25 if max(vals) > 0 else 10)
    return _finish(fig)


def chart_h_bar(subjects, values, max_val, title, color):
    fig, ax = plt.subplots(figsize=(5, max(2.8, len(subjects) * 0.7 + 1.2)))
    y = np.arange(len(subjects))
    bars = ax.barh(y, values, color=color, height=0.48, edgecolor="white", linewidth=1, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(subjects, fontsize=11)
    ax.set_xlim(0, max_val * 1.18)
    ax.set_xlabel("Marks", fontsize=10)
    ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
    for b, v in zip(bars, values):
        ax.text(b.get_width() + max_val * 0.02,
                b.get_y() + b.get_height() / 2,
                f"{v:.0f}", va="center", fontweight="bold", fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return _finish(fig)


def chart_totals_threshold(subjects, totals, threshold, max_val, title):
    fig, ax = plt.subplots(figsize=(6, max(3, len(subjects) * 0.75 + 1.2)))
    y = np.arange(len(subjects))
    colors = [PAL["pass"] if t >= threshold else PAL["fail"] for t in totals]
    bars = ax.barh(y, totals, color=colors, height=0.5, edgecolor="white", linewidth=1, zorder=3)
    ax.axvline(x=threshold, color=PAL["danger"], ls="--", lw=2, label=f"Pass = {threshold}", zorder=4)
    ax.set_yticks(y)
    ax.set_yticklabels(subjects, fontsize=11)
    ax.set_xlim(0, max_val * 1.15)
    ax.set_xlabel("Total Marks", fontsize=10)
    ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
    ax.legend(fontsize=10, loc="lower right")
    for b, v in zip(bars, totals):
        ax.text(b.get_width() + max_val * 0.015,
                b.get_y() + b.get_height() / 2,
                f"{v:.1f}", va="center", fontweight="bold", fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return _finish(fig)


def chart_section_donut(above, below, n_above, n_below):
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    sizes = [above, below] if (above + below) > 0 else [1, 0]
    labels = [f"≥75 % ({n_above})", f"<75 % ({n_below})"]
    colors = [PAL["sec"], PAL["danger"]]
    wedges, texts, autos = ax.pie(
        sizes, labels=labels, colors=colors,
        autopct="%1.1f%%", startangle=90, pctdistance=0.78,
        textprops={"fontsize": 10, "fontweight": "bold"},
        wedgeprops={"width": 0.42, "edgecolor": "white", "linewidth": 2},
    )
    ax.text(0, 0, f"{above:.0f}%\nCompliant", ha="center", va="center",
            fontsize=13, fontweight="bold", color=PAL["text"])
    ax.set_title("Attendance Health", fontsize=14, fontweight="bold", pad=14)
    return _finish(fig)


def chart_pass_fail(passed, failed):
    fig, ax = plt.subplots(figsize=(4.5, 4))
    cats = ["All Clear", "Has Backlogs"]
    vals = [passed, failed]
    bars = ax.bar(cats, vals, color=[PAL["pass"], PAL["fail"]],
                  width=0.5, edgecolor="white", linewidth=1.5, zorder=3)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.4,
                str(int(v)), ha="center", va="bottom", fontweight="bold", fontsize=14)
    ax.set_ylabel("Students", fontsize=11)
    ax.set_title("Pass / Fail Distribution", fontsize=13, fontweight="bold", pad=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    top = max(vals) if max(vals) > 0 else 10
    ax.set_ylim(0, top * 1.2)
    return _finish(fig)


# KPI HTML card

def _kpi(label, value, color=PAL["pri"]):
    return (
        f'<div style="background:linear-gradient(135deg,{color}14,{color}08);'
        f'border-left:4px solid {color};border-radius:10px;padding:18px 22px;text-align:center;min-width:140px;">'
        f'<div style="font-size:12px;color:{PAL["muted"]};text-transform:uppercase;letter-spacing:1px;margin-bottom:4px;">{label}</div>'
        f'<div style="font-size:26px;font-weight:800;color:{color};">{value}</div></div>'
    )


# ---------------------------------------------------------------------------
# Gradio app
# ---------------------------------------------------------------------------

def build():
    custom_css = """
    footer {display:none!important}
    .kpi-row {gap:14px!important}
    """
    custom_theme = gr.themes.Soft(primary_hue="blue", secondary_hue="emerald", neutral_hue="slate")

    with gr.Blocks(title="CSD Faculty Dashboard") as app:

        master_state = gr.State(None)
        sections_state = gr.State([])

        # ==================================================================
        # UPLOAD SCREEN
        # ==================================================================
        with gr.Column(visible=True) as scr_upload:
            gr.HTML(
                '<div style="text-align:center;padding:40px 0 10px">'
                '<h1 style="font-size:38px;font-weight:800;color:#1E293B;margin:0">Faculty Mate</h1>'
                '<p style="color:#64748B;font-size:16px;max-width:560px;margin:8px auto 0">'
                "Upload section data files to generate comprehensive academic analytics "
                "for the Computer Science Department</p></div>"
            )
            gr.HTML(
                '<div style="background:#EFF6FF;border:1px solid #BFDBFE;border-radius:10px;'
                'padding:12px 20px;margin:12px auto 22px;max-width:620px;text-align:center">'
                '<span style="color:#2563EB;font-weight:600">Upload 1, 2, or all 3 section files '
                "(CSV or Excel)</span></div>"
            )

            with gr.Row(equal_height=True):
                with gr.Column():
                    gr.HTML('<p style="text-align:center;font-weight:700;font-size:18px;color:#2563EB;margin-bottom:4px">Section A</p>')
                    file_a = gr.File(label="CSD-A Data File", file_types=[".csv", ".xlsx", ".xls"], type="filepath")
                with gr.Column():
                    gr.HTML('<p style="text-align:center;font-weight:700;font-size:18px;color:#10B981;margin-bottom:4px">Section B</p>')
                    file_b = gr.File(label="CSD-B Data File", file_types=[".csv", ".xlsx", ".xls"], type="filepath")
                with gr.Column():
                    gr.HTML('<p style="text-align:center;font-weight:700;font-size:18px;color:#F59E0B;margin-bottom:4px">Section C</p>')
                    file_c = gr.File(label="CSD-C Data File", file_types=[".csv", ".xlsx", ".xls"], type="filepath")

            analyze_btn = gr.Button("Analyze Data", variant="primary", size="lg")
            upload_err = gr.HTML(visible=False)

        # ==================================================================
        # DASHBOARD SCREEN
        # ==================================================================
        with gr.Column(visible=False) as scr_dash:
            gr.HTML(
                '<div style="background:linear-gradient(#1E293B,#334155);color:#fff;'
                'padding:20px 28px;border-radius:12px;margin-bottom:18px;display:flex;'
                'justify-content:space-between;align-items:center">'
                "<div><h2 style='margin:0;font-size:24px;font-weight:700;color:#fff'>FacultyMate</h2>"
                "<p style='margin:4px 0 0;color:#94A3B8;font-size:14px'>Academic Performance Analytics</p></div></div>"
            )
            back_btn = gr.Button("Back to Upload", variant="secondary", size="sm")

            with gr.Tabs():
                # ──────────────── SECTION OVERVIEW ────────────────
                with gr.Tab("Section Overview"):
                    sec_dd = gr.Dropdown(label="Select Section", choices=[], interactive=True)

                    with gr.Row(elem_classes="kpi-row"):
                        k_risk  = gr.HTML()
                        k_tavg  = gr.HTML()
                        k_lavg  = gr.HTML()
                        k_oavg  = gr.HTML()

                    with gr.Row():
                        plt_donut = gr.Plot(label="Attendance Health")
                        plt_pf    = gr.Plot(label="Pass / Fail Distribution")

                    gr.HTML('<h3 style="margin-top:18px;color:#1E293B">Top 10 Leaderboard</h3>')
                    tbl_top10 = gr.Dataframe(
                        headers=["Rank", "Name", "Roll No", "Score (%)"],
                        interactive=False, wrap=True,
                    )

                # ──────────────── STUDENT DASHBOARD ────────────────
                with gr.Tab("Student Dashboard"):
                    with gr.Row():
                        stu_search = gr.Textbox(label="Search by Roll Number",
                                                placeholder="e.g. 160923750001", scale=3)
                        search_btn = gr.Button("Search", variant="primary", scale=1)

                    stu_err = gr.HTML(visible=False)

                    with gr.Column(visible=False) as stu_panel:
                        stu_header = gr.HTML()

                        with gr.Row(elem_classes="kpi-row"):
                            sk_overall = gr.HTML()
                            sk_att     = gr.HTML()
                            sk_theory  = gr.HTML()
                            sk_lab     = gr.HTML()

                        gr.HTML('<h3 style="margin-top:20px;color:#1E293B;border-bottom:2px solid #E2E8F0;padding-bottom:6px">Theory Performance</h3>')
                        with gr.Row():
                            plt_t_prog = gr.Plot(label="CIE-1 vs CIE-2 Aggregate")
                        with gr.Row():
                            plt_cie1 = gr.Plot(label="CIE-1 Subject Breakdown")
                            plt_cie2 = gr.Plot(label="CIE-2 Subject Breakdown")
                        with gr.Row():
                            plt_t_tot = gr.Plot(label="Final Theory Totals vs Pass Threshold")

                        gr.HTML('<h3 style="margin-top:20px;color:#1E293B;border-bottom:2px solid #E2E8F0;padding-bottom:6px">Lab Performance</h3>')
                        with gr.Row():
                            plt_l_prog = gr.Plot(label="Lab Int 1 vs Lab Int 2 Aggregate")
                        with gr.Row():
                            plt_lab1 = gr.Plot(label="Lab Internal 1 Breakdown")
                            plt_lab2 = gr.Plot(label="Lab Internal 2 Breakdown")
                        with gr.Row():
                            plt_l_tot = gr.Plot(label="Final Lab Totals vs Pass Threshold")

                        gr.HTML('<h3 style="margin-top:20px;color:#1E293B;border-bottom:2px solid #E2E8F0;padding-bottom:6px">Attendance</h3>')
                        with gr.Row():
                            plt_att = gr.Plot(label="Attendance Breakdown")

        # ==================================================================
        # CALLBACKS
        # ==================================================================

        def on_analyze(fa, fb, fc):
            if fa is None and fb is None and fc is None:
                return (
                    gr.update(visible=True), gr.update(visible=False),
                    None, [],
                    gr.update(visible=True,
                              value='<p style="color:#EF4444;text-align:center;padding:10px">'
                                    'Please upload at least one file.</p>'),
                    gr.update(choices=[]),
                )
            master, secs = run_pipeline(fa, fb, fc)
            if master is None:
                return (
                    gr.update(visible=True), gr.update(visible=False),
                    None, [],
                    gr.update(visible=True,
                              value='<p style="color:#EF4444;text-align:center;padding:10px">'
                                    'Could not process the files. Check format.</p>'),
                    gr.update(choices=[]),
                )
            return (
                gr.update(visible=False), gr.update(visible=True),
                master, secs,
                gr.update(visible=False),
                gr.update(choices=secs, value=secs[0]),
            )

        def on_back():
            return gr.update(visible=True), gr.update(visible=False)

        # ---- section overview ----
        def on_section(sec, data):
            empty = _kpi("—", "—", PAL["muted"])
            blank = [empty] * 4 + [None, None, pd.DataFrame()]
            if data is None or sec is None:
                return blank

            df = data[data["Section"] == sec]
            if df.empty:
                return blank

            n = len(df)
            at_risk = int((df["Attendance %"] < ATTENDANCE_THRESH).sum())
            safe = n - at_risk

            tavg = df["Theory_Sum"].mean() / 5
            lavg = df["Lab_Sum"].mean() / 3
            oavg = df["Overall_Pct"].mean()

            passed = int(df["All_Clear"].sum())
            failed = n - passed

            top = df.nlargest(10, "Overall_Pct")[["Student Name", "Roll No", "Overall_Pct"]].copy()
            top["Overall_Pct"] = top["Overall_Pct"].round(1)
            top.insert(0, "Rank", range(1, len(top) + 1))
            top.columns = ["Rank", "Name", "Roll No", "Score (%)"]

            above_pct = safe / n * 100 if n else 0
            below_pct = at_risk / n * 100 if n else 0

            plt.close("all")
            return [
                _kpi("At-Risk Students", f"{at_risk} / {n}", PAL["danger"]),
                _kpi("Avg Theory (per subj)", f"{tavg:.1f} / 100", PAL["pri"]),
                _kpi("Avg Lab (per subj)", f"{lavg:.1f} / 75", PAL["sec"]),
                _kpi("Section Average", f"{oavg:.1f}%", PAL["warn"]),
                chart_section_donut(above_pct, below_pct, safe, at_risk),
                chart_pass_fail(passed, failed),
                top,
            ]

        # ---- student search ----
        STUDENT_OUTS_N = 16          # error + panel + header + 4 kpi + 9 charts

        def _student_err(msg):
            return (
                [gr.update(visible=True,
                           value=f'<p style="color:#EF4444;padding:10px">{msg}</p>'),
                 gr.update(visible=False)]
                + [""] * 5 + [None] * 9
            )

        def on_student(roll, data):
            if data is None:
                return _student_err("No data loaded.")
            roll = str(roll).strip()
            row = data[data["Roll No"] == roll]
            if row.empty:
                return _student_err(f'Roll Number "{roll}" not found.')

            s = row.iloc[0]
            plt.close("all")

            header = (
                f'<div style="background:linear-gradient(135deg,{PAL["pri"]}14,{PAL["pri"]}08);'
                f'border-left:4px solid {PAL["pri"]};border-radius:10px;padding:14px 22px;margin-bottom:8px">'
                f'<span style="font-size:22px;font-weight:800;color:{PAL["text"]}">{s["Student Name"]}</span>'
                f'<span style="font-size:14px;color:{PAL["muted"]};margin-left:14px">'
                f'Roll No: {s["Roll No"]}  |  Section: {s["Section"]}</span></div>'
            )

            opct = s["Overall_Pct"]
            att  = s["Attendance %"]
            tp   = int(s["Theory_Pass_N"])
            lp   = int(s["Lab_Pass_N"])

            oc = PAL["sec"] if opct >= 50 else (PAL["warn"] if opct >= 35 else PAL["danger"])
            ac = PAL["sec"] if att >= 75 else PAL["danger"]
            tc = PAL["sec"] if tp == 5 else (PAL["warn"] if tp >= 3 else PAL["danger"])
            lc = PAL["sec"] if lp == 3 else (PAL["warn"] if lp >= 2 else PAL["danger"])

            # --- theory ---
            cie1 = [float(s[f"CIE-1 {x}"]) for x in THEORY_SUBJECTS]
            cie2 = [float(s[f"CIE-2 {x}"]) for x in THEORY_SUBJECTS]
            t_tots = [float(s[f"T_Total_{x}"]) for x in THEORY_SUBJECTS]

            fig_tp = chart_vertical_compare(
                sum(cie1), sum(cie2),
                "CIE-1\nAggregate", "CIE-2\nAggregate",
                "Theory Internal Progress",
            )
            fig_c1 = chart_h_bar(THEORY_SUBJECTS, cie1, 40, "CIE-1 Marks (max 40)", PAL["pri"])
            fig_c2 = chart_h_bar(THEORY_SUBJECTS, cie2, 40, "CIE-2 Marks (max 40)", PAL["pri_lt"])
            fig_tt = chart_totals_threshold(
                THEORY_SUBJECTS, t_tots, THEORY_PASS, 100,
                "Theory Final Totals vs Pass Line (40)",
            )

            # --- lab ---
            l1 = [float(s[f"Lab1 {x}"]) for x in LAB_SUBJECTS]
            l2 = [float(s[f"Lab2 {x}"]) for x in LAB_SUBJECTS]
            l_tots = [float(s[f"L_Total_{x}"]) for x in LAB_SUBJECTS]

            fig_lp = chart_vertical_compare(
                sum(l1), sum(l2),
                "Lab Int 1\nAggregate", "Lab Int 2\nAggregate",
                "Lab Internal Progress", PAL["sec"], PAL["sec_lt"],
            )
            fig_l1 = chart_h_bar(LAB_SUBJECTS, l1, 25, "Lab Internal 1 (max 25)", PAL["sec"])
            fig_l2 = chart_h_bar(LAB_SUBJECTS, l2, 25, "Lab Internal 2 (max 25)", PAL["sec_lt"])
            fig_lt = chart_totals_threshold(
                LAB_SUBJECTS, l_tots, LAB_PASS, 75,
                "Lab Final Totals vs Pass Line (30)",
            )

            fig_at = chart_attendance_pie(att)

            return [
                gr.update(visible=False),
                gr.update(visible=True),
                header,
                _kpi("Overall Score", f"{opct:.1f}%", oc),
                _kpi("Attendance", f"{att}%", ac),
                _kpi("Theory Passed", f"{tp} / 5", tc),
                _kpi("Lab Passed", f"{lp} / 3", lc),
                fig_tp, fig_c1, fig_c2, fig_tt,
                fig_lp, fig_l1, fig_l2, fig_lt,
                fig_at,
            ]

        # ---- wiring ----
        analyze_btn.click(
            on_analyze,
            inputs=[file_a, file_b, file_c],
            outputs=[scr_upload, scr_dash, master_state, sections_state, upload_err, sec_dd],
        ).then(
            on_section,
            inputs=[sec_dd, master_state],
            outputs=[k_risk, k_tavg, k_lavg, k_oavg, plt_donut, plt_pf, tbl_top10],
        )

        back_btn.click(on_back, outputs=[scr_upload, scr_dash])

        sec_dd.change(
            on_section,
            inputs=[sec_dd, master_state],
            outputs=[k_risk, k_tavg, k_lavg, k_oavg, plt_donut, plt_pf, tbl_top10],
        )

        stu_outs = [
            stu_err, stu_panel, stu_header,
            sk_overall, sk_att, sk_theory, sk_lab,
            plt_t_prog, plt_cie1, plt_cie2, plt_t_tot,
            plt_l_prog, plt_lab1, plt_lab2, plt_l_tot,
            plt_att,
        ]

        search_btn.click(on_student, inputs=[stu_search, master_state], outputs=stu_outs)
        stu_search.submit(on_student, inputs=[stu_search, master_state], outputs=stu_outs)

    return app


if __name__ == "__main__":
    build().launch(
        theme=gr.themes.Soft(primary_hue="blue", secondary_hue="emerald", neutral_hue="slate"),
        css="""
        footer {display:none!important}
        .kpi-row {gap:14px!important}
        """,
    )
