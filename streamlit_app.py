from __future__ import annotations

import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import confusion_matrix

from src.ga_soil_quality import FEATURE_COLUMNS, GAConfig, SoilQualityGA

ROOT_DIR = Path(__file__).resolve().parent
DATA_PATH = ROOT_DIR / "data" / "Soil-Climate-data.csv"
OUTPUT_DIR = ROOT_DIR / "outputs"

SLIDES = [
    "Kapak",
    "Projeye Giris",
    "Icindekiler",
    "Veri ve Problem Tanimi",
    "Gen ve Kromozom Yapisi",
    "Genetik Algoritma Akisi",
    "Nesiller Boyunca Evrim",
    "En Iyi Cozum",
    "Detayli Sonuc Yorumu",
    "Sonuc ve Savunma Notlari",
]


st.set_page_config(
    page_title="GA Proje Sunumu",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&family=Fraunces:opsz,wght@9..144,600;9..144,700&display=swap');

        :root {
            --bg: #f3efe7;
            --paper: rgba(255, 252, 247, 0.88);
            --paper-strong: rgba(255, 255, 255, 0.96);
            --ink: #132238;
            --muted: #546274;
            --accent: #0d6b63;
            --accent-soft: #d8f0eb;
            --accent-2: #b35c2e;
            --line: rgba(19, 34, 56, 0.10);
            --shadow: 0 16px 50px rgba(19, 34, 56, 0.10);
            --radius-xl: 28px;
            --radius-lg: 22px;
            --radius-md: 16px;
        }

        html, body, [class*="css"]  {
            font-family: "Manrope", sans-serif;
        }

        .stApp {
            background:
                radial-gradient(circle at 10% 12%, rgba(13, 107, 99, 0.16), transparent 26%),
                radial-gradient(circle at 88% 10%, rgba(179, 92, 46, 0.13), transparent 20%),
                linear-gradient(180deg, #f8f4ec 0%, #efe7db 100%);
            color: var(--ink);
        }

        .stApp::before {
            content: "";
            position: fixed;
            inset: 0;
            pointer-events: none;
            background-image:
                linear-gradient(rgba(19, 34, 56, 0.03) 1px, transparent 1px),
                linear-gradient(90deg, rgba(19, 34, 56, 0.03) 1px, transparent 1px);
            background-size: 32px 32px;
            mask-image: linear-gradient(180deg, rgba(0,0,0,0.18), rgba(0,0,0,0.02));
        }

        .block-container {
            padding-top: 1.2rem;
            padding-bottom: 2rem;
            max-width: 1320px;
        }

        section[data-testid="stSidebar"] {
            background:
                linear-gradient(180deg, rgba(14, 32, 49, 0.96) 0%, rgba(16, 44, 64, 0.98) 100%);
            border-right: 1px solid rgba(255, 255, 255, 0.08);
        }

        section[data-testid="stSidebar"] * {
            color: #f8fafc !important;
        }

        .stSelectbox label, .stSlider label {
            color: #d9e6ef !important;
            font-weight: 700;
        }

        .hero-shell,
        .surface-card,
        .note-card,
        .metric-card,
        .agenda-card,
        .question-card {
            border: 1px solid var(--line);
            box-shadow: var(--shadow);
            background: var(--paper);
            backdrop-filter: blur(14px);
        }

        .hero-shell {
            border-radius: var(--radius-xl);
            padding: 1.7rem 1.8rem 1.55rem 1.8rem;
            background:
                linear-gradient(135deg, rgba(255,255,255,0.98) 0%, rgba(242,249,247,0.95) 48%, rgba(252,244,238,0.94) 100%);
        }

        .surface-card {
            border-radius: var(--radius-lg);
            padding: 1.2rem 1.25rem;
        }

        .note-card {
            border-radius: var(--radius-md);
            padding: 1rem 1.05rem;
            height: 100%;
        }

        .metric-card {
            border-radius: 20px;
            padding: 1rem 1.05rem 0.95rem 1.05rem;
            min-height: 132px;
            background: var(--paper-strong);
        }

        .agenda-card {
            border-radius: 22px;
            padding: 1.15rem 1.1rem;
            min-height: 168px;
            background: rgba(255, 253, 249, 0.95);
        }

        .question-card {
            border-radius: 20px;
            padding: 1.05rem 1.05rem 1rem 1.05rem;
            min-height: 170px;
            background: rgba(255, 253, 249, 0.92);
        }

        .eyebrow {
            color: var(--accent);
            text-transform: uppercase;
            letter-spacing: 0.12em;
            font-size: 0.82rem;
            font-weight: 800;
            margin-bottom: 0.55rem;
        }

        .hero-title {
            color: var(--ink);
            font-family: "Fraunces", serif;
            font-size: 3rem;
            line-height: 1.02;
            font-weight: 700;
            margin: 0 0 0.85rem 0;
        }

        .hero-subtitle {
            color: var(--muted);
            font-size: 1.08rem;
            line-height: 1.75;
            margin: 0;
            max-width: 920px;
        }

        .chip-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.55rem;
            margin-top: 1rem;
        }

        .chip {
            display: inline-flex;
            align-items: center;
            border-radius: 999px;
            border: 1px solid rgba(13, 107, 99, 0.18);
            background: rgba(216, 240, 235, 0.92);
            color: #0b5b54;
            padding: 0.38rem 0.82rem;
            font-size: 0.83rem;
            font-weight: 700;
        }

        .hero-thesis {
            border-radius: 22px;
            background: linear-gradient(160deg, rgba(13,107,99,0.10), rgba(179,92,46,0.08));
            border: 1px solid rgba(13, 107, 99, 0.14);
            padding: 1.05rem 1.1rem;
            margin-top: 1.2rem;
        }

        .hero-thesis-title,
        .section-title,
        .metric-title,
        .agenda-title,
        .question-title {
            color: var(--ink);
            font-weight: 800;
        }

        .hero-thesis-title,
        .section-title {
            font-size: 1.02rem;
            margin-bottom: 0.35rem;
        }

        .hero-thesis-text,
        .section-text,
        .question-text {
            color: var(--muted);
            font-size: 0.98rem;
            line-height: 1.7;
            margin: 0;
        }

        .metric-kicker {
            color: #6b7280;
            font-size: 0.80rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            font-weight: 800;
            margin-bottom: 0.45rem;
        }

        .metric-value {
            color: var(--ink);
            font-size: 2rem;
            line-height: 1;
            font-weight: 800;
            margin-bottom: 0.35rem;
        }

        .metric-caption {
            color: var(--muted);
            font-size: 0.90rem;
            line-height: 1.55;
            margin: 0;
        }

        .agenda-number {
            width: 42px;
            height: 42px;
            border-radius: 50%;
            display: flex;
            align-items: center;
            justify-content: center;
            background: linear-gradient(135deg, var(--accent) 0%, #13827a 100%);
            color: white;
            font-weight: 800;
            font-size: 1rem;
            margin-bottom: 0.8rem;
        }

        .agenda-title {
            font-size: 1.05rem;
            margin-bottom: 0.45rem;
        }

        .agenda-text {
            color: var(--muted);
            font-size: 0.94rem;
            line-height: 1.65;
            margin: 0;
        }

        .process-track {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.9rem;
            margin-top: 0.2rem;
        }

        .process-step {
            border-radius: 20px;
            background: rgba(255,255,255,0.88);
            border: 1px solid var(--line);
            padding: 1rem 1rem 0.95rem 1rem;
            position: relative;
            overflow: hidden;
            min-height: 165px;
        }

        .process-step::after {
            content: "";
            position: absolute;
            inset: auto 0 0 0;
            height: 4px;
            background: linear-gradient(90deg, var(--accent), var(--accent-2));
        }

        .process-index {
            color: var(--accent);
            font-size: 0.84rem;
            font-weight: 800;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            margin-bottom: 0.55rem;
        }

        .process-title {
            color: var(--ink);
            font-size: 1.02rem;
            font-weight: 800;
            margin-bottom: 0.4rem;
        }

        .process-text {
            color: var(--muted);
            font-size: 0.92rem;
            line-height: 1.65;
            margin: 0;
        }

        .slide-topbar {
            margin-bottom: 1rem;
        }

        .slide-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.5rem;
            padding: 0.55rem 0.85rem;
            border-radius: 999px;
            background: rgba(255,255,255,0.80);
            border: 1px solid rgba(19,34,56,0.10);
            color: var(--muted);
            font-size: 0.9rem;
            font-weight: 700;
        }

        .slide-pill strong {
            color: var(--ink);
        }

        .stButton > button {
            border-radius: 999px;
            border: 1px solid rgba(19,34,56,0.12);
            min-height: 48px;
            font-weight: 800;
            background: rgba(255,255,255,0.95);
            color: var(--ink);
            box-shadow: 0 10px 30px rgba(19, 34, 56, 0.08);
        }

        .stButton > button:hover {
            border-color: rgba(13, 107, 99, 0.35);
            color: #0b5b54;
        }

        .stTabs [data-baseweb="tab-list"] {
            gap: 0.8rem;
        }

        .stTabs [data-baseweb="tab"] {
            height: 48px;
            border-radius: 999px;
            background: rgba(255,255,255,0.72);
            padding-left: 1rem;
            padding-right: 1rem;
            border: 1px solid rgba(19,34,56,0.08);
        }

        .stTabs [aria-selected="true"] {
            background: var(--accent) !important;
            color: white !important;
            border-color: var(--accent) !important;
        }

        [data-testid="stMetric"] {
            background: rgba(255,255,255,0.84);
            border: 1px solid rgba(19,34,56,0.08);
            border-radius: 20px;
            padding: 0.9rem 1rem 0.95rem 1rem;
            box-shadow: 0 10px 30px rgba(19, 34, 56, 0.07);
        }

        .stDataFrame, .stTable {
            border-radius: 18px;
            overflow: hidden;
            border: 1px solid rgba(19,34,56,0.10);
        }

        @media (max-width: 1080px) {
            .process-track {
                grid-template-columns: 1fr 1fr;
            }
            .hero-title {
                font-size: 2.35rem;
            }
        }

        @media (max-width: 760px) {
            .process-track {
                grid-template-columns: 1fr;
            }
            .hero-title {
                font-size: 2rem;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def load_project_data() -> dict[str, pd.DataFrame | dict]:
    with open(OUTPUT_DIR / "results_summary.json", encoding="utf-8") as file:
        summary = json.load(file)

    return {
        "summary": summary,
        "history": pd.read_csv(OUTPUT_DIR / "generation_history.csv"),
        "first_population": pd.read_csv(OUTPUT_DIR / "first_generation_population.csv"),
        "last_population": pd.read_csv(OUTPUT_DIR / "last_generation_population.csv"),
        "raw_data": pd.read_csv(DATA_PATH),
    }


@st.cache_data(show_spinner=False)
def build_analysis() -> dict[str, pd.DataFrame | dict | np.ndarray | list]:
    project = load_project_data()
    summary = project["summary"]
    history = project["history"].copy()
    first_population = project["first_population"].copy()
    last_population = project["last_population"].copy()
    raw_data = project["raw_data"].copy()

    ga = SoilQualityGA(raw_data, GAConfig())
    selected_features = summary["selected_features"]
    baseline_result = ga.evaluate_on_test_set(FEATURE_COLUMNS)
    ga_result = ga.evaluate_on_test_set(selected_features)
    ga_confusion = confusion_matrix(ga.y_test, ga_result["predictions"])
    baseline_confusion = confusion_matrix(ga.y_test, baseline_result["predictions"])

    comparison_rows = []
    for metric in ["accuracy", "balanced_accuracy", "precision", "recall", "f1"]:
        comparison_rows.append(
            {
                "Metric": metric,
                "Tum ozellikli model": baseline_result["metrics"][metric],
                "GA secili model": ga_result["metrics"][metric],
            }
        )
    metrics_table = pd.DataFrame(comparison_rows)
    metrics_long = metrics_table.melt(
        id_vars="Metric",
        var_name="Model",
        value_name="Score",
    )

    history_long = history.melt(
        id_vars="generation",
        value_vars=["best_fitness", "avg_fitness", "min_fitness"],
        var_name="Series",
        value_name="Fitness",
    )
    history_long["Series"] = history_long["Series"].map(
        {
            "best_fitness": "En iyi uygunluk",
            "avg_fitness": "Ortalama uygunluk",
            "min_fitness": "En dusuk uygunluk",
        }
    )

    feature_map = pd.DataFrame(
        {
            "Gen": [f"G{i + 1}" for i in range(len(FEATURE_COLUMNS))],
            "Ozellik": FEATURE_COLUMNS,
            "Deger": summary["best_chromosome"],
            "Durum": [
                "Secildi" if value == 1 else "Elenmis"
                for value in summary["best_chromosome"]
            ],
        }
    )

    first_rates = (
        first_population[FEATURE_COLUMNS].mean().sort_values(ascending=False).reset_index()
    )
    first_rates.columns = ["Ozellik", "Secilme Orani"]
    first_rates["Nesil"] = "Ilk nesil"

    last_rates = (
        last_population[FEATURE_COLUMNS].mean().sort_values(ascending=False).reset_index()
    )
    last_rates.columns = ["Ozellik", "Secilme Orani"]
    last_rates["Nesil"] = "Son nesil"

    class_distribution = (
        raw_data["Compatible"].value_counts().sort_index().reset_index()
    )
    class_distribution.columns = ["Compatible", "Adet"]
    class_distribution["Compatible"] = class_distribution["Compatible"].map(
        {0: "0 = uygun degil", 1: "1 = uygun"}
    )

    class_means = (
        raw_data.groupby("Compatible")[
            [
                "Farm_Size_Acres",
                "Irrigation_Available",
                "Soil_pH",
                "Soil_Nitrogen",
                "Soil_Organic_Matter",
                "Temperature",
                "Rainfall",
                "Humidity",
            ]
        ]
        .mean()
        .round(3)
        .reset_index()
    )

    irrigation_vs_target = (
        pd.crosstab(
            raw_data["Irrigation_Available"],
            raw_data["Compatible"],
            normalize="index",
        )
        .round(4)
        .reset_index()
    )

    nitrogen_bins = pd.qcut(raw_data["Soil_Nitrogen"], 4, duplicates="drop")
    nitrogen_quartiles = (
        raw_data.groupby(nitrogen_bins, observed=False)["Compatible"]
        .agg(["mean", "count"])
        .reset_index()
    )
    nitrogen_quartiles.columns = ["Azot Araligi", "Pozitif Oran", "Adet"]
    nitrogen_quartiles["Pozitif Oran"] = nitrogen_quartiles["Pozitif Oran"].round(4)

    detailed_frame = ga.X_test.copy()
    detailed_frame["y_true"] = ga.y_test.values
    detailed_frame["y_pred"] = ga_result["predictions"]
    detailed_frame["case"] = np.select(
        [
            (detailed_frame["y_true"] == 1) & (detailed_frame["y_pred"] == 1),
            (detailed_frame["y_true"] == 0) & (detailed_frame["y_pred"] == 0),
            (detailed_frame["y_true"] == 0) & (detailed_frame["y_pred"] == 1),
        ],
        ["TP", "TN", "FP"],
        default="FN",
    )

    case_counts = detailed_frame["case"].value_counts().reset_index()
    case_counts.columns = ["Durum", "Adet"]

    case_means = (
        detailed_frame.groupby("case")[["Irrigation_Available", "Soil_Nitrogen"]]
        .mean()
        .round(3)
        .reset_index()
    )

    best_feature_count_line = history[["generation", "best_feature_count"]].copy()
    best_feature_count_line.columns = ["Nesil", "En iyi ozellik sayisi"]

    intro_questions = [
        {
            "title": "Bu projenin konusu nedir?",
            "body": "Toprak ve iklim degiskenlerinden hangilerinin Compatible etiketini belirlemede gercekten gerekli oldugunu bulmak.",
        },
        {
            "title": "Neden bu calismayi yaptik?",
            "body": "Tum ozellikleri kullanmak yerine daha sade, daha yorumlanabilir ve etkili bir model kurmak istedik.",
        },
        {
            "title": "Bu projede ne yapacagiz?",
            "body": "Genetik algoritma ile ozellik alt kumeleri arayacagiz, her adayi model ile olcecegiz ve en iyi kombinasyonu sececegiz.",
        },
        {
            "title": "Basariyi nasil yorumlayacagiz?",
            "body": "Sadece accuracy degil; F1, balanced accuracy ve ozellik sayisindaki azalma birlikte degerlendirilecek.",
        },
    ]

    agenda = [
        {
            "title": "Temel bakis acisi",
            "body": "Problem, amac ve bu projenin neden anlamli oldugu aciklanacak.",
        },
        {
            "title": "Veri ve temsil",
            "body": "Veri seti, hedef degisken ve gen-kromozom yapisi gosterecek.",
        },
        {
            "title": "Algoritma tasarimi",
            "body": "Populasyon, secilim, caprazlama, mutasyon ve uygunluk fonksiyonu anlatilacak.",
        },
        {
            "title": "Sonuclar ve yorum",
            "body": "Bulunan en iyi cozum, grafikler ve metrikler teknik olarak yorumlanacak.",
        },
        {
            "title": "Savunma cizgisi",
            "body": "Sunum sonunda hoca sorarsa verilecek net ve kisa cevaplar toplanacak.",
        },
    ]

    method_steps = [
        {
            "label": "Adim 1",
            "title": "Veriyi hazirla",
            "body": "CSV dosyasindaki 10 ozellik ve Compatible etiketi ayrildi; veri egitim ve test olarak bolundu.",
        },
        {
            "label": "Adim 2",
            "title": "Cozum adayi uret",
            "body": "Her kromozom 10 bitlik bir ozellik secim karari olarak tanimlandi ve ilk populasyon olusturuldu.",
        },
        {
            "label": "Adim 3",
            "title": "Her bireyi olc",
            "body": "Secilen ozelliklerle lojistik regresyon kuruldu; F1, balanced accuracy ve sadelik birlikte puanlandi.",
        },
        {
            "label": "Adim 4",
            "title": "Yeni nesil olustur",
            "body": "Iyi bireyler secildi, caprazlama ile karistirildi ve mutasyon ile cesitlilik korundu.",
        },
        {
            "label": "Adim 5",
            "title": "En iyi cozum sec",
            "body": "Nesiller sonunda en uygun kromozom secildi ve ayrilan test setinde tekrar dogrulandi.",
        },
    ]

    return {
        "summary": summary,
        "history": history,
        "history_long": history_long,
        "metrics_table": metrics_table,
        "metrics_long": metrics_long,
        "feature_map": feature_map,
        "class_distribution": class_distribution,
        "class_means": class_means,
        "irrigation_vs_target": irrigation_vs_target,
        "nitrogen_quartiles": nitrogen_quartiles,
        "first_rates": first_rates,
        "last_rates": last_rates,
        "ga_confusion": ga_confusion,
        "baseline_confusion": baseline_confusion,
        "case_counts": case_counts,
        "case_means": case_means,
        "best_feature_count_line": best_feature_count_line,
        "intro_questions": intro_questions,
        "agenda": agenda,
        "method_steps": method_steps,
        "insights": {
            "best_improvement_abs": history["best_fitness"].iloc[-1] - history["best_fitness"].iloc[0],
            "best_improvement_pct": (
                history["best_fitness"].iloc[-1] / history["best_fitness"].iloc[0] - 1
            )
            * 100,
            "avg_improvement_abs": history["avg_fitness"].iloc[-1] - history["avg_fitness"].iloc[0],
            "avg_improvement_pct": (
                history["avg_fitness"].iloc[-1] / history["avg_fitness"].iloc[0] - 1
            )
            * 100,
            "first_unique": int(first_population[FEATURE_COLUMNS].drop_duplicates().shape[0]),
            "last_unique": int(last_population[FEATURE_COLUMNS].drop_duplicates().shape[0]),
            "plateau_start": int(
                history.loc[
                    history["best_fitness"] == history["best_fitness"].max(), "generation"
                ].iloc[0]
            ),
            "plateau_count": int(
                (history["best_fitness"] == history["best_fitness"].max()).sum()
            ),
            "first_selected_mean": float(first_population["selected_count"].mean()),
            "last_selected_mean": float(last_population["selected_count"].mean()),
        },
    }


def chart_theme() -> alt.Scale:
    return alt.Scale(range=["#0d6b63", "#c9763a", "#b42318"])


def slide_topbar(index: int) -> None:
    st.markdown(
        f"""
        <div class="slide-topbar">
            <span class="slide-pill"><strong>Slayt {index + 1}</strong> / {len(SLIDES)} · {SLIDES[index]}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def slide_header(index: int, title: str, subtitle: str, chips: list[str], thesis: str | None = None) -> None:
    slide_topbar(index)
    chip_html = "".join(f'<span class="chip">{chip}</span>' for chip in chips)
    thesis_html = ""
    if thesis:
        thesis_html = f"""
        <div class="hero-thesis">
            <div class="hero-thesis-title">Bu slaytin ana mesaji</div>
            <p class="hero-thesis-text">{thesis}</p>
        </div>
        """
    st.markdown(
        f"""
        <div class="hero-shell">
            <div class="eyebrow">Genetik Algoritmalar Dersi Donem Sonu Projesi</div>
            <div class="hero-title">{title}</div>
            <p class="hero-subtitle">{subtitle}</p>
            <div class="chip-row">{chip_html}</div>
            {thesis_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def note_card(title: str, body: str) -> None:
    st.markdown(
        f"""
        <div class="note-card">
            <div class="section-title">{title}</div>
            <p class="section-text">{body}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def metric_card(label: str, value: str, caption: str) -> None:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-kicker">{label}</div>
            <div class="metric-value">{value}</div>
            <p class="metric-caption">{caption}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def question_card(title: str, body: str) -> None:
    st.markdown(
        f"""
        <div class="question-card">
            <div class="question-title">{title}</div>
            <p class="question-text">{body}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def agenda_card(number: int, title: str, body: str) -> None:
    st.markdown(
        f"""
        <div class="agenda-card">
            <div class="agenda-number">{number}</div>
            <div class="agenda-title">{title}</div>
            <p class="agenda-text">{body}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def process_track(steps: list[dict[str, str]]) -> None:
    items = []
    for step in steps:
        items.append(
            f"""
            <div class="process-step">
                <div class="process-index">{step['label']}</div>
                <div class="process-title">{step['title']}</div>
                <p class="process-text">{step['body']}</p>
            </div>
            """
        )
    st.markdown(
        f"""
        <div class="process-track">
            {''.join(items)}
        </div>
        """,
        unsafe_allow_html=True,
    )


def image_or_warning(file_name: str, caption: str) -> None:
    path = OUTPUT_DIR / file_name
    if path.exists():
        st.image(str(path), caption=caption, use_container_width=True)
    else:
        st.warning(f"Gorsel bulunamadi: {path.name}")


def render_cover(index: int, analysis: dict) -> None:
    summary = analysis["summary"]
    slide_header(
        index,
        "Toprak Kalitesi Siniflandirmasinda Genetik Algoritma ile Ozellik Secimi",
        "Bu sunum, projenin amacini, veri yapisini, genetik algoritma tasarimini ve elde edilen sonuclarin ne anlattigini sade ama akademik bir cizgide sunmak icin hazirlandi.",
        [
            "10 aday ozellik",
            "20 nesil",
            "24 birey",
            "2 secilen ozellik",
        ],
        thesis="Bu proje, hangi degiskenlerin gercekten gerekli oldugunu bulmaya odaklanir. Amac, daha az ozellikle daha aciklanabilir ve guvenilir bir tahmin yapisina ulasmaktir.",
    )

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        metric_card("Veri kumesi", f"{summary['sample_count']:,}", "Toplam gozlem sayisi")
    with col2:
        metric_card("Pozitif oran", f"%{summary['positive_class_ratio'] * 100:.2f}", "Compatible = 1 oranı")
    with col3:
        metric_card("En iyi nesil", str(summary["best_generation"]), "En iyi cozumun bulundugu asama")
    with col4:
        metric_card("Secilen ozellik", str(summary["selected_feature_count"]), "Son modelde aktif kalan ozellik sayisi")

    left, right = st.columns([1.2, 1])
    with left:
        note_card(
            "Calismanin konusu",
            "Toprak, iklim ve tarimsal kosullari temsil eden degiskenler arasindan hangilerinin Compatible etiketini belirlemede gercekten etkili oldugunu arastiriyoruz.",
        )
        note_card(
            "Calismanin vaadi",
            "Butun degiskenleri birlikte kullanmak yerine, daha kucuk bir ozellik alt kumesi ile benzer ya da daha dengeli bir performans elde edilip edilemeyecegini sorguluyoruz.",
        )
    with right:
        image_or_warning(
            "chromosome_structure.png",
            "Bulunan en iyi kromozomun gorsel ozetı",
        )


def render_project_intro(index: int, analysis: dict) -> None:
    slide_header(
        index,
        "Projeye Giris: Bu calismada tam olarak ne yapiyoruz?",
        "Sunumun ilk hedefi, teknik detaylara gecmeden once projeye ortak bir bakis acisi kazandirmaktir.",
        [
            "Ne soruyoruz?",
            "Neyi optimize ediyoruz?",
            "Basariyi nasil olcuyoruz?",
        ],
        thesis="Genetik algoritma burada siniflandirici degil; ozellik secimi yapan arama mekanizmasidir. Tahmin isini ise secilen ozelliklerle kurulan lojistik regresyon modeli yapar.",
    )

    question_cols = st.columns(4)
    for col, question in zip(question_cols, analysis["intro_questions"]):
        with col:
            question_card(question["title"], question["body"])

    st.markdown("")
    note_card(
        "Basit dille ozet",
        "Eger elimizde 10 farkli bilgi varsa, bunlarin hepsine ihtiyacimiz olmayabilir. Bu proje, en yararli bilgi kombinasyonunu otomatik olarak arar ve gereksiz degiskenleri ayiklamaya calisir.",
    )


def render_agenda(index: int, analysis: dict) -> None:
    slide_header(
        index,
        "Icindekiler",
        "Sunum akisi bes ana bloktan ilerleyecek. Ilk blok bakis acisi kuracak, sonraki bolumler teknik yapıyı ve sonuclari aciklayacak.",
        [
            "Bakis acisi",
            "Veri ve temsil",
            "Algoritma tasarimi",
            "Sonuc yorumu",
        ],
        thesis="Bu sira kasitli secildi: once neyi neden yaptigimizi netlestiriyoruz, sonra bunun nasil yapildigini ve ne elde ettigimizi gosteriyoruz.",
    )

    cards = analysis["agenda"]
    top = st.columns(3)
    for idx_card, col in enumerate(top, start=1):
        with col:
            agenda_card(idx_card, cards[idx_card - 1]["title"], cards[idx_card - 1]["body"])

    bottom = st.columns(2)
    for local_idx, col in enumerate(bottom, start=4):
        with col:
            agenda_card(local_idx, cards[local_idx - 1]["title"], cards[local_idx - 1]["body"])


def render_problem_and_data(index: int, analysis: dict) -> None:
    slide_header(
        index,
        "Veri ve Problem Tanimi",
        "Bu calismada Compatible hedef degiskeni tahmin edilmeye calisiliyor. Teknik olarak problem bir ikili siniflandirma problemidir.",
        [
            "Hedef: Compatible",
            "Ikili siniflandirma",
            "Dengesiz veri seti",
        ],
        thesis="Pozitif sinifin veri icindeki payi dusuk oldugu icin, yalnizca accuracy kullanmak dogru bir okuma sunmaz. Bu nedenle degerlendirme daha dengeli metriklerle yapildi.",
    )

    class_distribution = analysis["class_distribution"]
    summary = analysis["summary"]

    left, right = st.columns([1.15, 0.95])
    with left:
        distribution_chart = (
            alt.Chart(class_distribution)
            .mark_bar(cornerRadiusTopLeft=12, cornerRadiusTopRight=12)
            .encode(
                x=alt.X("Compatible:N", title="Sinif"),
                y=alt.Y("Adet:Q", title="Gozlem sayisi"),
                color=alt.Color("Compatible:N", scale=alt.Scale(range=["#d1d5db", "#0d6b63"]), legend=None),
                tooltip=["Compatible", "Adet"],
            )
            .properties(height=340)
        )
        st.altair_chart(distribution_chart, use_container_width=True)
    with right:
        note_card(
            "Problem ifadesi",
            "Soru su: Bu satirdaki ozellikler bir araya geldiginde sonuc uygun mu, uygun degil mi? Model bu karari veriyor.",
        )
        note_card(
            "Neden veri dengesizligi onemli?",
            f"Compatible = 1 sinifinin orani yalnizca %{summary['positive_class_ratio'] * 100:.2f}. Bu nedenle modelin azinlik sinifi ne kadar iyi yakaladigi ayrica takip edilmelidir.",
        )
        note_card(
            "Kullandigimiz aday ozellikler",
            "Crop_Type, Soil_Type, Farm_Size_Acres, Irrigation_Available, Soil_pH, Soil_Nitrogen, Soil_Organic_Matter, Temperature, Rainfall ve Humidity.",
        )

    tabs = st.tabs(["Sinif ortalamalari", "Ham veri onizleme"])
    with tabs[0]:
        st.dataframe(analysis["class_means"], use_container_width=True, hide_index=True)
    with tabs[1]:
        st.dataframe(load_project_data()["raw_data"].head(12), use_container_width=True)


def render_gene_and_chromosome(index: int, analysis: dict) -> None:
    slide_header(
        index,
        "Gen ve Kromozom Yapisi",
        "Bu projede her gen bir ozellige, tum genlerin birlesimi ise bir cozum adayina karsilik gelir. Kullandigimiz temsil bicimi binary kodlamadir.",
        [
            "1 = secildi",
            "0 = elendi",
            "10 gen = 1 kromozom",
        ],
        thesis="Bu secim, ozellik secimi problemi icin dogrudan uygundur. Cunku her ozellik icin verecegimiz karar nettir: modele girsin ya da girmesin.",
    )

    left, right = st.columns([1.05, 1])
    with left:
        image_or_warning("chromosome_structure.png", "Genler ve ozellik eslesmesi")
    with right:
        note_card(
            "Gen nedir?",
            "Her gen tek bir girdiyi temsil eder. Ornegin G4 = Irrigation_Available, G6 = Soil_Nitrogen.",
        )
        note_card(
            "Kromozom nedir?",
            "Kromozom, secilen ve elenen ozelliklerin birlikte yazildigi cozum dizisidir. Bu dizinin her versiyonu farkli bir model kurulmasi anlamina gelir.",
        )
        note_card(
            "Baslangic populasyonu nasil kuruldu?",
            "24 birey olusturuldu. Ilk birey tum ozellikleri acik tuttu; diger bireyler rastgele olusturuldu. Boylece arama hem referans hem de cesitlilik ile basladi.",
        )
        st.dataframe(analysis["feature_map"], use_container_width=True, hide_index=True)


def render_ga_mechanics(index: int, analysis: dict) -> None:
    slide_header(
        index,
        "Genetik Algoritma Akisi",
        "Bu bolum, algoritmanin her nesilde nasil karar verdigini ve daha iyi cozumlere nasil yoneldigini adim adim gosterir.",
        [
            "Secilim",
            "Caprazlama",
            "Mutasyon",
            "Uygunluk fonksiyonu",
        ],
        thesis="Algoritma yalnizca rastgele deneme yapmiyor; her nesilde iyi cozumleri koruyor, birlestiriyor ve yeni alternatifler uretiyor.",
    )

    process_track(analysis["method_steps"])
    st.markdown("")
    image_or_warning("genetic_operations_demo.png", "Tek nokta caprazlama ve bit-flip mutasyon ornegi")
    st.markdown("")
    note_card(
        "Uygunluk fonksiyonu neden bu sekilde kuruldu?",
        "Fitness = 0.65 * F1 + 0.25 * Balanced Accuracy + 0.10 * Sparsity Bonus. Boylece algoritma yalnizca tahmin basarisini degil, daha az ozellikle calismayi da odullendiriyor.",
    )


def render_evolution(index: int, analysis: dict) -> None:
    slide_header(
        index,
        "Nesiller Boyunca Evrim",
        "Bu slayt, genetik algoritmanin rastgele baslangictan daha duzenli ve daha guclu cozumlere dogru nasil ilerledigini gosterir.",
        [
            "Skor artiyor",
            "Populasyon yakinlasiyor",
            "Ozellik sayisi azalıyor",
        ],
        thesis="Asil dikkat edilmesi gereken sey yalnizca en iyi bireyin degil, ortalama populasyon kalitesinin de yukselmesidir. Bu, aramanin sistematik bicimde iyilestigini gosterir.",
    )

    insights = analysis["insights"]
    history_long = analysis["history_long"]
    best_feature_count = analysis["best_feature_count_line"]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("En iyi skor artisi", f"{insights['best_improvement_abs']:.4f}", "Ilk nesilden son duruma degisim")
    with c2:
        metric_card("En iyi artis %", f"%{insights['best_improvement_pct']:.2f}", "En iyi uygunluktaki goreli artis")
    with c3:
        metric_card("Ortalama artis %", f"%{insights['avg_improvement_pct']:.2f}", "Populasyon geneli ne kadar iyilesti")
    with c4:
        metric_card("Plato baslangici", f"{insights['plateau_start']}. nesil", "En iyi cozumun sabitlenmeye basladigi nokta")

    left, right = st.columns([1.2, 1])
    with left:
        line_chart = (
            alt.Chart(history_long)
            .mark_line(point=True, strokeWidth=3)
            .encode(
                x=alt.X("generation:Q", title="Nesil"),
                y=alt.Y("Fitness:Q", title="Uygunluk skoru"),
                color=alt.Color("Series:N", scale=chart_theme(), title="Seri"),
                tooltip=["generation", "Series", alt.Tooltip("Fitness:Q", format=".4f")],
            )
            .properties(height=360)
        )
        st.altair_chart(line_chart, use_container_width=True)
    with right:
        feature_chart = (
            alt.Chart(best_feature_count)
            .mark_area(
                line={"color": "#0d6b63", "strokeWidth": 3},
                color=alt.Gradient(
                    gradient="linear",
                    stops=[
                        alt.GradientStop(color="#d8f0eb", offset=0),
                        alt.GradientStop(color="#7ac8bc", offset=1),
                    ],
                    x1=1,
                    x2=1,
                    y1=1,
                    y2=0,
                ),
            )
            .encode(
                x=alt.X("Nesil:Q"),
                y=alt.Y("En iyi ozellik sayisi:Q"),
                tooltip=["Nesil", "En iyi ozellik sayisi"],
            )
            .properties(height=360)
        )
        st.altair_chart(feature_chart, use_container_width=True)

    image_or_warning("population_convergence.png", "Ilk ve son nesilde populasyonun en iyi bireye yaklasim gorunumu")


def render_best_solution(index: int, analysis: dict) -> None:
    slide_header(
        index,
        "En Iyi Cozum",
        "Algoritma sonunda iki ozellige inen bir cozum elde edildi: Irrigation_Available ve Soil_Nitrogen.",
        [
            "2 aktif ozellik",
            "Benzer F1",
            "Daha dengeli sinif basarisi",
        ],
        thesis="Sonuc, her zaman daha fazla bilginin daha iyi olmadigini gosteriyor. Burada daha kucuk bir ozellik kumesi ile benzer duzeyde performans korunuyor.",
    )

    summary = analysis["summary"]
    metrics_table = analysis["metrics_table"]
    metrics_long = analysis["metrics_long"]

    c1, c2, c3 = st.columns(3)
    with c1:
        metric_card("En iyi kromozom", "".join(str(v) for v in summary["best_chromosome"]), "Binary ozellik secim karari")
    with c2:
        metric_card("Secilen ozellikler", "2", ", ".join(summary["selected_features"]))
    with c3:
        metric_card("En iyi uygunluk", f"{summary['best_fitness']:.4f}", "Egitim ustunde capraz dogrulama fitness sonucu")

    left, right = st.columns([1.08, 1])
    with left:
        st.dataframe(
            metrics_table.style.format(
                {"Tum ozellikli model": "{:.4f}", "GA secili model": "{:.4f}"}
            ),
            use_container_width=True,
            hide_index=True,
        )
        note_card(
            "Tek cümlelik yorum",
            "Genetik algoritma, 10 ozellik yerine 2 ozellik kullanarak F1 skorunu buyuk olcude koruyan ve balanced accuracy degerini artiran daha sade bir cozum buldu.",
        )
    with right:
        metric_chart = (
            alt.Chart(metrics_long)
            .mark_bar(cornerRadiusTopLeft=10, cornerRadiusTopRight=10)
            .encode(
                x=alt.X("Metric:N", title="Metrik"),
                y=alt.Y("Score:Q", title="Skor"),
                color=alt.Color("Model:N", scale=alt.Scale(range=["#d7dde5", "#0d6b63"])),
                xOffset="Model:N",
                tooltip=["Metric", "Model", alt.Tooltip("Score:Q", format=".4f")],
            )
            .properties(height=360)
        )
        st.altair_chart(metric_chart, use_container_width=True)

    image_or_warning("baseline_vs_ga.png", "Tum ozellikli temel model ile GA secili modelin metrik karsilastirmasi")


def render_detailed_analysis(index: int, analysis: dict) -> None:
    slide_header(
        index,
        "Detayli Sonuc Yorumu",
        "Bu slayt, sonucun neden bu sekilde ciktigini aciklar: hangi sinyal guclu, model ne tip hata yapiyor ve grafikler nasil okunmali?",
        [
            "Recall = 1.0",
            "FP yuksek",
            "Irrigation guclu sinyal",
        ],
        thesis="Sonucu yalnizca bir sayi olarak degil, davranis bicimi olarak okumak gerekir. Bu model pozitif sinifi kacirmamayi oncelikli hale getirmistir.",
    )

    ga_confusion = analysis["ga_confusion"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("TN", int(ga_confusion[0, 0]))
    c2.metric("FP", int(ga_confusion[0, 1]))
    c3.metric("FN", int(ga_confusion[1, 0]))
    c4.metric("TP", int(ga_confusion[1, 1]))

    left, right = st.columns([1, 1])
    with left:
        image_or_warning("confusion_matrix.png", "GA secili modelin karmasiklik matrisi")
    with right:
        note_card(
            "Ne iyi gitti?",
            "Model pozitif sinifi hic kacirmadi. Bu nedenle recall degeri 1.0 oldu; yani uygun sinifina ait ornekler yakalandi.",
        )
        note_card(
            "Ne pahasina oldu?",
            "Negatif sinifa ait bazi ornekler pozitif sanildi. Bu da yanlis pozitif sayisini artirdi ve accuracy degerini asagi cekti.",
        )
        note_card(
            "Neden Irrigation secildi?",
            "Veri setinde Compatible = 1 olan tum satirlarda Irrigation_Available = 1. Bu nedenle sulama degiskeni cok guclu bir ayirici sinyal haline geldi.",
        )

    tabs = st.tabs(["Irrigation etkisi", "Azot etkisi", "Nesil secilme oranlari", "Test hata analizi"])
    with tabs[0]:
        st.dataframe(analysis["irrigation_vs_target"], use_container_width=True, hide_index=True)
    with tabs[1]:
        st.dataframe(analysis["nitrogen_quartiles"], use_container_width=True, hide_index=True)
    with tabs[2]:
        rate_chart_data = pd.concat([analysis["first_rates"], analysis["last_rates"]], ignore_index=True)
        rate_chart = (
            alt.Chart(rate_chart_data)
            .mark_bar(cornerRadiusTopLeft=8, cornerRadiusTopRight=8)
            .encode(
                y=alt.Y("Ozellik:N", sort="-x", title="Ozellik"),
                x=alt.X("Secilme Orani:Q", title="Populasyonda secilme orani"),
                color=alt.Color("Nesil:N", scale=alt.Scale(range=["#d8dee7", "#0d6b63"])),
                row=alt.Row("Nesil:N", header=alt.Header(title=None)),
                tooltip=["Ozellik", alt.Tooltip("Secilme Orani:Q", format=".3f"), "Nesil"],
            )
            .properties(height=180)
        )
        st.altair_chart(rate_chart, use_container_width=True)
    with tabs[3]:
        st.dataframe(analysis["case_counts"], use_container_width=True, hide_index=True)
        st.dataframe(analysis["case_means"], use_container_width=True, hide_index=True)


def render_final_slide(index: int, analysis: dict) -> None:
    slide_header(
        index,
        "Sonuc ve Savunma Notlari",
        "Sunumu bitirirken verilmesi gereken ana mesajlari ve olasi soru-cevap cizgisini bu slaytta topluyoruz.",
        [
            "GA = optimizasyon",
            "Model = lojistik regresyon",
            "Cozum = daha sade yapi",
        ],
        thesis="En dogru kapanis, elde edilen sonucu abartmadan ama net bir sekilde konumlandirmaktir: Bu veri setinde, bu hedef icin en iyi alt kume iki ozellikten olustu.",
    )

    left, right = st.columns(2)
    with left:
        note_card(
            "Sunumu kapatirken kullan",
            "Bu calismada genetik algoritma, ozellik secimini optimize etmek icin kullanildi. Sonucta 10 ozellik icinden 2 tanesi secildi ve daha sade, daha yorumlanabilir bir model yapisi elde edildi.",
        )
        note_card(
            "Guclu taraf",
            "Model, pozitif sinifi yakalama konusunda guclu davrandi. Dengesiz veri setlerinde bu ciddi bir avantajdir.",
        )
    with right:
        note_card(
            "Limitasyon",
            "Yanlis pozitiflerin yuksek olmasi, modelin secicilik bakimindan daha dikkatli gelistirilebilecegini gosteriyor.",
        )
        note_card(
            "Akademik olarak dogru ifade",
            "Bu iki ozellik her problemde en iyidir denmez. Dogru ifade su sekildedir: Bu veri setinde ve bu hedef degisken icin en uygun alt kume bu oldu.",
        )

    with st.expander("Hocanin sorularina hazir, profesyonel kisa cevaplar", expanded=True):
        st.markdown(
            """
            - **Genetik algoritma burada ne yapti?** Ozellik secimi icin en uygun alt kumeyi aradi.
            - **Neden binary kodlama kullandiniz?** Cunku her ozellik icin karar ikiliydi: modele girsin ya da girmesin.
            - **Neden sadece accuracy kullanmadiniz?** Veri dengesiz oldugu icin accuracy tek basina guvenilir bir basari olcusu sunmuyor.
            - **Neden iki ozellik secildi?** Cunku performans ve sadelik dengesinde en iyi skor bu alt kumede elde edildi.
            - **Bu sonucu nasil okumaliyiz?** Daha az ozellikle benzer F1 ve daha iyi balanced accuracy elde edildi; ancak bu, daha fazla yanlis pozitif pahasina gerceklesti.
            """
        )


def render_slide(index: int, analysis: dict) -> None:
    renderers = [
        render_cover,
        render_project_intro,
        render_agenda,
        render_problem_and_data,
        render_gene_and_chromosome,
        render_ga_mechanics,
        render_evolution,
        render_best_solution,
        render_detailed_analysis,
        render_final_slide,
    ]
    renderers[index](index, analysis)


def main() -> None:
    inject_css()
    analysis = build_analysis()

    if "slide_idx" not in st.session_state:
        st.session_state.slide_idx = 0

    st.sidebar.title("Sunum Kontrolu")
    chosen_slide = st.sidebar.selectbox(
        "Slayt sec",
        options=list(range(len(SLIDES))),
        index=st.session_state.slide_idx,
        format_func=lambda idx: f"{idx + 1}. {SLIDES[idx]}",
    )
    st.session_state.slide_idx = chosen_slide
    st.sidebar.progress((st.session_state.slide_idx + 1) / len(SLIDES))
    st.sidebar.caption(f"{st.session_state.slide_idx + 1} / {len(SLIDES)} slayt")
    st.sidebar.markdown("**Hazir komut:** `streamlit run streamlit_app.py`")
    st.sidebar.markdown("---")
    st.sidebar.markdown(
        "Bu arayuz, proje ciktisini klasik rapor gorunumunden cikarip, sunum diline uygun daha kontrollu bir akis haline getirir."
    )

    prev_col, info_col, next_col = st.columns([1, 3, 1])
    with prev_col:
        if st.button("← Onceki", use_container_width=True, disabled=st.session_state.slide_idx == 0):
            st.session_state.slide_idx -= 1
            st.rerun()
    with info_col:
        st.markdown(
            f"""
            <div class="surface-card" style="text-align:center;">
                <div class="section-title">{SLIDES[st.session_state.slide_idx]}</div>
                <p class="section-text">Sol panelden belirli bir slayta dogrudan gecebilir, alt akis butonlariyla sunumu sira ile ilerletebilirsin.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with next_col:
        if st.button("Sonraki →", use_container_width=True, disabled=st.session_state.slide_idx == len(SLIDES) - 1):
            st.session_state.slide_idx += 1
            st.rerun()

    render_slide(st.session_state.slide_idx, analysis)


if __name__ == "__main__":
    main()
