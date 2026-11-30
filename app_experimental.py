"""Interface multipage PaluScore, reliée au pipeline expérimental vérifié."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from paluscore_experimental import (
    FEATURES, ID_COLUMN, ROOT, age_group_for_months, bundle_cache_key,
    export_ranked_csv, global_importance, load_verified_bundle, rank_records,
    read_records_csv,
)

st.set_page_config(page_title="PaluScore | Démonstrateur", page_icon="◈", layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@600;700;800&display=swap');
:root {
  --forest:#12352f;
  --forest-2:#1d5146;
  --jade:#16856f;
  --jade-bright:#64c5a8;
  accent-color:#16856f;
  --mint:#dff3e9;
  --sand:#f3efe6;
  --paper:#fbfcfa;
  --line:#dde7e2;
  --ink:#18332f;
  --muted:#667973;
  --gold:#c69a55;
}
html, body, [class*="css"] {
  font-family:"DM Sans", sans-serif;
  color:var(--ink);
}
.stApp {
  background:
    radial-gradient(circle at 100% 0%, rgba(100,197,168,.14), transparent 24rem),
    linear-gradient(145deg, #f7f9f6 0%, #eef3ef 100%);
}
[data-testid="stHeader"] { background:transparent; }
[data-testid="stToolbar"], [data-testid="stDecoration"] { display:none; }
#MainMenu, footer { visibility:hidden; }
[data-testid="stMainBlockContainer"] {
  max-width:1280px;
  padding:1.35rem 2.2rem 4.5rem;
}
[data-testid="stSidebar"] {
  width:280px !important;
  border:none;
  background:
    radial-gradient(circle at 15% 85%, rgba(100,197,168,.12), transparent 16rem),
    linear-gradient(175deg, #102e29 0%, #12352f 55%, #0b2521 100%);
  box-shadow:12px 0 36px rgba(24,51,47,.10);
}
[data-testid="stSidebarContent"] {
  padding:2.15rem 1.35rem;
}
[data-testid="stSidebar"] * { color:#edf5f1 !important; }
[data-testid="stSidebar"] hr {
  border-color:rgba(255,255,255,.10);
  margin:1.35rem 0;
}
[data-testid="stSidebar"] [role="radiogroup"] {
  gap:.38rem;
  border:0;
  background:transparent;
}
[data-testid="stSidebar"] [role="radio"] {
  min-height:48px;
  margin:0;
  padding:.72rem .82rem;
  border:1px solid transparent;
  border-radius:12px;
  background:transparent;
  color:#edf5f1;
  transition:.18s ease;
}
[data-testid="stSidebar"] [role="radio"] > label,
[data-testid="stSidebar"] [role="radio"] p {
  color:#edf5f1 !important;
  background:transparent !important;
}
[data-testid="stSidebar"] [role="radio"]:hover {
  border-color:rgba(255,255,255,.10);
  background:rgba(255,255,255,.055);
  transform:translateX(2px);
}
[data-testid="stSidebar"] [aria-checked="true"] {
  border-color:rgba(100,197,168,.16);
  background:rgba(100,197,168,.13);
  box-shadow:inset 3px 0 0 var(--jade-bright);
}
[data-testid="stSidebar"] [role="radio"] svg {
  color:#64c5a8 !important;
  fill:#64c5a8 !important;
  stroke:#64c5a8 !important;
}
[data-testid="stSidebar"] [role="radio"] input {
  accent-color:#64c5a8 !important;
}
[data-testid="stSidebar"] [role="radio"] [data-baseweb="radio"] > div {
  border-color:#64c5a8 !important;
  background-color:transparent !important;
}
[data-testid="stSidebar"] [aria-checked="true"] [data-baseweb="radio"] > div {
  border-color:#64c5a8 !important;
  background-color:#64c5a8 !important;
  box-shadow:0 0 0 3px rgba(100,197,168,.14);
}
[data-testid="stSidebar"] [role="radio"] label { font-weight:650; }
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] { opacity:.78; }
.brand-lockup {
  display:flex;
  align-items:center;
  gap:.75rem;
  margin:.25rem 0 1.25rem;
}
.brand-symbol {
  width:42px;
  height:42px;
  display:grid;
  place-items:center;
  border:1px solid rgba(255,255,255,.16);
  border-radius:13px;
  background:linear-gradient(145deg, rgba(100,197,168,.24), rgba(255,255,255,.07));
  box-shadow:0 10px 24px rgba(0,0,0,.10);
  color:#c7efdf !important;
  font-family:"Manrope", sans-serif;
  font-size:.78rem;
  font-weight:800;
  letter-spacing:.08em;
}
.brand-name {
  color:white !important;
  font-family:"Manrope", sans-serif;
  font-size:1.35rem;
  font-weight:800;
  letter-spacing:-.035em;
}
.brand-name span {
  display:block;
  margin-top:.12rem;
  color:#96c8b8 !important;
  font-family:"DM Sans", sans-serif;
  font-size:.63rem;
  font-weight:800;
  letter-spacing:.13em;
  text-transform:uppercase;
}

.small-note {
  margin:.1rem 0 .72rem;
  color:#71817d;
  font-size:.72rem;
  font-weight:800;
  letter-spacing:.11em;
}
.eyebrow {
  color:#92d4bf;
  font-size:.68rem;
  font-weight:800;
  letter-spacing:.15em;
  text-transform:uppercase;
}
.hero {
  position:relative;
  overflow:hidden;
  min-height:238px;
  margin:.25rem 0 1.15rem;
  padding:3.25rem 3.3rem 2.8rem;
  border:1px solid rgba(255,255,255,.08);
  border-radius:26px;
  background:
    linear-gradient(115deg, rgba(9,43,37,.98) 0%, rgba(18,83,70,.96) 68%, rgba(31,111,92,.94) 100%);
  box-shadow:0 22px 55px rgba(18,53,47,.17);
}
.hero:before {
  content:"";
  position:absolute;
  width:380px;
  height:380px;
  right:-142px;
  top:-205px;
  border:62px solid rgba(255,255,255,.055);
  border-radius:50%;
}
.hero:after {
  content:"";
  position:absolute;
  width:210px;
  height:210px;
  right:28px;
  bottom:-158px;
  border:38px solid rgba(199,233,220,.08);
  border-radius:50%;
}
.hero h1 {
  position:relative;
  z-index:1;
  max-width:760px;
  margin:.55rem 0 .8rem;
  color:#fff;
  font-family:"Manrope", sans-serif;
  font-size:clamp(2.25rem, 4.2vw, 4.1rem);
  line-height:.98;
  letter-spacing:-.052em;
}
.hero p {
  position:relative;
  z-index:1;
  max-width:750px;
  margin:0;
  color:#d7eae4;
  font-size:1.02rem;
  line-height:1.68;
}
[data-testid="stAlert"] {
  border:none;
  border-left:4px solid var(--gold);
  border-radius:12px;
  background:#fffaf0;
  box-shadow:0 5px 18px rgba(95,76,42,.045);
}
[data-testid="stMetric"] {
  min-height:128px;
  padding:20px 18px;
  border:1px solid var(--line);
  border-radius:17px;
  background:rgba(255,255,255,.92);
  box-shadow:0 10px 28px rgba(40,76,68,.055);
  transition:.18s ease;
}
[data-testid="stMetric"]:hover {
  border-color:#bfd4cd;
  transform:translateY(-2px);
  box-shadow:0 15px 34px rgba(40,76,68,.09);
}
[data-testid="stMetricLabel"] {
  color:var(--muted);
  font-size:.72rem;
  font-weight:800;
  letter-spacing:.055em;
  text-transform:uppercase;
}
[data-testid="stMetricValue"] {
  color:var(--ink);
  font-family:"Manrope", sans-serif;
  font-weight:800;
  letter-spacing:-.035em;
}
[data-testid="stDataFrame"] {
  border:1px solid var(--line);
  border-radius:15px;
  overflow:hidden;
  background:white;
  box-shadow:0 8px 24px rgba(40,76,68,.045);
}
[data-testid="stForm"] {
  border:1px solid var(--line);
  border-radius:20px;
  background:rgba(255,255,255,.90);
  padding:24px;
  box-shadow:0 10px 28px rgba(40,76,68,.05);
}
[data-baseweb="tab-list"] {
  gap:7px;
  border-bottom:1px solid var(--line);
}
[data-baseweb="tab"] {
  height:48px;
  border-radius:10px 10px 0 0;
  color:var(--muted);
  font-weight:750;
}
[aria-selected="true"][data-baseweb="tab"] {
  color:var(--forest-2);
  background:var(--mint);
}
.stButton > button, .stDownloadButton > button {
  min-height:46px;
  border:1px solid var(--jade);
  border-radius:12px;
  background:var(--jade);
  color:white !important;
  font-weight:800;
  box-shadow:0 9px 20px rgba(22,133,111,.16);
  transition:.18s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
  border-color:var(--forest-2);
  background:var(--forest-2);
  color:white !important;
  transform:translateY(-2px);
  box-shadow:0 13px 26px rgba(29,81,70,.20);
}
[data-testid="stExpander"] {
  border:1px solid var(--line);
  border-radius:16px;
  background:rgba(255,255,255,.92);
  box-shadow:0 8px 24px rgba(40,76,68,.04);
}
[data-testid="stExpander"] summary { font-weight:800; color:var(--ink); }
[data-testid="stFileUploader"] {
  border:1px dashed #a9c3ba;
  border-radius:16px;
  background:#f8fbf9;
  padding:14px;
}
[data-testid="stVerticalBlockBorderWrapper"] {
  border:1px solid #dbe6e1 !important;
  border-radius:18px !important;
  background:rgba(255,255,255,.94) !important;
  box-shadow:0 10px 30px rgba(40,76,68,.065) !important;
  padding:18px 20px 20px !important;
}
[data-testid="column"] {
  border:1px solid #e1e9e5;
  border-radius:16px;
  background:rgba(255,255,255,.78);
  padding:16px;
  box-shadow:0 7px 22px rgba(40,76,68,.035);
}
[data-testid="stHeading"] h1,
[data-testid="stHeading"] h2,
[data-testid="stHeading"] h3 {
  color:var(--ink);
  font-family:"Manrope", sans-serif;
  letter-spacing:-.025em;
}
[data-testid="stTitle"] {
  border-left:4px solid var(--jade);
  padding-left:14px;
  margin:1.15rem 0 .25rem;
}
[data-testid="stRadio"] [role="radiogroup"] {
  padding:5px;
  border:1px solid var(--line);
  border-radius:14px;
  background:white;
}
[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] {
  padding:8px;
  border:1px solid rgba(100,197,168,.16);
  border-radius:15px;
  background:rgba(7,38,33,.92) !important;
  box-shadow:0 12px 28px rgba(0,0,0,.12);
}
[data-testid="stSidebar"] [data-testid="stRadio"] [role="radio"] {
  background:transparent;
}
input, [data-baseweb="select"] > div {
  border-radius:10px !important;
}
@media (max-width:850px) {
  [data-testid="stSidebar"] { width:240px !important; }
  [data-testid="stMainBlockContainer"] { padding:1rem .8rem 3rem; }
  .hero { min-height:260px; padding:2.25rem 1.45rem; border-radius:20px; }
  .hero h1 { font-size:2.35rem; }
}
</style>
""", unsafe_allow_html=True)

try:
    @st.cache_resource
    def get_model(cache_key):
        loaded = load_verified_bundle()
        if bundle_cache_key() != cache_key:
            raise ValueError("Le bundle a changé pendant son chargement; relancez l’application.")
        return loaded

    BUNDLE = get_model(bundle_cache_key())
    PIPELINE = BUNDLE["pipeline"]
    MODEL_SHA256 = BUNDLE["artifact_sha256"]
    EVALUATION = BUNDLE["evaluation"]
    MANIFEST = BUNDLE["manifest"]
except Exception as error:
    st.error(f"Prédiction désactivée : artefact, manifeste ou rapport incohérent. {error}")
    st.stop()

PAGES = ["Accueil", "Calculer un score", "File d’attente", "Importer des données", "Évaluation scientifique"]
if "navigation" not in st.session_state:
    st.session_state.navigation = PAGES[0]
if "session_records" not in st.session_state:
    st.session_state.session_records = {}

def navigate_to(destination: str) -> None:
    st.session_state.navigation = destination

with st.sidebar:
    st.markdown(
        """
        <div class="brand-lockup">
          <div class="brand-symbol">PS</div>
          <div class="brand-name">PaluScore<span>Démonstrateur</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption("Étude de priorisation · données 100 % synthétiques")
    page = st.radio("Navigation", PAGES, key="navigation", label_visibility="collapsed")
    st.divider()
    st.caption("Modèle actif")
    st.markdown(f"**{MANIFEST['model_name']}**")
    st.caption(f"Scikit-learn {MANIFEST['training_environment']['scikit-learn']}")
    st.caption("Prototype non médical")

st.markdown(
    "<div class='small-note'>PALUSCORE &nbsp; / &nbsp; PLATEFORME EXPÉRIMENTALE</div>",
    unsafe_allow_html=True,
)
st.warning(
    "Prototype pédagogique fondé uniquement sur des données synthétiques. Ce score n’est pas "
    "un diagnostic, n’est pas validé médicalement et ne doit pas guider des soins. Les résultats "
    "actuels ne démontrent pas de gain de priorisation face au hasard."
)


def get_session_queue() -> pd.DataFrame:
    records = list(st.session_state.session_records.values())
    return pd.DataFrame(records) if records else pd.DataFrame(columns=[ID_COLUMN, *FEATURES])


def add_records_to_session(frame: pd.DataFrame) -> pd.DataFrame:
    """Conserve uniquement cette session Streamlit en mémoire, indexée par identifiant."""
    for _, row in frame.iterrows():
        st.session_state.session_records[str(row[ID_COLUMN])] = row.to_dict()
    return rank_records(PIPELINE, get_session_queue())


def show_ranked(ranked: pd.DataFrame, capacity_pct: int | None = None) -> None:
    if ranked.empty:
        st.info("Aucune observation scorée dans cette session.")
        return
    display = ranked.copy()
    if capacity_pct is not None:
        n_selected = min(len(display), max(1, int((len(display) * capacity_pct + 99) // 100)))
        display["Groupe simulé"] = (display["rank"] <= n_selected).map({True: "Dans la capacité", False: "Hors capacité"})
    display["probability_synthetic_tdr_positive"] = (
        display["probability_synthetic_tdr_positive"] * 100
    ).round(2)
    display = display.rename(columns={
        ID_COLUMN: "Identifiant", "rank": "Rang",
        "probability_synthetic_tdr_positive": "Score expérimental (%)",
        "age_months": "Âge (mois)",
    })
    preferred = ["Rang", "Identifiant", "Score expérimental (%)", "Âge (mois)", "Groupe simulé"]
    display = display[[column for column in preferred if column in display.columns] +
                      [column for column in display.columns if column not in preferred]]
    st.dataframe(display, hide_index=True, width="stretch")
    st.download_button(
        "Télécharger le classement complet (CSV)", export_ranked_csv(ranked),
        "classement_experimental_paluscore.csv", "text/csv", key=f"download_{page}",
    )


if page == "Accueil":
    st.markdown(
        "<div class='hero'>"
        "<div class='eyebrow'>Scoring · Classement · Simulation</div>"
        "<h1>Prioriser avec prudence.</h1>"
        "<p>PaluScore explore comment un modèle de Machine Learning peut ordonner des observations "
        "lorsque la capacité de test est limitée. Une démonstration transparente, de la saisie au classement "
        "<br><strong>sans jamais servir de décision médicale.</strong></p>"
        "</div>",
        unsafe_allow_html=True,
    )
    left, right = st.columns([1.3, 1])
    with left:
        with st.container(border=True):
            st.subheader("Une chaîne expérimentale, de bout en bout")
            st.write("Les variables saisies sont validées, transmises au pipeline Random Forest sauvegardé, puis transformées en score et rang. Le modèle n’est pas réentraîné à chaque calcul.")
            st.markdown("**1** Saisir une observation &nbsp; → &nbsp; **2** Calculer son score &nbsp; → &nbsp; **3** Simuler une capacité", unsafe_allow_html=True)
            st.info("Les données de démonstration sont synthétiques et inspirées de marges EIPS 2020–2021. Elles ne sont pas des microdonnées réelles.")
    with right:
        with st.container(border=True):
            st.subheader("Session en cours")
            queue = get_session_queue()
            c1, c2 = st.columns(2)
            c1.metric("Observations scorées", len(queue))
            c2.metric("Version ML", MANIFEST["training_environment"]["scikit-learn"])
            st.caption(f"Modèle : {MANIFEST['model_name']} · empreinte SHA-256 `{MODEL_SHA256[:16]}…` · aucune persistance après la session.")
    with st.container(border=True):
        st.markdown("#### Accès rapide")
        action1, action2 = st.columns(2)
        action1.button("Calculer un score", type="primary", use_container_width=True, on_click=navigate_to, args=("Calculer un score",))
        action2.button("Analyser un groupe", use_container_width=True, on_click=navigate_to, args=("Importer des données",))
        st.caption("La file d’attente et l’évaluation scientifique sont accessibles dans le menu latéral.")

elif page == "Calculer un score":
    st.title("Calculer un score")
    st.write("Saisissez des informations fictives disponibles avant le TDR. Aucun nom ni donnée personnelle réelle.")
    district_frame = pd.read_csv(
        ROOT / "data" / "synthetic" / "eips_inspired" / "scenarios" /
        "scenario_signal_faible_synthetic.csv", usecols=["district", "region"]
    ).dropna().drop_duplicates()
    with st.form("single_child"):
        st.markdown("#### Informations générales")
        child_id = st.text_input("Identifiant interne", placeholder="Ex. DEMO-001")
        col1, col2, col3 = st.columns(3)
        age = col1.number_input("Âge (mois)", 6, 59, 24)
        sex = col1.selectbox("Sexe", ["Féminin", "Masculin"])
        residence = col2.selectbox("Milieu de résidence", ["Rural", "Urbain"])
        region = col2.selectbox("Région", ["Tambacounda", "Kédougou", "Kolda"])
        districts = sorted(district_frame.loc[district_frame["region"].eq(region), "district"].unique())
        district = col3.selectbox("District", districts)
        st.markdown("#### Symptômes et prévention")
        f1, f2 = st.columns(2)
        fever = f1.selectbox("Fièvre récente (simulation)", [0, 1], format_func=lambda x: "Oui" if x else "Non")
        bednet = f2.selectbox("Moustiquaire disponible", [0, 1], format_func=lambda x: "Oui" if x else "Non")
        use = f2.selectbox("Moustiquaire utilisée", [0, 1], format_func=lambda x: "Oui" if x else "Non")
        submitted = st.form_submit_button("Calculer le score expérimental", type="primary", use_container_width=True)
    if submitted:
        record = pd.DataFrame([{
            ID_COLUMN: child_id, "age_months": age, "sex": sex,
            "residence_type": residence, "region": region, "district": district,
            "age_group": age_group_for_months(age), "recent_fever": fever,
            "bednet_available": bednet, "bednet_use": use,
        }])
        try:
            current = rank_records(PIPELINE, record)
            queue = add_records_to_session(record)
            row = current.iloc[0]
            with st.container(border=True):
                st.markdown("### Résultat du calcul")
                score_col, rank_col, age_col = st.columns(3)
                score_col.metric("Score expérimental", f"{row['probability_synthetic_tdr_positive']:.2%}")
                session_rank = int(queue.loc[queue[ID_COLUMN].eq(child_id), "rank"].iloc[0])
                rank_col.metric("Rang dans la session", f"{session_rank} / {len(queue)}")
                age_col.metric("Âge", f"{age} mois")
                d1, d2, d3 = st.columns(3)
                d1.caption(f"{sex} · {residence}")
                d2.caption(f"{region} · {district}")
                d3.caption(f"Fièvre : {'oui' if fever else 'non'} · moustiquaire : {'utilisée' if use else 'non utilisée'}")
                st.caption("Sortie probabiliste du Random Forest chargé; elle n’est pas calibrée ni validée pour une interprétation médicale.")
                show_ranked(current)
                st.success("Observation ajoutée à la file temporaire de cette session.")
        except Exception as error:
            st.error(f"Aucun score produit : {error}")

elif page == "File d’attente":
    st.title("File d’attente")
    st.write("Classement recalculé à partir des scores du modèle réellement chargé. Les données restent en mémoire dans cette session uniquement.")
    queue = get_session_queue()
    capacity = st.radio("Capacité théorique de dépistage", [5, 10, 20], horizontal=True, format_func=lambda x: f"{x} %")
    if queue.empty:
        st.info("La file est vide. Calculez un score ou importez un CSV pour commencer.")
    else:
        ranked = rank_records(PIPELINE, queue)
        n_selected = min(len(ranked), max(1, int((len(ranked) * capacity + 99) // 100)))
        with st.container(border=True):
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Enfants analysés", len(ranked))
            c2.metric("Capacité théorique", f"{capacity} %")
            c3.metric("Dans la sélection", n_selected)
            c4.metric("Hors sélection", len(ranked) - n_selected)
        with st.container(border=True):
            st.subheader("Classement de la file")
            show_ranked(ranked, capacity)
        with st.container(border=True):
            st.subheader("Répartition théorique")
            st.bar_chart(pd.DataFrame({"Observations": [n_selected, len(ranked) - n_selected]}, index=["Dans la capacité", "Hors capacité"]))
            st.caption("La sélection simule uniquement une contrainte de capacité; ce n’est pas une recommandation clinique.")

elif page == "Importer des données":
    st.title("Importer des données")
    st.write("Traitez une file d’observations fictives en trois étapes.")
    steps = st.columns(3)
    steps[0].markdown("<div style='text-align:center'><b>1</b><br><span>Modèle CSV</span></div>", unsafe_allow_html=True)
    steps[1].markdown("<div style='text-align:center'><b>2</b><br><span>Import et validation</span></div>", unsafe_allow_html=True)
    steps[2].markdown("<div style='text-align:center'><b>3</b><br><span>Scores et classement</span></div>", unsafe_allow_html=True)
    template = pd.DataFrame(columns=[ID_COLUMN, *FEATURES])
    st.download_button("Télécharger le modèle CSV", template.to_csv(index=False).encode("utf-8"), "modele_import_paluscore.csv", "text/csv")
    st.caption("Limite : 5 Mio et 10 000 lignes. Le fichier entier est refusé si une ligne est invalide. Aucune donnée importée n’est persistée.")
    uploaded = st.file_uploader("Choisir un fichier CSV", type=["csv"])
    if uploaded is not None:
        with st.container(border=True):
            st.caption(f"Fichier sélectionné : {uploaded.name} · {uploaded.size / 1024:.1f} Kio")
            if st.button("Valider, calculer et ajouter à la file", type="primary"):
                try:
                    batch = read_records_csv(uploaded.getvalue())
                    scored = rank_records(PIPELINE, batch)
                    queue = add_records_to_session(batch)
                    st.success(f"{len(batch)} lignes valides · {len(scored)} scores calculés · file de session : {len(queue)} observations.")
                    st.session_state.last_import_ids = list(batch[ID_COLUMN].astype(str))
                except Exception as error:
                    st.error(f"Fichier refusé — aucune prédiction faite : {error}")
    if "last_import_ids" in st.session_state:
        imported = set(st.session_state.last_import_ids)
        session_queue = get_session_queue()
        imported_frame = session_queue.loc[session_queue[ID_COLUMN].astype(str).isin(imported)]
        if not imported_frame.empty:
            st.subheader("Classement du groupe importé")
            show_ranked(rank_records(PIPELINE, imported_frame), 10)
            st.caption("Toutes les lignes du fichier sont acceptées ensemble ou rejetées ensemble; la validation n’écarte pas silencieusement des observations.")
    demo = ROOT / "data" / "synthetic" / "exemple_import_paluscore.csv"
    if demo.is_file():
        st.download_button("Télécharger le CSV fictif de démonstration", demo.read_bytes(), "exemple_import_paluscore.csv", "text/csv")

else:
    st.title("Évaluation scientifique")
    st.write("Résultats du holdout synthétique groupé. Les métriques caractérisent l’expérience et ne valident pas les prédictions saisies dans l’application.")
    with st.container(border=True):
        st.markdown(f"**Modèle :** {MANIFEST['model_name']} &nbsp; · &nbsp; **Données :** synthétiques &nbsp; · &nbsp; **Variables :** {len(FEATURES)}", unsafe_allow_html=True)
        st.caption(f"Holdout : {EVALUATION['test_size']} observations · prévalence {EVALUATION['test_prevalence']:.2%} · validation groupée par clusters synthétiques · SHA-256 `{MODEL_SHA256}`")
    with st.container(border=True):
        metrics = st.columns(4)
        metrics[0].metric("ROC-AUC", f"{EVALUATION['roc_auc']:.3f}")
        metrics[1].metric("Average Precision", f"{EVALUATION['average_precision']:.3f}")
        metrics[2].metric("Recall@10 %", f"{EVALUATION['recall_at_10pct']:.3f}", delta=f"hasard {EVALUATION['random_recall_at_10pct']:.3f}", delta_color="inverse")
        metrics[3].metric("Precision@10 %", f"{EVALUATION['precision_at_10pct']:.3f}", delta=f"hasard {EVALUATION['random_precision_at_10pct']:.3f}", delta_color="inverse")
    comparison = pd.DataFrame([
        {"Capacité": f"{capacity} %", "Recall modèle": EVALUATION[f"recall_at_{capacity}pct"], "Recall hasard": EVALUATION[f"random_recall_at_{capacity}pct"], "Precision modèle": EVALUATION[f"precision_at_{capacity}pct"], "Precision hasard": EVALUATION[f"random_precision_at_{capacity}pct"]}
        for capacity in (5, 10, 20)
    ])
    with st.container(border=True):
        st.subheader("Priorisation selon la capacité")
        st.dataframe(comparison, hide_index=True, width="stretch")
    confusion = EVALUATION["confusion_matrix"]
    st.info(f"Au seuil 0,5 : TN={confusion['tn']}, FP={confusion['fp']}, FN={confusion['fn']}, TP={confusion['tp']}; rappel={EVALUATION['recall']:.3f}. L’accuracy élevée reflète surtout la classe majoritaire et ne justifie pas le modèle.")
    st.subheader("Variables utilisées par le modèle")
    importance = global_importance(PIPELINE)
    if importance.empty:
        st.info("Cet artefact ne fournit pas d’importance globale exploitable.")
    else:
        st.caption("Importance d’impureté globale des arbres : ni explication individuelle, ni causalité. Sa stabilité entre jeux d’apprentissage n’a pas été mesurée.")
        st.bar_chart(importance.head(12).set_index("feature")["importance"])
    with st.expander("Données, interprétation et limites"):
        st.markdown("""
- Les scénarios sont synthétiques et pédagogiques, inspirés de marges EIPS publiées; aucune microdonnée individuelle EIPS n’est utilisée.
- La probabilité affichée est une sortie du modèle, pas un risque clinique calibré. Aucune catégorie « malade/sain » ou recommandation de soins n’est produite.
- Le modèle ne dépasse pas la référence aléatoire au niveau de capacité de 5 %, 10 % ou 20 % sur le holdout retenu.
- Les observations testées et les résultats TDR manquants limitent l’interprétation; les métriques ne valident pas le classement des enfants non testés.
- Documentation : `docs/METHODOLOGIE_DONNEES_SYNTHETIQUES.md`, `docs/LIMITES_SCIENTIFIQUES.md` et `PALUSCORE_ANALYSE_COMPLETE.ipynb`.
""")

st.markdown("---")
st.caption("PaluScore · démonstrateur universitaire · scores temporaires à la session · aucune persistance · non destiné aux soins")
