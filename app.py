"""CyberScan : détection de fichiers exécutables malveillants (TP Master IABD)."""
import hashlib
import io
import os
import smtplib
import ssl
from email.message import EmailMessage

import pandas as pd
import pefile
import requests
import streamlit as st
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

st.set_page_config(page_title="CyberScan · Détection de malware", page_icon="🛡️", layout="centered")

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=Inter:wght@400;600&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background: radial-gradient(1100px 560px at 50% -12%, #FBDDBA 0%, #F7F3E6 48%, #EDF0E1 100%); }
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 2.2rem; max-width: 820px; }
.hero { text-align: center; margin-bottom: 1.6rem; }
.badge { display: inline-block; padding: .25rem .8rem; border-radius: 999px; font-size: .8rem;
         background: rgba(232,150,63,.16); color: #B5651D; border: 1px solid rgba(232,150,63,.45); }
.hero h1 { font-family: 'Space Grotesk', sans-serif; font-size: 2.7rem; margin: .7rem 0 .3rem; color: #2B2A24; }
.hero p { color: #6F6C5A; font-size: 1.05rem; margin: 0; }
.card { background: rgba(255,253,247,.85); border: 1px solid #E6E0CB; border-radius: 16px;
        padding: 1.1rem 1.3rem; margin: .8rem 0; color: #3B392F; box-shadow: 0 1px 3px rgba(90,70,20,.06); }
.verdict { display: flex; align-items: center; gap: 1rem; border-radius: 18px; padding: 1.3rem 1.5rem; margin: 1rem 0 .6rem; }
.verdict .ico { font-size: 2.6rem; line-height: 1; }
.verdict .t { font-family: 'Space Grotesk', sans-serif; font-size: 1.6rem; font-weight: 700; color: #2B2A24; }
.verdict .s { color: #4A483C; }
.verdict.safe { background: linear-gradient(135deg, rgba(94,155,110,.22), rgba(94,155,110,.06)); border: 1px solid rgba(94,155,110,.6); }
.verdict.bad { background: linear-gradient(135deg, rgba(200,85,61,.22), rgba(200,85,61,.06)); border: 1px solid rgba(200,85,61,.6); }
.gauge { height: 12px; border-radius: 999px; background: rgba(60,50,20,.10); overflow: hidden; margin: .2rem 0 1rem; }
.gauge > div { height: 100%; border-radius: 999px; }
.meta { color: #7A7766; font-size: .88rem; word-break: break-all; }
[data-testid="stFileUploaderDropzone"] { border: 2px dashed rgba(232,150,63,.7); border-radius: 16px; background: rgba(255,253,247,.75); }
.stTabs [data-baseweb="tab"] { font-weight: 600; }
</style>
""",
    unsafe_allow_html=True,
)

FEATURES = [
    "AddressOfEntryPoint",
    "MajorLinkerVersion",
    "MajorImageVersion",
    "MajorOperatingSystemVersion",
    "DllCharacteristics",
    "SizeOfStackReserve",
    "NumberOfSections",
    "ResourceSize",
]
MAX_MO = 200
DATASET = "dataset.csv"  # données étiquetées (celles du prof), placées à côté de app.py


@st.cache_resource(show_spinner="Entraînement et comparaison des 5 algorithmes…", max_entries=3)
def pipeline(contenu: bytes, colonnes=None):
    """Déroule les 8 étapes sur un CSV étiqueté."""
    # 1. Importer le dataset, puis le nettoyer
    df = pd.read_csv(io.BytesIO(contenu))
    importees = len(df)
    if "legitimate" not in df.columns:
        raise ValueError("la colonne legitimate (0 = malveillant, 1 = légitime) est absente.")
    if colonnes is None:  # toutes les colonnes numériques, quel que soit leur nombre
        colonnes = [c for c in df.select_dtypes(include=["number", "bool"]).columns if c != "legitimate"]
    absentes = [c for c in colonnes if c not in df.columns]
    if absentes or not colonnes:
        raise ValueError("features manquantes : " + (", ".join(absentes) or "aucune colonne numérique"))
    df = df[list(colonnes) + ["legitimate"]].dropna().drop_duplicates()
    if set(df["legitimate"].unique()) != {0, 1}:
        raise ValueError("la colonne legitimate doit contenir des 0 et des 1.")
    # 2. Séparer les features et le label
    X, y = df[list(colonnes)], df["legitimate"].astype(int)
    # 3. Diviser en données d'entraînement (80 %) et de test (20 %)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    # 4. Choisir les algorithmes
    algos = {
        "Arbre de décision": DecisionTreeClassifier(max_depth=12, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=42),
        "Régression logistique": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
    }
    resultats = []
    for nom, algo in algos.items():
        algo.fit(X_train, y_train)  # 5. Entraîner
        y_pred = algo.predict(X_test)  # 6. Tester
        resultats.append({  # 7. Évaluer
            "Modèle": nom,
            "Accuracy": round(accuracy_score(y_test, y_pred), 3),
            "Précision": round(precision_score(y_test, y_pred, pos_label=0, zero_division=0), 3),
            "Rappel": round(recall_score(y_test, y_pred, pos_label=0, zero_division=0), 3),
            "F1": round(f1_score(y_test, y_pred, pos_label=0, zero_division=0), 3),
        })
    res = pd.DataFrame(resultats).sort_values("F1", ascending=False).reset_index(drop=True)
    meilleur = res.loc[0, "Modèle"]
    # 8. Déployer : chaque algorithme est ré-entraîné sur toutes les données avant d'être utilisé
    modeles = {nom: clone(algo).fit(X, y) for nom, algo in algos.items()}
    etapes = [
        f"Dataset importé : {importees} lignes, {len(df)} après nettoyage",
        f"Features (X) : {len(colonnes)} colonnes ; label (y) : legitimate",
        f"Entraînement : {len(X_train)} lignes ; test : {len(X_test)} lignes",
        "Algorithmes choisis : " + ", ".join(algos),
        "Les 5 modèles sont entraînés sur les mêmes données d'entraînement",
        "Les 5 modèles sont testés sur les mêmes données de test",
        f"Évaluation : meilleur F1 pour {meilleur}",
        f"Déploiement : {meilleur} donne le verdict",
    ]
    return {"model": modeles[meilleur], "modeles": modeles, "meilleur": meilleur,
            "resultats": res, "etapes": etapes}


def bundle_reference():
    """Pipeline sur le dataset du dépôt (pour un .exe ou un CSV sans label)."""
    if not os.path.exists(DATASET):
        return None
    with open(DATASET, "rb") as f:
        return pipeline(f.read(), FEATURES)  # les features qu'on sait extraire d'un exécutable


def afficher_etapes(b):
    st.markdown("**Les 8 étapes**")
    st.markdown("\n".join(f"{i}. {e}" for i, e in enumerate(b["etapes"], 1)))
    st.markdown("**Comparaison des 5 algorithmes (mesurée sur les données de test)**")
    st.dataframe(b["resultats"], hide_index=True, use_container_width=True)
    st.success(f"Algorithme le plus performant : {b['meilleur']}")


def extraire(donnees: bytes) -> pd.DataFrame:
    """Lit l'en-tête PE du fichier (sans jamais l'exécuter) et renvoie les 8 caractéristiques."""
    pe = pefile.PE(data=donnees)
    o = pe.OPTIONAL_HEADER
    resource = pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_RESOURCE"]
    valeurs = [
        o.AddressOfEntryPoint,
        o.MajorLinkerVersion,
        o.MajorImageVersion,
        o.MajorOperatingSystemVersion,
        o.DllCharacteristics,
        o.SizeOfStackReserve,
        pe.FILE_HEADER.NumberOfSections,
        o.DATA_DIRECTORY[resource].Size if len(o.DATA_DIRECTORY) > resource else 0,
    ]
    pe.close()
    return pd.DataFrame([valeurs], columns=FEATURES)


def proba_malware(X: pd.DataFrame, m):
    idx = list(m.classes_).index(0)  # dans le dataset : 0 = malveillant, 1 = légitime
    return m.predict_proba(X[list(m.feature_names_in_)])[:, idx]


# ---------- alertes (e-mail et SMS) ----------
def secret(section):
    # Streamlit Cloud : section [email] ou [twilio] dans les Secrets
    try:
        return dict(st.secrets[section])
    except Exception:
        pass
    # Hugging Face : secrets à plat, par exemple EMAIL_EXPEDITEUR ou TWILIO_SID
    prefixe = section.upper() + "_"
    return {k[len(prefixe):].lower(): v for k, v in os.environ.items() if k.startswith(prefixe)}


def envoyer_mail(nom, sha, p):
    cfg = secret("email")
    if not cfg:
        return None
    msg = EmailMessage()
    if p >= 0.5:
        msg["Subject"] = f"⚠️ CyberScan : fichier malveillant détecté ({nom})"
        resultat = "MALVEILLANT"
    else:
        msg["Subject"] = f"✅ CyberScan : aucun malware détecté ({nom})"
        resultat = "légitime"
    msg["From"] = cfg["expediteur"]
    msg["To"] = cfg["destinataire"]
    msg.set_content(
        f"Fichier : {nom}\nRésultat : {resultat}\nProbabilité de malware : {p:.1%}\n\n"
        "Le fichier n'a pas été exécuté : seul son en-tête a été lu."
    )
    with smtplib.SMTP_SSL("smtp.gmail.com", 465, context=ssl.create_default_context(), timeout=20) as s:
        s.login(cfg["expediteur"], cfg["mot_de_passe_application"])
        s.send_message(msg)
    return True


def envoyer_sms(nom, sha, p):
    cfg = secret("twilio")
    if not cfg:
        return None
    r = requests.post(
        f"https://api.twilio.com/2010-04-01/Accounts/{cfg['sid']}/Messages.json",
        data={
            "From": cfg["numero_twilio"],
            "To": cfg["destinataire"],
            "Body": f"CyberScan : fichier malveillant détecté ({nom}), probabilité {p:.0%}.",
        },
        auth=(cfg["sid"], cfg["token"]),
        timeout=20,
    )
    r.raise_for_status()
    return True


def alerter(nom, sha, p):
    deja = st.session_state.setdefault("alertes", set())
    if sha in deja:
        return ["Notification déjà envoyée pour ce fichier."]
    canaux = [("E-mail", envoyer_mail)]
    if p >= 0.5:  # le SMS reste réservé aux fichiers malveillants
        canaux.append(("SMS", envoyer_sms))
    messages = []
    for label, fonction in canaux:
        try:
            res = fonction(nom, sha, p)
            messages.append(f"{label} envoyé" if res else f"{label} non configuré")
        except Exception as e:
            messages.append(f"{label} : échec ({type(e).__name__})")
    if any(m.endswith("envoyé") for m in messages):
        deja.add(sha)
    return messages


def afficher_verdict(p):
    if p >= 0.5:
        classe, ico, titre, couleur = "bad", "🚨", "Fichier malveillant", "#C8553D"
    else:
        classe, ico, titre, couleur = "safe", "✅", "Fichier légitime", "#5E9B6E"
    st.markdown(
        f'<div class="verdict {classe}"><div class="ico">{ico}</div><div>'
        f'<div class="t">{titre}</div><div class="s">Probabilité de malware : {p:.1%}</div></div></div>'
        f'<div class="gauge"><div style="width:{p * 100:.1f}%; background:{couleur}"></div></div>',
        unsafe_allow_html=True,
    )


# ---------- page ----------
st.markdown(
    """
<div class="hero">
  <span class="badge">🛡️ Analyse par apprentissage automatique</span>
  <h1>CyberScan</h1>
  <p>Déposez un fichier exécutable : le modèle dit s'il est légitime ou malveillant.</p>
</div>
""",
    unsafe_allow_html=True,
)

onglet_scan, onglet_algos, onglet_info = st.tabs(["🔍 Analyser", "📊 Les 5 algorithmes", "ℹ️ Comment ça marche"])

with onglet_scan:
    fichier = st.file_uploader(
        "Glissez un fichier exécutable Windows ici",
        help=f"Taille maximale : {MAX_MO} Mo. Le fichier n'est jamais exécuté.",
    )
    if fichier is not None:
        donnees = fichier.getvalue()
        if len(donnees) > MAX_MO * 1024 * 1024:
            st.error(f"Fichier trop volumineux (maximum {MAX_MO} Mo).")
        else:
            sha = hashlib.sha256(donnees).hexdigest()
            try:
                X = extraire(donnees)
            except pefile.PEFormatError:
                st.error("Ce fichier n'est pas un exécutable Windows (format PE) valide.")
            else:
                bundle = bundle_reference()
                if bundle is None:
                    st.error(f"Ajoutez le fichier {DATASET} au dépôt : sans lui, aucun entraînement possible.")
                    st.stop()
                st.markdown("**Transformation de l'exécutable en features** (pefile lit l'en-tête, pandas crée le tableau)")
                st.dataframe(X, hide_index=True, use_container_width=True)
                afficher_etapes(bundle)
                p = float(proba_malware(X, bundle["model"])[0])
                afficher_verdict(p)
                st.markdown(
                    f'<div class="meta">📄 {fichier.name} · {len(donnees) / 1024:.0f} Ko<br>SHA-256 : {sha}</div>',
                    unsafe_allow_html=True,
                )
                # notification dans les deux cas (malveillant ou légitime)
                for m in alerter(fichier.name, sha, p):
                    st.caption("🔔 " + m)
                st.markdown("**Avis des algorithmes sur ce fichier**")
                lignes = []
                for nom, m in bundle["modeles"].items():
                    pm = float(proba_malware(X, m)[0])
                    lignes.append({
                        "Algorithme": ("⭐ " if nom == bundle["meilleur"] else "") + nom,
                        "P(malware)": f"{pm:.1%}",
                        "Avis": "🚨 Malveillant" if pm >= 0.5 else "✅ Légitime",
                    })
                st.dataframe(pd.DataFrame(lignes), hide_index=True, use_container_width=True)
                n_avis = sum("Malveillant" in l["Avis"] for l in lignes)
                st.caption(f"{n_avis} algorithme(s) sur {len(lignes)} jugent ce fichier malveillant. "
                           "⭐ = meilleur algorithme : c'est lui qui donne le verdict officiel.")

    with st.expander("Option : analyser un fichier CSV de caractéristiques (plusieurs lignes)"):
        csv = st.file_uploader("Fichier CSV (colonne legitimate pour entraîner)", type=["csv"], key="csv")
        if csv is not None:
            table = pd.read_csv(csv)
            try:
                if "legitimate" in table.columns:
                    bundle = pipeline(csv.getvalue())  # les 8 étapes sur CE fichier
                else:
                    bundle = bundle_reference()
                    if bundle is None:
                        raise ValueError(f"pas de colonne legitimate, et {DATASET} est absent.")
                    st.info(f"Ce CSV n'a pas la colonne legitimate : l'entraînement se fait sur {DATASET}.")
                features = list(bundle["model"].feature_names_in_)
                manquantes = [c for c in features if c not in table.columns]
                if manquantes:
                    raise ValueError("colonnes manquantes : " + ", ".join(manquantes))
                table = table.dropna(subset=features)
            except ValueError as e:
                st.error(f"Analyse impossible : {e}")
            else:
                afficher_etapes(bundle)
                p_lignes = proba_malware(table, bundle["model"])
                n_mal = int((p_lignes >= 0.5).sum())
                c1, c2, c3 = st.columns(3)
                c1.metric("Lignes analysées", len(table))
                c2.metric("Malveillantes", n_mal)
                c3.metric("Légitimes", len(table) - n_mal)

                st.markdown("**Détection ligne par ligne (1 000 premières lignes)**")
                table["Verdict"] = ["🚨 Malveillant" if v >= 0.5 else "✅ Légitime" for v in p_lignes]
                table["P(malware)"] = p_lignes.round(3)
                st.dataframe(table.head(1000), use_container_width=True)
                st.download_button("Télécharger tous les résultats", table.to_csv(index=False),
                                   "resultats.csv", "text/csv")

                # notification dans les deux cas
                sha_csv = hashlib.sha256(csv.getvalue()).hexdigest()
                for m in alerter(f"{csv.name} ({n_mal} lignes malveillantes)", sha_csv, float(p_lignes.max())):
                    st.caption("🔔 " + m)

with onglet_algos:
    reference = bundle_reference()
    if reference is None:
        st.info(f"Ajoutez {DATASET} au dépôt, ou déposez un CSV dans l'onglet Analyser.")
    else:
        afficher_etapes(reference)
        st.bar_chart(reference["resultats"].set_index("Modèle")[["Accuracy", "F1"]])

with onglet_info:
    st.markdown(
        """
<div class="card">
<b>Le trajet d'un fichier</b><br><br>
📄 Fichier déposé &nbsp;→&nbsp; 🔎 lecture de l'en-tête (8 valeurs) &nbsp;→&nbsp; 🤖 modèle &nbsp;→&nbsp; ✅ ou 🚨 &nbsp;→&nbsp; 📧 notification par e-mail
</div>
<div class="card">
<b>Les 8 caractéristiques lues</b><br>
Point d'entrée du programme, versions du compilateur et du système, options de sécurité (DLL), taille de la pile,
nombre de sections et taille des ressources. Elles viennent de l'en-tête du fichier : <b>le programme n'est jamais lancé</b>.
</div>
<div class="card">
<b>Limites</b><br>
Le modèle ne regarde que l'en-tête, pas le comportement du programme. C'est un outil pédagogique,
pas un antivirus : un fichier jugé légitime n'est pas pour autant garanti sans danger.
</div>
""",
        unsafe_allow_html=True,
    )
