"""CyberScan : détection de fichiers exécutables malveillants (TP Master IABD)."""
import hashlib
import os
import smtplib
import ssl
from email.message import EmailMessage

import joblib
import pandas as pd
import pefile
import requests
import streamlit as st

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

from notification import envoyer_mail   # en haut du fichier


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
MAX_MO = 50


@st.cache_resource
def charger():
    return joblib.load("model.joblib")


bundle = charger()
modele = bundle["model"]  # le meilleur algorithme : il donne le verdict officiel
modeles = bundle.get("modeles") or {bundle["meilleur"]: modele}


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
        o.DATA_DIRECTORY[resource].Size,
    ]
    pe.close()
    return pd.DataFrame([valeurs], columns=FEATURES)


def proba_malware(X: pd.DataFrame, m=None):
    m = m or modele
    idx = list(m.classes_).index(0)  # dans le dataset : 0 = malveillant, 1 = légitime
    return m.predict_proba(X[FEATURES])[:, idx]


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
    msg["Subject"] = f"⚠️ CyberScan : fichier malveillant détecté ({nom})"
    msg["From"] = cfg["expediteur"]
    msg["To"] = cfg["destinataire"]
    msg.set_content(
        f"Fichier : {nom}\nSHA-256 : {sha}\nProbabilité de malware : {p:.1%}\n\n"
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
        return ["Alerte déjà envoyée pour ce fichier."]
    messages = []
    for label, fonction in (("E-mail", envoyer_mail), ("SMS", envoyer_sms)):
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
# après le calcul de p_malware
cle = f"{fichier.name}-{fichier.size}"
if st.session_state.get("mail_envoye") != cle:
    try:
        envoyer_mail(fichier.name, p_malware, p_malware >= 0.5)
        st.session_state["mail_envoye"] = cle
        st.success("Mail de notification envoyé.")
    except Exception as e:
        st.error(f"Mail non envoyé : {e}")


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
        type=["exe", "dll", "sys", "scr"],
        help=f"Taille maximale : {MAX_MO} Mo. Le fichier n'est jamais exécuté.",
    )
    if fichier is not None:
        donnees = fichier.getvalue()
        if len(donnees) > MAX_MO * 1024 * 1024:
            st.error(f"Fichier trop volumineux (maximum {MAX_MO} Mo).")
        else:
            sha = hashlib.sha256(donnees).hexdigest()
            try:
                with st.spinner("Analyse en cours…"):
                    X = extraire(donnees)
                    p = float(proba_malware(X)[0])
            except pefile.PEFormatError:
                st.error("Ce fichier n'est pas un exécutable Windows (format PE) valide.")
            else:
                afficher_verdict(p)
                st.markdown(
                    f'<div class="meta">📄 {fichier.name} · {len(donnees) / 1024:.0f} Ko<br>SHA-256 : {sha}</div>',
                    unsafe_allow_html=True,
                )
                if p >= 0.5:
                    for m in alerter(fichier.name, sha, p):
                        st.caption("🔔 " + m)
                st.markdown("**Avis des algorithmes sur ce fichier**")
                lignes = []
                for nom, m in modeles.items():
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
                with st.expander("Voir les 8 caractéristiques lues dans le fichier"):
                    st.dataframe(X.T.rename(columns={0: "Valeur"}), use_container_width=True)

    with st.expander("Option : analyser un fichier CSV de caractéristiques (plusieurs lignes)"):
        csv = st.file_uploader("Fichier CSV avec les 8 colonnes", type=["csv"], key="csv")
        if csv is not None:
            table = pd.read_csv(csv)
            manquantes = [c for c in FEATURES if c not in table.columns]
            if manquantes:
                st.error("Colonnes manquantes : " + ", ".join(manquantes))
            else:
                p_lignes = proba_malware(table)
                table["Verdict"] = ["Malveillant" if v >= 0.5 else "Légitime" for v in p_lignes]
                table["P(malware)"] = p_lignes.round(3)
                n_mal = int((p_lignes >= 0.5).sum())
                c1, c2 = st.columns(2)
                c1.metric("Lignes analysées", len(table))
                c2.metric("Malveillantes", n_mal)
                st.dataframe(table, use_container_width=True)
                if n_mal:
                    sha_csv = hashlib.sha256(csv.getvalue()).hexdigest()
                    for m in alerter(f"{csv.name} ({n_mal} lignes)", sha_csv, float(p_lignes.max())):
                        st.caption("🔔 " + m)

with onglet_algos:
    st.markdown(
        f'<div class="card">Cinq algorithmes ont été entraînés et comparés sur les mêmes données. '
        f'Le meilleur, <b>{bundle["meilleur"]}</b>, donne le verdict officiel. Ces scores ont été mesurés une seule fois, '
        f'pendant l\'entraînement, sur 20 % des données mises de côté : ils ne changent pas selon le fichier déposé.</div>',
        unsafe_allow_html=True,
    )
    res = bundle["resultats"]
    st.dataframe(res, use_container_width=True, hide_index=True)
    st.bar_chart(res.set_index("Modèle")[["Accuracy", "F1"]])

with onglet_info:
    st.markdown(
        """
<div class="card">
<b>Le trajet d'un fichier</b><br><br>
📄 Fichier déposé &nbsp;→&nbsp; 🔎 lecture de l'en-tête (8 valeurs) &nbsp;→&nbsp; 🤖 modèle &nbsp;→&nbsp; ✅ ou 🚨 &nbsp;→&nbsp; 📧 alerte si malveillant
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
