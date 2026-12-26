import smtplib
from email.message import EmailMessage

import streamlit as st


def envoyer_mail(nom_fichier, p_malware, est_malveillant):
    """Envoie un mail après chaque analyse (fichier légitime ou malveillant)."""
    verdict = "MALVEILLANT" if est_malveillant else "légitime"

    message = EmailMessage()
    message["Subject"] = f"CyberScan : fichier {verdict}"
    message["From"] = st.secrets["EMAIL_EXPEDITEUR"]
    message["To"] = st.secrets["EMAIL_DESTINATAIRE"]
    message.set_content(
        f"Fichier analysé : {nom_fichier}\n"
        f"Résultat : {verdict}\n"
        f"Probabilité de malware : {p_malware:.1%}\n"
    )

    with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=20) as serveur:
        serveur.login(st.secrets["EMAIL_EXPEDITEUR"],
                      st.secrets["EMAIL_MOT_DE_PASSE"])
        serveur.send_message(message)
