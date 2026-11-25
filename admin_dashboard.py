"""
FallCare — Admin Dashboard & Caregiver Supervision
Dedicated Administration & Medical Incident Management Interface for EHPAD.

Lancer : streamlit run admin_dashboard.py --server.port 8502
"""

from datetime import datetime
import os
import time
import pandas as pd
import streamlit as st

from backend.database import (
    EVIDENCE_DIR,
    add_resident,
    get_all_incidents,
    get_all_residents,
    get_incident_counts,
    get_incidents_by_resident,
    init_db,
    update_incident_status,
)
from backend.notifications import notification_service

st.set_page_config(
    page_title="FallCare — Administration EHPAD",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

init_db()

# --------------------------------------------------------------------------
# Custom CSS Styling for Professional Healthcare Admin Interface
# --------------------------------------------------------------------------
st.markdown(
    """
    <style>
    /* Metric Card Polish */
    [data-testid="stMetric"] {
        background: linear-gradient(145deg, #1e293b, #0f172a);
        border: 1px solid #334155;
        border-radius: 10px;
        padding: 14px 18px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.2);
    }
    [data-testid="stMetricLabel"] {
        color: #94a3b8 !important;
        font-size: 0.85rem !important;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    [data-testid="stMetricValue"] {
        color: #f8fafc !important;
        font-size: 1.8rem !important;
        font-weight: 700;
    }

    /* Status Badges */
    .badge-pending {
        background-color: rgba(239, 68, 68, 0.2);
        color: #ef4444;
        border: 1px solid #ef4444;
        padding: 3px 8px;
        border-radius: 6px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    .badge-confirmed {
        background-color: rgba(16, 185, 129, 0.2);
        color: #10b981;
        border: 1px solid #10b981;
        padding: 3px 8px;
        border-radius: 6px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    .badge-false {
        background-color: rgba(245, 158, 11, 0.2);
        color: #f59e0b;
        border: 1px solid #f59e0b;
        padding: 3px 8px;
        border-radius: 6px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    .badge-resolved {
        background-color: rgba(59, 130, 246, 0.2);
        color: #3b82f6;
        border: 1px solid #3b82f6;
        padding: 3px 8px;
        border-radius: 6px;
        font-size: 0.8rem;
        font-weight: 600;
    }

    /* Risk Badges */
    .risk-critical {
        background-color: #ef4444;
        color: #ffffff;
        padding: 2px 8px;
        border-radius: 4px;
        font-weight: bold;
        font-size: 0.75rem;
    }
    .risk-high {
        background-color: #f97316;
        color: #ffffff;
        padding: 2px 8px;
        border-radius: 4px;
        font-weight: bold;
        font-size: 0.75rem;
    }
    .risk-medium {
        background-color: #eab308;
        color: #000000;
        padding: 2px 8px;
        border-radius: 4px;
        font-weight: bold;
        font-size: 0.75rem;
    }
    .risk-low {
        background-color: #10b981;
        color: #ffffff;
        padding: 2px 8px;
        border-radius: 4px;
        font-weight: bold;
        font-size: 0.75rem;
    }

    /* Card Containers */
    .incident-card {
        background: #1e293b;
        border: 1px solid #334155;
        border-radius: 8px;
        padding: 16px;
        margin-bottom: 14px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------
# Sidebar & Navigation
# --------------------------------------------------------------------------
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/hospital.png", width=64)
    st.title("FallCare EHPAD")
    st.caption("Portail Administrateur & Personnel Soignant")
    st.divider()

    admin_page = st.radio(
        "Menu de Supervision",
        [
            "🚨 Alertes & Gestion des Incidents",
            "📊 Statistiques & Analyses",
            "👥 Dossiers des Résidents",
            "⚙️ Configuration & Alertes Email",
        ],
        index=0,
    )
    st.divider()

    st.info("📹 **Moniteur Caméra :**\nFlux de détection en temps réel actif sur le port **8501**.")
    st.link_button("🌐 Ouvrir la Caméra (Port 8501)", "http://localhost:8501", width="stretch")

    st.divider()
    c_ref1, c_ref2 = st.columns(2)
    with c_ref1:
        if st.button("🔄 Rafraîchir", width="stretch"):
            notification_service.reload_from_env()
            st.rerun()
    with c_ref2:
        auto_ref = st.checkbox("Auto (10s)", value=False)
        if auto_ref:
            time.sleep(10)
            st.rerun()

    st.caption(f"🕒 Mis à jour : {datetime.now().strftime('%H:%M:%S')}")


# ==========================================================================
# PAGE 1 : ALERTES & GESTION DES INCIDENTS (TRIAGE & INTERVENTION)
# ==========================================================================
if admin_page == "🚨 Alertes & Gestion des Incidents":
    counts = get_incident_counts()

    # Emergency Banner if pending alerts exist
    if counts["pending"] > 0:
        st.error(
            f"🚨 **URGENCE SOIGNANTE : {counts['pending']} alerte(s) de chute en attente de vérification immédiate !**",
            icon="⚠️",
        )

    # Top KPI Row
    st.subheader("📊 Indicateurs Clés de Supervision")
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        st.metric("Total Détections", counts["total"], delta=f"{counts['pending']} en cours", border=True)
    with k2:
        st.metric(
            "🚨 En Attente de Revue",
            counts["pending"],
            delta="Intervention Requise" if counts["pending"] > 0 else "Aucune urgence",
            delta_color="inverse",
            border=True,
        )
    with k3:
        confirm_pct = f"{round(counts['confirmed'] / max(counts['total'], 1) * 100)}%"
        st.metric("✅ Chutes Confirmées", counts["confirmed"], delta=confirm_pct, border=True)
    with k4:
        false_pct = f"{round(counts['false_alarms'] / max(counts['total'], 1) * 100)}%"
        st.metric("⚠️ Fausses Alertes", counts["false_alarms"], delta=false_pct, delta_color="inverse", border=True)
    with k5:
        st.metric("🛡️ Incidents Résolus", counts["resolved"], delta="Pris en charge", border=True)

    st.divider()

    # In-App Live Notifications Ticker
    recent_notifs = notification_service.get_recent_in_app_alerts()
    if recent_notifs:
        with st.container(border=True):
            st.markdown("##### 🔔 Dernières Alertes Notifiées par Email & Système")
            for notif in recent_notifs[:2]:
                st.caption(
                    f"⏰ **{notif['time']}** — **{notif['message']}** | Niveau : `:{'red' if notif['risk_level'].lower() in ('critical', 'high') else 'orange'}[{notif['risk_level'].upper()}]`"
                )

    # Filter & Search Bar
    st.subheader("📋 Liste des Incidents & Prise en Charge")
    f_col1, f_col2, f_col3 = st.columns([4, 4, 3])
    with f_col1:
        status_filter = st.segmented_control(
            "Filtrer par statut :",
            ["TOUS", "EN_ATTENTE", "CONFIRME", "FAUSSE_ALERTE", "RESOLU"],
            default="EN_ATTENTE" if counts["pending"] > 0 else "TOUS",
        )
    with f_col2:
        residents_list = get_all_residents()
        room_choices = ["Toutes les chambres"] + sorted(list(set([r["room"] for r in residents_list])))
        selected_room_filter = st.selectbox("Filtrer par chambre / secteur", room_choices)
    with f_col3:
        sort_order = st.selectbox("Ordre d'affichage", ["Plus récents en premier", "Plus anciens en premier"])

    incidents = get_all_incidents(
        status_filter=status_filter if status_filter != "TOUS" else None,
        limit=60,
    )

    if selected_room_filter != "Toutes les chambres":
        incidents = [i for i in incidents if i.get("room") == selected_room_filter]

    if sort_order == "Plus anciens en premier":
        incidents = list(reversed(incidents))

    if not incidents:
        st.info("✅ Aucun incident ne correspond aux filtres sélectionnés.")
    else:
        st.caption(f"{len(incidents)} incident(s) affiché(s)")

        for inc in incidents:
            status = inc["status"]
            status_style = {
                "EN_ATTENTE": "badge-pending",
                "CONFIRME": "badge-confirmed",
                "FAUSSE_ALERTE": "badge-false",
                "RESOLU": "badge-resolved",
            }.get(status, "badge-pending")

            status_label = {
                "EN_ATTENTE": "🚨 EN ATTENTE DE REVUE",
                "CONFIRME": "✅ CHUTE CONFIRMÉE",
                "FAUSSE_ALERTE": "⚠️ FAUSSE ALERTE",
                "RESOLU": "🛡️ RÉSOLU / CLÔTURÉ",
            }.get(status, status)

            risk_val = str(inc.get("risk_level", "MEDIUM")).upper()
            risk_class = {
                "CRITICAL": "risk-critical",
                "HIGH": "risk-high",
                "MEDIUM": "risk-medium",
                "LOW": "risk-low",
            }.get(risk_val, "risk-medium")

            card_border_color = "#ef4444" if status == "EN_ATTENTE" else "#334155"

            with st.container(border=True):
                # Header row of the incident card
                h_c1, h_c2, h_c3 = st.columns([6, 3, 3])
                with h_c1:
                    st.markdown(
                        f"### Incident `#{inc['id']}` — **{inc['room']}** "
                        f"<span class='{status_style}'>{status_label}</span> "
                        f"<span class='{risk_class}'>RISQUE {risk_val}</span>",
                        unsafe_allow_html=True,
                    )
                    st.caption(f"🕒 **Horodatage :** {inc['timestamp_wall']} | Événement : `{inc['event_id']}` (Caméra `{inc['camera_id']}`)")
                with h_c2:
                    st.metric("Score Chute", f"{inc['fall_score']:.2f} / 1.0", delta=f"{inc['ground_position_duration']:.1f}s au sol")
                with h_c3:
                    st.markdown(f"**Résident :** {inc['resident_name'] or 'Non assigné'}")
                    if inc.get("contact_phone"):
                        st.caption(f"📞 Contact : `{inc['contact_phone']}`")

                # Body columns: Telemetry / AI Reasoning / Snapshot / Caregiver Action
                b_c1, b_c2, b_c3 = st.columns([4, 4, 4])

                # Column 1: Telemetry
                with b_c1:
                    st.markdown("##### 📐 Mesures Cinématiques")
                    st.markdown(f"- **Confiance YOLO :** `{inc['person_detection_conf']:.2f}`")
                    st.markdown(f"- **Transition :** `{inc['posture_transition']}`")
                    st.markdown(f"- **Durée au Sol :** `{inc['ground_position_duration']:.1f} sec`")
                    if inc.get("torso_angle") is not None:
                        st.markdown(f"- **Angle Tronc :** `{inc['torso_angle']:.1f}°`")
                    if inc.get("aspect_ratio") is not None:
                        st.markdown(f"- **Ratio Bounding Box :** `{inc['aspect_ratio']:.2f}`")

                # Column 2: Reasoning & Recommendation
                with b_c2:
                    st.markdown("##### 🧠 Audit Qwen 3.5")
                    st.info(f"**Diagnostic :**\n_{inc['qwen_reasoning'] or 'Événement validé par détection cinématique.'}_")
                    st.warning(f"**Action Recommandée :**\n**{inc['recommended_action'] or 'Vérification physique requise.'}**")

                # Column 3: Snapshot & Review
                with b_c3:
                    st.markdown("##### 📸 Preuve Vidéo")
                    snap_path = inc.get("snapshot_path")
                    if snap_path and os.path.exists(snap_path):
                        st.image(snap_path, caption=f"Capture caméra #{inc['id']}", width="stretch")
                    else:
                        st.caption("Aucune photo enregistrée.")

                st.divider()

                # Action Form for Caregiver
                with st.form(key=f"form_decision_{inc['id']}"):
                    st.markdown("##### ✍️ Décision & Rapport Soignant")
                    a_c1, a_c2, a_c3 = st.columns([3, 7, 2])
                    with a_c1:
                        new_decision = st.selectbox(
                            "Statut de l'alerte :",
                            ["EN_ATTENTE", "CONFIRME", "FAUSSE_ALERTE", "RESOLU"],
                            index=["EN_ATTENTE", "CONFIRME", "FAUSSE_ALERTE", "RESOLU"].index(inc["status"]),
                            key=f"status_select_{inc['id']}",
                        )
                    with a_c2:
                        caregiver_notes = st.text_input(
                            "Observations soignant / Rapport d'intervention :",
                            value=inc.get("admin_notes") or "",
                            placeholder="ex. Résident relevé avec aide, aucune blessure constatée.",
                            key=f"notes_input_{inc['id']}",
                        )
                    with a_c3:
                        st.write("")
                        st.write("")
                        save_btn = st.form_submit_button("💾 Valider", type="primary", width="stretch")

                    if save_btn:
                        update_incident_status(inc["id"], new_decision, caregiver_notes)
                        st.success(f"Incident #{inc['id']} mis à jour -> {new_decision}")
                        st.rerun()


# ==========================================================================
# PAGE 2 : STATISTIQUES & ANALYSES GRAPHIQUES
# ==========================================================================
elif admin_page == "📊 Statistiques & Analyses":
    st.title("📊 Statistiques & Analyses des Chutes — EHPAD")
    st.caption("Analyses épidémiologiques et métriques de sécurité pour la direction et les soignants.")

    all_incidents = get_all_incidents(limit=250)

    if not all_incidents:
        st.info("Aucune donnée disponible pour le moment.")
    else:
        df = pd.DataFrame(all_incidents)

        # Overview Metrics
        counts = get_incident_counts()
        o1, o2, o3, o4 = st.columns(4)
        with o1:
            st.metric("Total des Incidents Enregistrés", counts["total"], border=True)
        with o2:
            taux_confirmation = (counts["confirmed"] / max(counts["total"], 1)) * 100
            st.metric("Taux de Confirmation de Chute", f"{taux_confirmation:.1f}%", border=True)
        with o3:
            taux_fausses = (counts["false_alarms"] / max(counts["total"], 1)) * 100
            st.metric("Taux de Fausses Alertes", f"{taux_fausses:.1f}%", border=True)
        with o4:
            chambres_touchees = len(set(df["room"].dropna()))
            st.metric("Zones / Chambres Impactées", chambres_touchees, border=True)

        st.divider()

        # Visual Charts
        g_c1, g_c2 = st.columns(2)

        with g_c1:
            with st.container(border=True):
                st.subheader("Distribution par Statut d'Intervention")
                status_counts = df["status"].value_counts()
                st.bar_chart(status_counts, color="#3B82F6")

        with g_c2:
            with st.container(border=True):
                st.subheader("Incidents par Chambre / Lieu")
                room_counts = df["room"].value_counts().head(8)
                st.bar_chart(room_counts, color="#F59E0B")

        # Table & CSV Export
        st.subheader("📋 Tableau Exhaustif des Événements")
        cols_to_show = ["id", "event_id", "timestamp_wall", "room", "resident_name", "fall_score", "risk_level", "status", "admin_notes"]
        available_cols = [c for c in cols_to_show if c in df.columns]

        st.dataframe(df[available_cols], width="stretch", hide_index=True)

        csv_bytes = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "📥 Télécharger le Bilan Médical Complet (CSV)",
            data=csv_bytes,
            file_name=f"bilan_chutes_ehpad_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            type="primary",
        )


# ==========================================================================
# PAGE 3 : DOSSIERS DES RÉSIDENTS
# ==========================================================================
elif admin_page == "👥 Dossiers des Résidents":
    st.title("👥 Fiches Médicales des Résidents & Facteurs de Risque")
    st.caption("Gestion des profils des personnes âgées, antécédents de chute et contacts d'urgence.")

    residents = get_all_residents()

    col_res_overview, col_res_add = st.columns([7, 5])

    with col_res_overview:
        st.subheader(f"📋 Résidents Sous Surveillance ({len(residents)})")

        search_query = st.text_input("🔍 Rechercher un résident par nom ou chambre :", placeholder="ex. Dupont ou 102")

        filtered_residents = residents
        if search_query:
            q = search_query.lower()
            filtered_residents = [r for r in residents if q in r["name"].lower() or q in r["room"].lower()]

        for res in filtered_residents:
            res_incidents = get_incidents_by_resident(res["id"])
            fall_count = len(res_incidents)
            risk_color = "🔴" if fall_count >= 2 else ("🟡" if fall_count == 1 else "🟢")

            with st.expander(f"{risk_color} **{res['name']}** — `{res['room']}` ({res['age']} ans) | {fall_count} chute(s)"):
                r1, r2 = st.columns(2)
                with r1:
                    st.markdown(f"**Chambre :** `{res['room']}`")
                    st.markdown(f"**Contact Famille / Tuteur :** {res['emergency_contact']}")
                    st.markdown(f"**Téléphone d'Urgence :** `{res['contact_phone']}`")
                with r2:
                    st.markdown(f"**Antécédents Médicaux :**\n_{res['medical_notes'] or 'Aucun antécédent particulier.'}_")

                st.markdown("---")
                st.markdown(f"##### Historique des chutes ({fall_count})")
                if res_incidents:
                    for r_inc in res_incidents:
                        badge = "✅ Confirmé" if r_inc["status"] == "CONFIRME" else f"[{r_inc['status']}]"
                        st.caption(
                            f"- **{r_inc['timestamp_wall']}** — `{r_inc['event_id']}` : "
                            f"**{badge}** (Score: `{r_inc['fall_score']:.2f}`) — Note : _{r_inc['admin_notes'] or 'Aucune'}_"
                        )
                else:
                    st.caption("Aucune chute enregistrée pour ce résident.")

    with col_res_add:
        with st.container(border=True):
            st.subheader("➕ Inscrire un Nouveau Résident")
            with st.form("add_resident_form"):
                new_name = st.text_input("Nom & Prénom *", placeholder="ex. M. Jean Martin")
                new_age = st.number_input("Âge", min_value=50, max_value=120, value=82)
                new_room = st.text_input("Numéro de Chambre *", value="Chambre 108")
                new_contact = st.text_input("Contact d'Urgence (Nom / Lien)", placeholder="ex. Fille - Mme Sophie Martin")
                new_phone = st.text_input("Numéro de Téléphone d'Urgence", placeholder="ex. +33 6 12 34 56 78")
                new_med = st.text_area(
                    "Notes Médicales & Facteurs de Risque de Chute :",
                    placeholder="ex. Troubles de la marche, canne, hypotenseur, antécédent AVC.",
                )
                btn_save_res = st.form_submit_button("💾 Enregistrer le Résident", type="primary", width="stretch")

                if btn_save_res and new_name and new_room:
                    try:
                        add_resident(new_name, new_age, new_room, new_contact, new_phone, new_med)
                        st.success(f"Résident {new_name} enregistré avec succès !")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Erreur lors de l'enregistrement : {e}")


# ==========================================================================
# PAGE 4 : CONFIGURATION & ALERTES EMAIL (SMTP DANS .ENV)
# ==========================================================================
elif admin_page == "⚙️ Configuration & Alertes Email":
    st.title("⚙️ Passerelle Email SMTP & Configuration .env")
    st.caption("Configuration automatique des notifications d'urgence par email envoyées au personnel soignant.")

    # Status Overview Card
    with st.container(border=True):
        st.subheader("📧 État Actuel de la Configuration (.env)")
        e1, e2, e3 = st.columns(3)
        with e1:
            st.markdown(f"**Serveur SMTP :**\n`{notification_service.smtp_host}:{notification_service.smtp_port}`")
        with e2:
            st.markdown(f"**Email Expéditeur :**\n`{notification_service.smtp_user}`")
        with e3:
            st.markdown(f"**Email de Réception d'Urgence :**\n`{notification_service.recipient_email}`")

        pwd_status = "🟢 Configuré" if notification_service.smtp_password else "🟠 Non configuré (Nécessite App Password)"
        st.markdown(f"**Mot de Passe SMTP :** {pwd_status}")

    st.divider()

    # Form to edit .env
    with st.container(border=True):
        st.subheader("✏️ Modifier la Configuration SMTP (Enregistré dans `.env`)")
        with st.form("smtp_settings_form"):
            s_host = st.text_input("Serveur SMTP Hôte", value=notification_service.smtp_host)
            s_port = st.number_input("Port SMTP", value=notification_service.smtp_port)
            s_user = st.text_input("Email Expéditeur (EHPAD / FallCare)", value=notification_service.smtp_user)
            s_pass = st.text_input(
                "Mot de Passe d'Application Google (16 caractères)",
                type="password",
                value=notification_service.smtp_password,
                help="Pour Gmail : Compte Google -> Sécurité -> Validation en 2 étapes -> Mots de passe des applications.",
            )
            s_dest = st.text_input("Email de Réception d'Urgence (Soignant de garde)", value=notification_service.recipient_email)

            btn_save = st.form_submit_button("💾 Enregistrer dans `.env`", type="primary", width="stretch")

            if btn_save:
                ok = notification_service.save_to_env(
                    smtp_host=s_host,
                    smtp_port=s_port,
                    smtp_user=s_user,
                    smtp_password=s_pass,
                    recipient_email=s_dest,
                )
                if ok:
                    st.success("✅ Configuration sauvegardée dans le fichier `.env` avec succès !")
                    st.rerun()
                else:
                    st.error("Erreur lors de l'écriture du fichier `.env`.")

    # Live Email Test Card
    with st.container(border=True):
        st.subheader("🧪 Tester la Passerelle d'Alerte")
        st.caption(f"Envoie un email d'alerte de test à **{notification_service.recipient_email}** via **{notification_service.smtp_user}**.")

        if st.button("📨 Déclencher un Email de Test d'Urgence", type="secondary"):
            with st.spinner("Envoi de l'alerte de test..."):
                sample_snap = None
                if os.path.exists(EVIDENCE_DIR):
                    for f in os.listdir(EVIDENCE_DIR):
                        if f.lower().endswith((".jpg", ".png")):
                            sample_snap = os.path.join(EVIDENCE_DIR, f)
                            break

                ok = notification_service.notify_fall_incident(
                    event_id="TEST-FALL-001",
                    room="Chambre 102",
                    resident_name="Mme. Jeanne Dupont",
                    fall_score=0.96,
                    risk_level="CRITICAL",
                    qwen_reasoning="Ceci est un test de validation du gabarit d'email d'alerte soignant.",
                    recommended_action="Vérification physique requise immédiatement en Chambre 102.",
                    snapshot_path=sample_snap,
                )
                if ok and notification_service.smtp_password:
                    st.success(f"✅ Email d'alerte envoyé avec succès à {notification_service.recipient_email} !")
                elif not notification_service.smtp_password:
                    st.warning(
                        f"⚠️ Notification enregistrée en local. Pour envoyer un vrai email, veuillez renseigner le mot de passe d'application Google dans le champ ci-dessus."
                    )
                else:
                    st.error("Échec de l'envoi SMTP. Vérifiez vos identifiants ou votre connexion internet.")

    # Local Notification Log Card
    with st.container(border=True):
        st.subheader("📜 Journal des Notifications Locales (`data/notifications.log`)")
        log_path = os.path.join(os.path.dirname(__file__), "data", "notifications.log")
        if os.path.exists(log_path):
            with open(log_path, "r", encoding="utf-8") as f:
                lines = f.readlines()
            st.text_area("Dernières alertes enregistrées :", value="".join(lines[-20:]), height=180)
        else:
            st.info("Aucun journal de notification pour le moment.")
