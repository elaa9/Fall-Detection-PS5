"""
FallCare — Admin Dashboard (Port 8502)
"""

from datetime import datetime
import os
import time
import pandas as pd
import streamlit as st

from backend.database import (
    EVIDENCE_DIR, add_resident, get_all_incidents, get_all_residents,
    get_incident_counts, get_incidents_by_resident, init_db, update_incident_status,
)
from backend.notifications import notification_service

st.set_page_config(
    page_title="FallCare — Admin",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

init_db()

st.markdown("""
<style>
[data-testid="stMetric"] {
    background: linear-gradient(145deg, #1e293b, #0f172a);
    border: 1px solid #334155;
    border-radius: 10px;
    padding: 14px 18px;
}
[data-testid="stMetricLabel"] { color: #94a3b8 !important; font-size: 0.82rem !important; font-weight: 600; text-transform: uppercase; letter-spacing: 0.5px; }
[data-testid="stMetricValue"] { color: #f8fafc !important; font-size: 1.8rem !important; font-weight: 700; }
.badge-pending  { background:rgba(239,68,68,.2);  color:#ef4444; border:1px solid #ef4444; padding:2px 8px; border-radius:5px; font-size:.78rem; font-weight:600; }
.badge-confirmed{ background:rgba(16,185,129,.2); color:#10b981; border:1px solid #10b981; padding:2px 8px; border-radius:5px; font-size:.78rem; font-weight:600; }
.badge-false    { background:rgba(245,158,11,.2); color:#f59e0b; border:1px solid #f59e0b; padding:2px 8px; border-radius:5px; font-size:.78rem; font-weight:600; }
.badge-resolved { background:rgba(59,130,246,.2); color:#3b82f6; border:1px solid #3b82f6; padding:2px 8px; border-radius:5px; font-size:.78rem; font-weight:600; }
.risk-critical  { background:#ef4444; color:#fff; padding:2px 8px; border-radius:4px; font-weight:700; font-size:.74rem; }
.risk-high      { background:#f97316; color:#fff; padding:2px 8px; border-radius:4px; font-weight:700; font-size:.74rem; }
.risk-medium    { background:#eab308; color:#000; padding:2px 8px; border-radius:4px; font-weight:700; font-size:.74rem; }
.risk-low       { background:#10b981; color:#fff; padding:2px 8px; border-radius:4px; font-weight:700; font-size:.74rem; }
</style>
""", unsafe_allow_html=True)

# ---------- Sidebar ----------
with st.sidebar:
    st.title("🏥 FallCare")
    st.link_button("📹 Moniteur Caméra", "http://localhost:8501", width="stretch")
    st.divider()

    admin_page = st.radio("Navigation", [
        "🚨 Incidents",
        "📊 Statistiques",
        "👥 Résidents",
        "⚙️ Configuration Email",
    ], index=0)

    st.divider()
    c1, c2 = st.columns(2)
    with c1:
        if st.button("🔄 Rafraîchir", width="stretch"):
            notification_service.reload_from_env()
            st.rerun()
    with c2:
        if st.checkbox("Auto 10s"):
            time.sleep(10)
            st.rerun()
    st.caption(f"🕒 {datetime.now().strftime('%H:%M:%S')}")


# ==========================================================================
# PAGE 1 — INCIDENTS
# ==========================================================================
if admin_page == "🚨 Incidents":
    counts = get_incident_counts()

    if counts["pending"] > 0:
        st.error(f"🚨 **{counts['pending']} alerte(s) en attente**", icon="⚠️")

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        st.metric("Total", counts["total"], border=True)
    with k2:
        st.metric("En attente", counts["pending"],
                  delta="Intervention requise" if counts["pending"] > 0 else "OK",
                  delta_color="inverse", border=True)
    with k3:
        st.metric("Confirmées", counts["confirmed"],
                  f"{round(counts['confirmed']/max(counts['total'],1)*100)}%", border=True)
    with k4:
        st.metric("Fausses alertes", counts["false_alarms"],
                  f"{round(counts['false_alarms']/max(counts['total'],1)*100)}%",
                  delta_color="inverse", border=True)
    with k5:
        st.metric("Résolus", counts["resolved"], border=True)

    st.divider()

    recent_notifs = notification_service.get_recent_in_app_alerts()
    if recent_notifs:
        with st.container(border=True):
            st.markdown("##### 🔔 Dernières alertes")
            for n in recent_notifs[:3]:
                color = "red" if n["risk_level"].lower() in ("critical", "high") else "orange"
                st.caption(f"**{n['time']}** — {n['message']} | :{color}[{n['risk_level'].upper()}]")

    f1, f2, f3 = st.columns([4, 4, 3])
    with f1:
        status_filter = st.segmented_control(
            "Statut",
            ["TOUS", "EN_ATTENTE", "CONFIRME", "FAUSSE_ALERTE", "RESOLU"],
            default="EN_ATTENTE" if counts["pending"] > 0 else "TOUS",
        )
    with f2:
        residents_list = get_all_residents()
        room_choices = ["Toutes"] + sorted(set(r["room"] for r in residents_list))
        room_filter = st.selectbox("Chambre", room_choices)
    with f3:
        sort_order = st.selectbox("Tri", ["Récents d'abord", "Anciens d'abord"])

    incidents = get_all_incidents(status_filter=status_filter if status_filter != "TOUS" else None, limit=60)
    if room_filter != "Toutes":
        incidents = [i for i in incidents if i.get("room") == room_filter]
    if sort_order == "Anciens d'abord":
        incidents = list(reversed(incidents))

    if not incidents:
        st.info("Aucun incident.")
    else:
        st.caption(f"{len(incidents)} incident(s)")
        for inc in incidents:
            status = inc["status"]
            status_style = {"EN_ATTENTE": "badge-pending", "CONFIRME": "badge-confirmed",
                            "FAUSSE_ALERTE": "badge-false", "RESOLU": "badge-resolved"}.get(status, "badge-pending")
            status_label = {"EN_ATTENTE": "🚨 EN ATTENTE", "CONFIRME": "✅ CONFIRMÉ",
                            "FAUSSE_ALERTE": "⚠️ FAUSSE ALERTE", "RESOLU": "🛡️ RÉSOLU"}.get(status, status)
            risk_val = str(inc.get("risk_level", "MEDIUM")).upper()
            risk_class = {"CRITICAL": "risk-critical", "HIGH": "risk-high",
                          "MEDIUM": "risk-medium", "LOW": "risk-low"}.get(risk_val, "risk-medium")

            with st.container(border=True):
                h1, h2, h3 = st.columns([6, 3, 3])
                with h1:
                    st.markdown(
                        f"### #{inc['id']} — **{inc['room']}** "
                        f"<span class='{status_style}'>{status_label}</span> "
                        f"<span class='{risk_class}'>{risk_val}</span>",
                        unsafe_allow_html=True,
                    )
                    st.caption(f"🕒 {inc['timestamp_wall']} | `{inc['event_id']}` | Cam `{inc['camera_id']}`")
                with h2:
                    st.metric("Score", f"{inc['fall_score']:.2f}", f"{inc['ground_position_duration']:.1f}s au sol")
                with h3:
                    st.markdown(f"**Résident :** {inc['resident_name'] or 'Non assigné'}")

                b1, b2, b3 = st.columns(3)
                with b1:
                    st.markdown("##### 📐 Cinématique")
                    st.markdown(f"- Conf. YOLO : `{inc['person_detection_conf']:.2f}`")
                    st.markdown(f"- Transition : `{inc['posture_transition']}`")
                    st.markdown(f"- Au sol : `{inc['ground_position_duration']:.1f}s`")
                    if inc.get("torso_angle") is not None:
                        st.markdown(f"- Angle tronc : `{inc['torso_angle']:.1f}°`")
                with b2:
                    st.markdown("##### 🧠 Qwen 3.5")
                    st.info(f"_{inc['qwen_reasoning'] or 'Détection cinématique.'}_")
                    st.warning(f"**{inc['recommended_action'] or 'Vérification requise.'}**")
                with b3:
                    st.markdown("##### 📸 Capture")
                    snap = inc.get("snapshot_path")
                    if snap and os.path.exists(snap):
                        st.image(snap, width="stretch")
                    else:
                        st.caption("Aucune capture.")

                st.divider()
                with st.form(key=f"form_{inc['id']}"):
                    a1, a2, a3 = st.columns([3, 7, 2])
                    with a1:
                        new_decision = st.selectbox(
                            "Statut",
                            ["EN_ATTENTE", "CONFIRME", "FAUSSE_ALERTE", "RESOLU"],
                            index=["EN_ATTENTE", "CONFIRME", "FAUSSE_ALERTE", "RESOLU"].index(inc["status"]),
                            key=f"sel_{inc['id']}",
                        )
                    with a2:
                        notes = st.text_input("Notes soignant", value=inc.get("admin_notes") or "",
                                              placeholder="ex. Résident relevé, aucune blessure.",
                                              key=f"notes_{inc['id']}")
                    with a3:
                        st.write("")
                        st.write("")
                        if st.form_submit_button("💾 Valider", type="primary", width="stretch"):
                            update_incident_status(inc["id"], new_decision, notes)
                            st.rerun()


# ==========================================================================
# PAGE 2 — STATISTIQUES
# ==========================================================================
elif admin_page == "📊 Statistiques":
    st.title("📊 Statistiques")

    all_incidents = get_all_incidents(limit=250)
    if not all_incidents:
        st.info("Aucune donnée.")
    else:
        df = pd.DataFrame(all_incidents)
        counts = get_incident_counts()

        o1, o2, o3, o4 = st.columns(4)
        with o1:
            st.metric("Total", counts["total"], border=True)
        with o2:
            st.metric("Taux confirmation", f"{counts['confirmed']/max(counts['total'],1)*100:.1f}%", border=True)
        with o3:
            st.metric("Fausses alertes", f"{counts['false_alarms']/max(counts['total'],1)*100:.1f}%", border=True)
        with o4:
            st.metric("Zones impactées", len(set(df["room"].dropna())), border=True)

        st.divider()
        g1, g2 = st.columns(2)
        with g1:
            with st.container(border=True):
                st.subheader("Par statut")
                st.bar_chart(df["status"].value_counts(), color="#3B82F6")
        with g2:
            with st.container(border=True):
                st.subheader("Par chambre")
                st.bar_chart(df["room"].value_counts().head(8), color="#F59E0B")

        st.subheader("Tableau des incidents")
        cols = [c for c in ["id", "event_id", "timestamp_wall", "room", "resident_name",
                             "fall_score", "risk_level", "status", "admin_notes"] if c in df.columns]
        st.dataframe(df[cols], use_container_width=True, hide_index=True)
        st.download_button("📥 Export CSV", data=df.to_csv(index=False).encode("utf-8"),
                           file_name=f"bilan_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                           mime="text/csv", type="primary")


# ==========================================================================
# PAGE 3 — RÉSIDENTS
# ==========================================================================
elif admin_page == "👥 Résidents":
    st.title("👥 Résidents")

    residents = get_all_residents()
    col_list, col_add = st.columns([7, 5])

    with col_list:
        st.subheader(f"Sous surveillance ({len(residents)})")
        search = st.text_input("🔍 Rechercher", placeholder="Nom ou chambre")
        filtered = residents
        if search:
            q = search.lower()
            filtered = [r for r in residents if q in r["name"].lower() or q in r["room"].lower()]

        for res in filtered:
            incidents = get_incidents_by_resident(res["id"])
            n = len(incidents)
            icon = "🔴" if n >= 2 else ("🟡" if n == 1 else "🟢")
            with st.expander(f"{icon} **{res['name']}** — `{res['room']}` ({res['age']} ans) | {n} chute(s)"):
                r1, r2 = st.columns(2)
                with r1:
                    st.markdown(f"**Chambre :** `{res['room']}`")
                    st.markdown(f"**Contact :** {res['emergency_contact']}")
                    st.markdown(f"**Tél :** `{res['contact_phone']}`")
                with r2:
                    st.markdown(f"**Notes médicales :**\n_{res['medical_notes'] or 'Aucune.'}_")
                st.markdown(f"---\n##### Historique ({n})")
                for inc in incidents:
                    badge = "✅ Confirmé" if inc["status"] == "CONFIRME" else f"[{inc['status']}]"
                    st.caption(f"- **{inc['timestamp_wall']}** — {badge} (Score: `{inc['fall_score']:.2f}`) — _{inc['admin_notes'] or 'Aucune note'}_")

    with col_add:
        with st.container(border=True):
            st.subheader("➕ Nouveau Résident")
            with st.form("add_resident_form"):
                new_name = st.text_input("Nom & Prénom *", placeholder="M. Jean Martin")
                new_age = st.number_input("Âge", min_value=50, max_value=120, value=82)
                new_room = st.text_input("Chambre *", value="Chambre 108")
                new_contact = st.text_input("Contact d'urgence", placeholder="Fille — Mme Sophie Martin")
                new_phone = st.text_input("Téléphone", placeholder="+33 6 12 34 56 78")
                new_med = st.text_area("Notes médicales", placeholder="Troubles de la marche, canne...")
                if st.form_submit_button("💾 Enregistrer", type="primary", width="stretch"):
                    if new_name and new_room:
                        try:
                            add_resident(new_name, new_age, new_room, new_contact, new_phone, new_med)
                            st.success(f"{new_name} enregistré !")
                            st.rerun()
                        except Exception as e:
                            st.error(f"Erreur : {e}")
                    else:
                        st.warning("Nom et chambre requis.")


# ==========================================================================
# PAGE 4 — CONFIGURATION EMAIL
# ==========================================================================
elif admin_page == "⚙️ Configuration Email":
    st.title("⚙️ Configuration SMTP")

    with st.container(border=True):
        st.subheader("État actuel (.env)")
        e1, e2, e3 = st.columns(3)
        with e1:
            st.markdown(f"**Serveur :** `{notification_service.smtp_host}:{notification_service.smtp_port}`")
        with e2:
            st.markdown(f"**Expéditeur :** `{notification_service.smtp_user}`")
        with e3:
            st.markdown(f"**Destinataire :** `{notification_service.recipient_email}`")
        st.markdown(f"**Mot de passe :** {'🟢 Configuré' if notification_service.smtp_password else '🟠 Non configuré'}")

    st.divider()

    with st.container(border=True):
        st.subheader("✏️ Modifier")
        with st.form("smtp_form"):
            s_host = st.text_input("Hôte SMTP", value=notification_service.smtp_host)
            s_port = st.number_input("Port", value=notification_service.smtp_port)
            s_user = st.text_input("Email expéditeur", value=notification_service.smtp_user)
            s_pass = st.text_input("App Password Google", type="password",
                                   value=notification_service.smtp_password,
                                   help="Compte Google → Sécurité → Mots de passe des applications")
            s_dest = st.text_input("Email destinataire", value=notification_service.recipient_email)
            if st.form_submit_button("💾 Enregistrer", type="primary", width="stretch"):
                if notification_service.save_to_env(s_host, s_port, s_user, s_pass, s_dest):
                    st.success("✅ Configuration sauvegardée !")
                    st.rerun()
                else:
                    st.error("Erreur d'écriture .env")

    with st.container(border=True):
        st.subheader("🧪 Test d'envoi")
        st.caption(f"Envoie un email test à **{notification_service.recipient_email}**")
        if st.button("📨 Envoyer un email test", type="secondary"):
            with st.spinner("Envoi..."):
                sample_snap = None
                if os.path.exists(EVIDENCE_DIR):
                    for f in os.listdir(EVIDENCE_DIR):
                        if f.lower().endswith((".jpg", ".png")):
                            sample_snap = os.path.join(EVIDENCE_DIR, f)
                            break
                ok = notification_service.notify_fall_incident(
                    event_id="TEST-001", room="Chambre 102",
                    resident_name="Mme. Jeanne Dupont", fall_score=0.96,
                    risk_level="CRITICAL",
                    qwen_reasoning="Test de validation du système d'alerte FallCare.",
                    recommended_action="Vérification physique requise en Chambre 102.",
                    snapshot_path=sample_snap,
                )
                if ok and notification_service.smtp_password:
                    st.success(f"✅ Email envoyé à {notification_service.recipient_email}")
                elif not notification_service.smtp_password:
                    st.warning("⚠️ App Password non configuré.")
                else:
                    st.error("Échec SMTP. Vérifiez vos identifiants.")

    with st.container(border=True):
        st.subheader("📜 Journal local")
        log_path = os.path.join(os.path.dirname(__file__), "data", "notifications.log")
        if os.path.exists(log_path):
            with open(log_path, "r", encoding="utf-8") as f:
                lines = f.readlines()
            st.text_area("Alertes récentes", value="".join(lines[-20:]), height=160)
        else:
            st.info("Aucun journal.")
