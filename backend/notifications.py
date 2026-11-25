"""
Notification Service — FallCare EHPAD
SMTP email alerts + in-app notifications.
"""

from datetime import datetime
from email.mime.image import MIMEImage
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
import logging
import os
import smtplib
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))
LOG_FILE = os.path.join(PROJECT_ROOT, "data", "notifications.log")
ENV_FILE = os.path.join(PROJECT_ROOT, ".env")


def load_env(env_path: Optional[str] = None):
    target = env_path or ENV_FILE
    if os.path.exists(target):
        try:
            with open(target, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#") and "=" in line:
                        key, val = line.split("=", 1)
                        os.environ[key.strip()] = val.strip().strip("'\"")
        except Exception as e:
            logger.warning("Could not read .env: %s", e)


load_env()


class NotificationService:

    def __init__(self, smtp_host=None, smtp_port=None, smtp_user=None,
                 smtp_password=None, recipient_email=None):
        load_env()
        self.smtp_host = smtp_host or os.getenv("SMTP_HOST", "smtp.gmail.com")
        self.smtp_port = smtp_port or int(os.getenv("SMTP_PORT", "587"))
        self.smtp_user = smtp_user or os.getenv("SMTP_USER", "uniflow700@gmail.com")
        self.smtp_password = smtp_password or os.getenv("SMTP_PASSWORD", "")
        self.recipient_email = recipient_email or os.getenv("RECIPIENT_EMAIL", "hmidaelaa9@gmail.com")
        self._in_app_alerts: List[Dict[str, Any]] = []

    def reload_from_env(self):
        load_env()
        self.smtp_host = os.getenv("SMTP_HOST", "smtp.gmail.com")
        self.smtp_port = int(os.getenv("SMTP_PORT", "587"))
        self.smtp_user = os.getenv("SMTP_USER", "uniflow700@gmail.com")
        self.smtp_password = os.getenv("SMTP_PASSWORD", "")
        self.recipient_email = os.getenv("RECIPIENT_EMAIL", "hmidaelaa9@gmail.com")

    def save_to_env(self, smtp_host, smtp_port, smtp_user, smtp_password, recipient_email) -> bool:
        try:
            self.smtp_host = smtp_host
            self.smtp_port = int(smtp_port)
            self.smtp_user = smtp_user
            self.smtp_password = smtp_password
            self.recipient_email = recipient_email
            for k, v in [("SMTP_HOST", smtp_host), ("SMTP_PORT", str(smtp_port)),
                         ("SMTP_USER", smtp_user), ("SMTP_PASSWORD", smtp_password),
                         ("RECIPIENT_EMAIL", recipient_email)]:
                os.environ[k] = str(v)
            content = (
                "APP_NAME=FallCare\n"
                f"SMTP_HOST={smtp_host}\nSMTP_PORT={smtp_port}\n"
                f"SMTP_USER={smtp_user}\nSMTP_PASSWORD={smtp_password}\n"
                f"RECIPIENT_EMAIL={recipient_email}\n"
            )
            with open(ENV_FILE, "w", encoding="utf-8") as f:
                f.write(content)
            return True
        except Exception as e:
            logger.error("Failed to write .env: %s", e)
            return False

    def notify_fall_incident(self, event_id: str, room: str, resident_name: str,
                             fall_score: float, risk_level: str, qwen_reasoning: str,
                             recommended_action: str, snapshot_path: Optional[str] = None) -> bool:
        now_str = datetime.now().strftime("%H:%M:%S")
        alert = {
            "event_id": event_id, "time": now_str, "room": room,
            "resident": resident_name or "Non assigné",
            "fall_score": fall_score, "risk_level": risk_level,
            "message": f"🚨 Chute détectée — {room} ({resident_name}) Score: {fall_score:.2f}",
        }
        self._in_app_alerts.insert(0, alert)
        if len(self._in_app_alerts) > 50:
            self._in_app_alerts.pop()
        self._log_notification(alert)
        if self.smtp_user and self.smtp_password:
            return self._send_email(event_id, room, resident_name, fall_score,
                                    risk_level, qwen_reasoning, recommended_action, snapshot_path)
        return True

    def _log_notification(self, alert: Dict[str, Any]):
        try:
            os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
            with open(LOG_FILE, "a", encoding="utf-8") as f:
                f.write(f"[{datetime.now().isoformat()}] {alert['message']}\n")
        except Exception as e:
            logger.error("Log write failed: %s", e)

    def _send_email(self, event_id, room, resident_name, fall_score,
                    risk_level, qwen_reasoning, recommended_action,
                    snapshot_path: Optional[str] = None) -> bool:
        try:
            app_name = os.getenv("APP_NAME", "FallCare")
            risk_upper = risk_level.upper()
            timestamp_str = datetime.now().strftime("%d/%m/%Y à %H:%M:%S")

            header_color = "#b91c1c" if risk_upper in ("CRITICAL", "HIGH") else "#c2410c"
            badge_bg = "#dc2626" if risk_upper in ("CRITICAL", "HIGH") else "#ea580c"

            # Build the outer message: mixed (supports attachments)
            msg = MIMEMultipart("mixed")
            msg["Subject"] = f"🚨 [{app_name}] Chute Détectée — {room} ({resident_name or 'Résident'})"
            msg["From"] = f"{app_name} <{self.smtp_user}>"
            msg["To"] = self.recipient_email
            msg["X-Priority"] = "1"
            msg["Importance"] = "high"

            # Inner alternative part (text + html)
            alt = MIMEMultipart("alternative")

            # Plain-text fallback
            plain = (
                f"[{app_name}] ALERTE CHUTE\n\n"
                f"Chambre : {room}\n"
                f"Résident : {resident_name or 'Non assigné'}\n"
                f"Score : {fall_score:.2f} ({round(fall_score * 100)}%)\n"
                f"Risque : {risk_upper}\n"
                f"Date : {timestamp_str}\n"
                f"Réf : {event_id}\n\n"
                f"Diagnostic IA : {qwen_reasoning}\n\n"
                f"Action : {recommended_action}\n\n"
                f"Tableau de bord : http://localhost:8502"
            )
            alt.attach(MIMEText(plain, "plain", "utf-8"))

            # HTML part — inline image uses cid only if attached
            has_image = False
            img_cid = "fall_snapshot"
            image_html = ""

            if snapshot_path and os.path.exists(snapshot_path):
                try:
                    with open(snapshot_path, "rb") as f:
                        img_data = f.read()
                    has_image = True
                except Exception as ie:
                    logger.warning("Could not read snapshot: %s", ie)

            if has_image:
                image_html = f"""
                <div style="margin:20px 0;text-align:center;background:#0f172a;padding:12px;border-radius:8px;">
                  <p style="margin:0 0 8px;font-size:12px;color:#94a3b8;text-transform:uppercase;letter-spacing:1px;">
                    📸 Capture Caméra
                  </p>
                  <img src="cid:{img_cid}" alt="Chute" style="max-width:100%;border-radius:6px;border:1px solid #334155;" />
                </div>"""

            html = f"""<!DOCTYPE html>
<html lang="fr">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"></head>
<body style="margin:0;padding:0;background:#f1f5f9;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;">
  <table width="100%" cellpadding="0" cellspacing="0" style="background:#f1f5f9;padding:24px 10px;">
    <tr><td align="center">
      <table width="100%" style="max-width:600px;background:#fff;border-radius:12px;overflow:hidden;border:1px solid #e2e8f0;" cellpadding="0" cellspacing="0">

        <!-- HEADER -->
        <tr>
          <td style="background:{header_color};padding:28px 24px;text-align:center;color:#fff;">
            <div style="font-size:11px;font-weight:700;letter-spacing:2px;text-transform:uppercase;background:rgba(255,255,255,0.2);display:inline-block;padding:4px 14px;border-radius:20px;margin-bottom:12px;">
              🚨 ALERTE MÉDICALE
            </div>
            <h1 style="margin:0;font-size:22px;font-weight:800;">CHUTE DÉTECTÉE</h1>
            <p style="margin:8px 0 0;font-size:13px;opacity:.9;">Intervention soignante requise immédiatement</p>
          </td>
        </tr>

        <!-- BODY -->
        <tr>
          <td style="padding:24px;">

            <!-- Alert pill -->
            <table width="100%" cellpadding="12" cellspacing="0" style="background:#fef2f2;border:1px solid #fecaca;border-radius:8px;margin-bottom:20px;">
              <tr><td>
                <span style="font-size:14px;font-weight:700;color:#991b1b;">
                  ⚠️ Chute confirmée par le système de vision par ordinateur.
                </span>
                <div style="font-size:12px;color:#7f1d1d;margin-top:4px;">
                  Vérifiez l'état du résident et prévenez tout syndrome post-chute.
                </div>
              </td></tr>
            </table>

            <!-- Incident table -->
            <table width="100%" cellpadding="0" cellspacing="0" style="border-collapse:collapse;margin-bottom:20px;">
              <tr style="border-bottom:1px solid #f1f5f9;">
                <td style="padding:10px 0;font-size:13px;color:#64748b;width:40%;font-weight:600;">📍 Chambre</td>
                <td style="padding:10px 0;font-size:15px;color:#0f172a;font-weight:700;">{room}</td>
              </tr>
              <tr style="border-bottom:1px solid #f1f5f9;">
                <td style="padding:10px 0;font-size:13px;color:#64748b;font-weight:600;">👤 Résident</td>
                <td style="padding:10px 0;font-size:15px;color:#0f172a;font-weight:700;">{resident_name or 'Non assigné'}</td>
              </tr>
              <tr style="border-bottom:1px solid #f1f5f9;">
                <td style="padding:10px 0;font-size:13px;color:#64748b;font-weight:600;">🎯 Score Chute</td>
                <td style="padding:10px 0;font-size:15px;font-weight:800;color:{badge_bg};">{fall_score:.2f} <span style="font-size:12px;color:#64748b;font-weight:400;">({round(fall_score*100)}%)</span></td>
              </tr>
              <tr style="border-bottom:1px solid #f1f5f9;">
                <td style="padding:10px 0;font-size:13px;color:#64748b;font-weight:600;">⚠️ Niveau de Risque</td>
                <td style="padding:10px 0;">
                  <span style="background:{badge_bg};color:#fff;padding:3px 10px;border-radius:5px;font-size:11px;font-weight:700;">{risk_upper}</span>
                </td>
              </tr>
              <tr style="border-bottom:1px solid #f1f5f9;">
                <td style="padding:10px 0;font-size:13px;color:#64748b;font-weight:600;">🕒 Horodatage</td>
                <td style="padding:10px 0;font-size:13px;color:#334155;">{timestamp_str}</td>
              </tr>
              <tr>
                <td style="padding:10px 0;font-size:13px;color:#64748b;font-weight:600;">🆔 Réf.</td>
                <td style="padding:10px 0;font-size:12px;font-family:monospace;color:#475569;">{event_id}</td>
              </tr>
            </table>

            {image_html}

            <!-- AI reasoning -->
            <div style="background:#f8fafc;border-left:4px solid #3b82f6;padding:14px 16px;border-radius:0 8px 8px 0;margin-bottom:16px;">
              <div style="font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:1px;color:#1d4ed8;margin-bottom:6px;">🧠 Diagnostic IA</div>
              <div style="font-size:13px;color:#334155;line-height:1.5;font-style:italic;">"{qwen_reasoning}"</div>
            </div>

            <!-- Action -->
            <div style="background:#fffbeb;border-left:4px solid #f59e0b;padding:14px 16px;border-radius:0 8px 8px 0;margin-bottom:22px;">
              <div style="font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:1px;color:#b45309;margin-bottom:6px;">🛡️ Action Requise</div>
              <div style="font-size:14px;font-weight:700;color:#92400e;margin-bottom:8px;">{recommended_action}</div>
              <ul style="margin:0;padding-left:18px;font-size:12px;color:#78350f;line-height:1.7;">
                <li>Se rendre immédiatement en <strong>{room}</strong></li>
                <li>Évaluer l'état de conscience et les constantes vitales</li>
                <li>Ne pas mobiliser en cas de douleur rachidienne suspectée</li>
                <li>Consigner l'intervention sur le tableau de bord</li>
              </ul>
            </div>

            <!-- CTA -->
            <table width="100%" cellpadding="0" cellspacing="0">
              <tr><td align="center">
                <a href="http://localhost:8502" style="background:{badge_bg};color:#fff;text-decoration:none;padding:13px 28px;border-radius:8px;font-size:14px;font-weight:700;display:inline-block;">
                  🏥 Ouvrir le Tableau de Bord
                </a>
              </td></tr>
            </table>

          </td>
        </tr>

        <!-- FOOTER -->
        <tr>
          <td style="background:#f8fafc;padding:16px 24px;border-top:1px solid #e2e8f0;text-align:center;font-size:11px;color:#94a3b8;">
            <strong style="color:#64748b;">FallCare EHPAD</strong> — Système Intelligent de Détection des Chutes<br>
            Notification automatique — Ne pas répondre à cet email.
          </td>
        </tr>

      </table>
    </td></tr>
  </table>
</body>
</html>"""

            alt.attach(MIMEText(html, "html", "utf-8"))
            msg.attach(alt)

            # Attach snapshot image if available
            if has_image:
                img_mime = MIMEImage(img_data)
                img_mime.add_header("Content-ID", f"<{img_cid}>")
                img_mime.add_header("Content-Disposition", "inline",
                                    filename=os.path.basename(snapshot_path))
                msg.attach(img_mime)

            clean_pwd = self.smtp_password.replace(" ", "").strip()
            with smtplib.SMTP(self.smtp_host, self.smtp_port, timeout=10) as server:
                server.starttls()
                server.login(self.smtp_user, clean_pwd)
                server.sendmail(self.smtp_user, self.recipient_email, msg.as_string())
            logger.info("Email sent for %s to %s", event_id, self.recipient_email)
            return True

        except Exception as e:
            logger.warning("SMTP failed (monitoring continues): %s", e)
            return False

    def get_recent_in_app_alerts(self) -> List[Dict[str, Any]]:
        return self._in_app_alerts.copy()


notification_service = NotificationService()
