"""
Notification Service for Admin & Caregivers.
Handles in-app notifications and SMTP email alerts with non-blocking error resilience.
Loads credentials directly from .env file or environment variables.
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
    """Parses .env file directly into os.environ without requiring external packages."""
    target = env_path or ENV_FILE
    if os.path.exists(target):
        try:
            with open(target, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#") and "=" in line:
                        key, val = line.split("=", 1)
                        key = key.strip()
                        val = val.strip().strip("'\"")
                        os.environ[key] = val
        except Exception as e:
            logger.warning("Could not read .env file: %s", e)


# Load .env upon module import
load_env()


class NotificationService:
    """Dispatches in-app notifications and email alerts to caregivers."""

    def __init__(
        self,
        smtp_host: Optional[str] = None,
        smtp_port: Optional[int] = None,
        smtp_user: Optional[str] = None,
        smtp_password: Optional[str] = None,
        recipient_email: Optional[str] = None,
    ):
        load_env()
        self.smtp_host = smtp_host or os.getenv("SMTP_HOST", "smtp.gmail.com")
        self.smtp_port = smtp_port or int(os.getenv("SMTP_PORT", "587"))
        self.smtp_user = smtp_user or os.getenv("SMTP_USER", "uniflow700@gmail.com")
        self.smtp_password = smtp_password or os.getenv("SMTP_PASSWORD", "")
        self.recipient_email = recipient_email or os.getenv("RECIPIENT_EMAIL", "hmidaelaa9@gmail.com")
        self._in_app_alerts: List[Dict[str, Any]] = []

    def reload_from_env(self):
        """Reloads settings from .env file."""
        load_env()
        self.smtp_host = os.getenv("SMTP_HOST", "smtp.gmail.com")
        self.smtp_port = int(os.getenv("SMTP_PORT", "587"))
        self.smtp_user = os.getenv("SMTP_USER", "uniflow700@gmail.com")
        self.smtp_password = os.getenv("SMTP_PASSWORD", "")
        self.recipient_email = os.getenv("RECIPIENT_EMAIL", "hmidaelaa9@gmail.com")

    def save_to_env(
        self,
        smtp_host: str,
        smtp_port: int,
        smtp_user: str,
        smtp_password: str,
        recipient_email: str,
    ) -> bool:
        """Persists SMTP configuration directly to .env."""
        try:
            self.smtp_host = smtp_host
            self.smtp_port = int(smtp_port)
            self.smtp_user = smtp_user
            self.smtp_password = smtp_password
            self.recipient_email = recipient_email

            os.environ["SMTP_HOST"] = str(smtp_host)
            os.environ["SMTP_PORT"] = str(smtp_port)
            os.environ["SMTP_USER"] = str(smtp_user)
            os.environ["SMTP_PASSWORD"] = str(smtp_password)
            os.environ["RECIPIENT_EMAIL"] = str(recipient_email)

            content = (
                "# ==============================================================================\n"
                "# Configuration SMTP pour les Alertes d'Urgence EHPAD FallCare\n"
                "# ==============================================================================\n\n"
                f"APP_NAME=FallCare\n"
                f"SMTP_HOST={smtp_host}\n"
                f"SMTP_PORT={smtp_port}\n"
                f"SMTP_USER={smtp_user}\n"
                f"SMTP_PASSWORD={smtp_password}\n"
                f"RECIPIENT_EMAIL={recipient_email}\n"
            )
            with open(ENV_FILE, "w", encoding="utf-8") as f:
                f.write(content)
            return True
        except Exception as e:
            logger.error("Failed to write .env: %s", e)
            return False

    def notify_fall_incident(
        self,
        event_id: str,
        room: str,
        resident_name: str,
        fall_score: float,
        risk_level: str,
        qwen_reasoning: str,
        recommended_action: str,
        snapshot_path: Optional[str] = None,
    ) -> bool:
        """
        Emits both in-app and email notifications.
        Returns True if notification recorded successfully.
        """
        now_str = datetime.now().strftime("%H:%M:%S")
        alert = {
            "event_id": event_id,
            "time": now_str,
            "room": room,
            "resident": resident_name or "Non assigné",
            "fall_score": fall_score,
            "risk_level": risk_level,
            "message": f"🚨 Chute détectée ({room}) - {resident_name}. Score: {fall_score:.2f}",
        }
        self._in_app_alerts.insert(0, alert)
        if len(self._in_app_alerts) > 50:
            self._in_app_alerts.pop()

        # Log notification locally
        self._log_notification(alert)

        # Attempt to send email if SMTP credentials are provided
        if self.smtp_user and self.smtp_password:
            return self._send_email(
                event_id=event_id,
                room=room,
                resident_name=resident_name,
                fall_score=fall_score,
                risk_level=risk_level,
                qwen_reasoning=qwen_reasoning,
                recommended_action=recommended_action,
                snapshot_path=snapshot_path,
            )
        return True

    def _log_notification(self, alert: Dict[str, Any]):
        try:
            os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
            with open(LOG_FILE, "a", encoding="utf-8") as f:
                f.write(f"[{datetime.now().isoformat()}] ALERT: {alert['message']}\n")
        except Exception as e:
            logger.error("Failed to write to notification log: %s", e)

    def _send_email(
        self,
        event_id: str,
        room: str,
        resident_name: str,
        fall_score: float,
        risk_level: str,
        qwen_reasoning: str,
        recommended_action: str,
        snapshot_path: Optional[str] = None,
    ) -> bool:
        """Sends a high-priority, medical-grade HTML email alert to the configured caregiver."""
        try:
            msg = MIMEMultipart("related")
            app_name = os.getenv("APP_NAME", "FallCare")

            risk_upper = risk_level.upper()
            msg["Subject"] = f"🚨 URGENCE [{app_name}] : Chute Détectée — {room} ({resident_name or 'Résident'})"
            msg["From"] = f"{app_name} <{self.smtp_user}>"
            msg["To"] = self.recipient_email
            msg["X-Priority"] = "1"
            msg["Importance"] = "high"

            # Risk color determination
            if risk_upper in ("CRITICAL", "HIGH"):
                header_gradient = "linear-gradient(135deg, #b91c1c 0%, #7f1d1d 100%)"
                badge_bg = "#dc2626"
                border_color = "#ef4444"
            else:
                header_gradient = "linear-gradient(135deg, #c2410c 0%, #9a3412 100%)"
                badge_bg = "#ea580c"
                border_color = "#f97316"

            timestamp_str = datetime.now().strftime("%d/%m/%Y à %H:%M:%S")

            # Check if inline snapshot image is available
            has_image = False
            if snapshot_path and os.path.exists(snapshot_path):
                try:
                    with open(snapshot_path, "rb") as img_file:
                        img = MIMEImage(img_file.read())
                        img.add_header("Content-ID", "<fall_snapshot>")
                        img.add_header("Content-Disposition", "inline", filename=os.path.basename(snapshot_path))
                        msg.attach(img)
                        has_image = True
                except Exception as img_err:
                    logger.warning("Could not attach snapshot image to email: %s", img_err)

            image_html = ""
            if has_image:
                image_html = """
                <div style="margin: 22px 0; background-color: #0f172a; padding: 12px; border-radius: 8px; text-align: center;">
                  <p style="margin: 0 0 10px 0; font-size: 13px; font-weight: bold; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.5px;">
                    📸 Cliché de Preuve Enregistré par la Caméra :
                  </p>
                  <img src="cid:fall_snapshot" alt="Capture de la chute" style="max-width: 100%; height: auto; border-radius: 6px; border: 1px solid #334155; display: block; margin: 0 auto;" />
                </div>
                """

            html_content = f"""<!DOCTYPE html>
<html lang="fr">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Alerte Chute EHPAD</title>
</head>
<body style="margin: 0; padding: 0; background-color: #f1f5f9; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; -webkit-font-smoothing: antialiased;">
  <table role="presentation" width="100%" cellspacing="0" cellpadding="0" style="background-color: #f1f5f9; padding: 25px 10px;">
    <tr>
      <td align="center">
        <!-- Main Card Container -->
        <table role="presentation" width="100%" style="max-width: 620px; background-color: #ffffff; border-radius: 12px; overflow: hidden; box-shadow: 0 10px 25px rgba(0,0,0,0.08); border: 1px solid #e2e8f0;" cellspacing="0" cellpadding="0">
          
          <!-- Urgent Header Banner -->
          <tr>
            <td style="background: {header_gradient}; padding: 28px 24px; text-align: center; color: #ffffff;">
              <div style="display: inline-block; background-color: rgba(255,255,255,0.2); padding: 4px 12px; border-radius: 20px; font-size: 12px; font-weight: 700; letter-spacing: 1px; text-transform: uppercase; margin-bottom: 10px;">
                🚨 ALERTE MÉDICALE EN TEMPS RÉEL
              </div>
              <h1 style="margin: 0; font-size: 24px; font-weight: 800; line-height: 1.3;">
                CHUTE DÉTECTÉE — INTERVENTION REQUISE
              </h1>
              <p style="margin: 8px 0 0 0; font-size: 14px; opacity: 0.95;">
                Système Intelligent de Télésurveillance & Sécurité des Résidents
              </p>
            </td>
          </tr>

          <!-- Body Content -->
          <tr>
            <td style="padding: 26px 24px;">

              <!-- Status Alert Pill -->
              <table role="presentation" width="100%" style="background-color: #fef2f2; border: 1px solid #fecaca; border-radius: 8px; margin-bottom: 22px;" cellspacing="0" cellpadding="12">
                <tr>
                  <td>
                    <span style="font-size: 15px; font-weight: 700; color: #991b1b;">
                      ⚠️ Une chute a été confirmée par le système cinématique.
                    </span>
                    <div style="font-size: 13px; color: #7f1d1d; margin-top: 4px;">
                      Merci de vous déplacer immédiatement sur les lieux pour vérifier l'état du résident et prévenir tout syndrome post-chute (*long lie*).
                    </div>
                  </td>
                </tr>
              </table>

              <!-- Incident Information Table -->
              <table role="presentation" width="100%" style="border-collapse: collapse; margin-bottom: 20px;" cellspacing="0" cellpadding="0">
                <tr style="border-bottom: 1px solid #edf2f7;">
                  <td style="padding: 12px 0; font-size: 14px; color: #64748b; font-weight: 600; width: 40%;">📍 Localisation / Chambre :</td>
                  <td style="padding: 12px 0; font-size: 16px; color: #0f172a; font-weight: 700;">{room}</td>
                </tr>
                <tr style="border-bottom: 1px solid #edf2f7;">
                  <td style="padding: 12px 0; font-size: 14px; color: #64748b; font-weight: 600;">👤 Résident concerné :</td>
                  <td style="padding: 12px 0; font-size: 16px; color: #0f172a; font-weight: 700;">{resident_name or 'Résident non assigné'}</td>
                </tr>
                <tr style="border-bottom: 1px solid #edf2f7;">
                  <td style="padding: 12px 0; font-size: 14px; color: #64748b; font-weight: 600;">🎯 Indice de Chute :</td>
                  <td style="padding: 12px 0; font-size: 16px; font-weight: 800; color: {badge_bg};">
                    {fall_score:.2f} / 1.00 <span style="font-size: 13px; font-weight: 500; color: #64748b;">({round(fall_score * 100)}% certitude)</span>
                  </td>
                </tr>
                <tr style="border-bottom: 1px solid #edf2f7;">
                  <td style="padding: 12px 0; font-size: 14px; color: #64748b; font-weight: 600;">⚠️ Niveau de Risque :</td>
                  <td style="padding: 12px 0;">
                    <span style="background-color: {badge_bg}; color: #ffffff; padding: 4px 10px; border-radius: 6px; font-size: 12px; font-weight: 700; text-transform: uppercase;">
                      {risk_upper}
                    </span>
                  </td>
                </tr>
                <tr style="border-bottom: 1px solid #edf2f7;">
                  <td style="padding: 12px 0; font-size: 14px; color: #64748b; font-weight: 600;">🕒 Horodatage :</td>
                  <td style="padding: 12px 0; font-size: 14px; color: #334155; font-weight: 500;">{timestamp_str}</td>
                </tr>
                <tr>
                  <td style="padding: 12px 0; font-size: 14px; color: #64748b; font-weight: 600;">🆔 Réf. Incident :</td>
                  <td style="padding: 12px 0; font-size: 13px; font-family: monospace; color: #475569;">{event_id}</td>
                </tr>
              </table>

              <!-- Snapshot Image if Available -->
              {image_html}

              <!-- AI Medical Reasoning Card (Qwen 3.5) -->
              <div style="background-color: #f8fafc; border-left: 4px solid #3b82f6; padding: 16px; border-radius: 0 8px 8px 0; margin-bottom: 18px;">
                <h3 style="margin: 0 0 6px 0; font-size: 14px; text-transform: uppercase; letter-spacing: 0.5px; color: #1d4ed8; font-weight: 700;">
                  🧠 Diagnostic Clinique & Raisonnement IA (Qwen 3.5) :
                </h3>
                <p style="margin: 0; font-size: 14px; color: #334155; line-height: 1.5; font-style: italic;">
                  "{qwen_reasoning}"
                </p>
              </div>

              <!-- Action Protocol Checklist -->
              <div style="background-color: #fffbeb; border-left: 4px solid #f59e0b; padding: 16px; border-radius: 0 8px 8px 0; margin-bottom: 24px;">
                <h3 style="margin: 0 0 8px 0; font-size: 14px; text-transform: uppercase; letter-spacing: 0.5px; color: #b45309; font-weight: 700;">
                  🛡️ Protocole d'Intervention Soignant :
                </h3>
                <p style="margin: 0 0 10px 0; font-size: 15px; font-weight: 700; color: #92400e;">
                  {recommended_action}
                </p>
                <ul style="margin: 0; padding-left: 20px; font-size: 13px; color: #78350f; line-height: 1.6;">
                  <li>Se rendre immédiatement auprès du résident en <strong>{room}</strong>.</li>
                  <li>Évaluer l'état de conscience et les constantes vitales.</li>
                  <li>Ne pas mobiliser en cas de douleur rachidienne ou traumatisme crânien suspecté.</li>
                  <li>Valider et consigner l'intervention sur le tableau de bord d'administration.</li>
                </ul>
              </div>

              <!-- CTA Button to Admin Dashboard -->
              <table role="presentation" width="100%" cellspacing="0" cellpadding="0" style="margin-bottom: 15px;">
                <tr>
                  <td align="center">
                    <a href="http://localhost:8502" target="_blank" style="background: {badge_bg}; color: #ffffff; text-decoration: none; padding: 14px 28px; border-radius: 8px; font-size: 15px; font-weight: 700; display: inline-block; box-shadow: 0 4px 10px rgba(0,0,0,0.15);">
                      🏥 Accéder à la Fiche sur le Tableau de Bord (Port 8502)
                    </a>
                  </td>
                </tr>
              </table>

            </td>
          </tr>

          <!-- Footer -->
          <tr>
            <td style="background-color: #f8fafc; padding: 18px 24px; border-top: 1px solid #e2e8f0; text-align: center; color: #94a3b8; font-size: 12px; line-height: 1.5;">
              <p style="margin: 0 0 4px 0; font-weight: 600; color: #64748b;">
                FallCare EHPAD — Système Intelligent de Surveillance & Détection des Chutes
              </p>
              <p style="margin: 0;">
                Notification automatique générée par vision par ordinateur et IA locale. Ne pas répondre directement à cet email.
              </p>
            </td>
          </tr>

        </table>
      </td>
    </tr>
  </table>
</body>
</html>"""

            msg.attach(MIMEText(html_content, "html", "utf-8"))

            clean_password = self.smtp_password.replace(" ", "").strip()
            with smtplib.SMTP(self.smtp_host, self.smtp_port, timeout=10) as server:
                server.starttls()
                server.login(self.smtp_user, clean_password)
                server.sendmail(self.smtp_user, self.recipient_email, msg.as_string())
            logger.info("Email notification sent for event %s to %s", event_id, self.recipient_email)
            return True
        except Exception as e:
            logger.warning("SMTP email sending failed (monitoring continues unaffected): %s", e)
            return False

    def get_recent_in_app_alerts(self) -> List[Dict[str, Any]]:
        return self._in_app_alerts.copy()


# Global shared notification singleton
notification_service = NotificationService()
