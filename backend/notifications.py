"""
Notification Service for Admin & Caregivers.
Handles in-app notifications and SMTP email alerts with non-blocking error resilience.
Loads credentials directly from .env file or environment variables.
"""

from datetime import datetime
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
    ) -> bool:
        """Sends an HTML email alert to the configured caregiver."""
        try:
            msg = MIMEMultipart("alternative")
            app_name = os.getenv("APP_NAME", "FallCare")
            msg["Subject"] = f"🚨 URGENCE [{app_name}] : Chute Détectée — {room} ({resident_name or 'Résident'})"
            msg["From"] = f"{app_name} <{self.smtp_user}>"
            msg["To"] = self.recipient_email

            risk_color = "#e53e3e" if risk_level.upper() in ("CRITICAL", "HIGH") else "#dd6b20"

            html_content = f"""
            <html>
              <body style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; line-height: 1.6; color: #1a202c; max-width: 600px; margin: 0 auto; padding: 20px;">
                <div style="background: linear-gradient(135deg, {risk_color}, #9b2c2c); color: white; padding: 20px; border-radius: 8px 8px 0 0;">
                  <h1 style="margin: 0; font-size: 22px;">🚨 ALERTE CHUTE DÉTECTÉE</h1>
                  <p style="margin: 6px 0 0 0; opacity: 0.9; font-size: 14px;">FallCare — Surveillance Intelligente EHPAD</p>
                </div>
                <div style="padding: 24px; border: 1px solid #e2e8f0; border-top: none; border-radius: 0 0 8px 8px; background-color: #ffffff;">
                  <table style="width: 100%; border-collapse: collapse; margin-bottom: 20px;">
                    <tr style="border-bottom: 1px solid #edf2f7;">
                      <td style="padding: 10px 0; font-weight: bold; color: #4a5568;">📍 Localisation :</td>
                      <td style="padding: 10px 0; font-size: 16px; font-weight: bold; color: #2d3748;">{room}</td>
                    </tr>
                    <tr style="border-bottom: 1px solid #edf2f7;">
                      <td style="padding: 10px 0; font-weight: bold; color: #4a5568;">👤 Résident :</td>
                      <td style="padding: 10px 0; font-size: 16px; color: #2d3748;">{resident_name or 'Non assigné'}</td>
                    </tr>
                    <tr style="border-bottom: 1px solid #edf2f7;">
                      <td style="padding: 10px 0; font-weight: bold; color: #4a5568;">🎯 Indice de Chute :</td>
                      <td style="padding: 10px 0; font-size: 16px; font-weight: bold; color: {risk_color};">{fall_score:.2f} / 1.00</td>
                    </tr>
                    <tr style="border-bottom: 1px solid #edf2f7;">
                      <td style="padding: 10px 0; font-weight: bold; color: #4a5568;">⚠️ Niveau d'Urgence :</td>
                      <td style="padding: 10px 0; font-size: 16px; font-weight: bold; color: {risk_color};">{risk_level.upper()}</td>
                    </tr>
                    <tr>
                      <td style="padding: 10px 0; font-weight: bold; color: #4a5568;">🕒 Horodatage :</td>
                      <td style="padding: 10px 0; color: #718096;">{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</td>
                    </tr>
                  </table>

                  <div style="background-color: #f7fafc; border-left: 4px solid #3182ce; padding: 14px; border-radius: 4px; margin-bottom: 20px;">
                    <h3 style="margin: 0 0 8px 0; font-size: 15px; color: #2b6cb0;">🧠 Audit Raisonné Qwen 3.5 :</h3>
                    <p style="margin: 0; font-size: 14px; color: #4a5568; font-style: italic;">"{qwen_reasoning}"</p>
                  </div>

                  <div style="background-color: #fffaf0; border-left: 4px solid #dd6b20; padding: 14px; border-radius: 4px;">
                    <h3 style="margin: 0 0 8px 0; font-size: 15px; color: #c05621;">🛡️ Protocole d'Intervention :</h3>
                    <p style="margin: 0; font-size: 14px; font-weight: bold; color: #742a2a;">{recommended_action}</p>
                  </div>

                  <hr style="border: 0; border-top: 1px solid #edf2f7; margin: 24px 0;">
                  <p style="font-size: 12px; color: #a0aec0; text-align: center; margin: 0;">
                    Message automatique généré par le système de surveillance FallCare EHPAD. Ne pas répondre directement.
                  </p>
                </div>
              </body>
            </html>
            """
            msg.attach(MIMEText(html_content, "html"))

            clean_password = self.smtp_password.replace(" ", "").strip()
            with smtplib.SMTP(self.smtp_host, self.smtp_port, timeout=8) as server:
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
