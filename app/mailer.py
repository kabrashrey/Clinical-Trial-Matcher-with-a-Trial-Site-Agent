"""Referral email over SMTP; the recipient allowlist is checked right before sending."""
import smtplib
from email.message import EmailMessage

from app.guardrails import check_recipient


# Send one plain-text email over SMTP with STARTTLS
def send_email(host: str, port: int, user: str, password: str, to: list[str], subject: str, body: str,
               smtp_factory=smtplib.SMTP) -> None:
    msg = EmailMessage()
    msg["From"], msg["To"], msg["Subject"] = user, ", ".join(to), subject
    msg.set_content(body)
    with smtp_factory(host, port, timeout=30) as s:
        s.starttls()
        s.login(user, password)
        s.send_message(msg)


# Send to the default inbox plus extra recipients; one address off the allowlist blocks the whole send
def send_referral(referral: dict, settings, smtp_factory=smtplib.SMTP) -> list[str]:
    to = list(settings.referral_allowlist[:1])
    for a in referral.get("extra_recipients", []):
        if a.strip().lower() not in to:
            to.append(a.strip().lower())
    check_recipient(to, settings.referral_allowlist)
    send_email(settings.smtp_host, settings.smtp_port, settings.smtp_user, settings.smtp_password,
               to, referral["subject"], referral["body"], smtp_factory)
    return to
