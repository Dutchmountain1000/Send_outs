import os
import smtplib
from email.message import EmailMessage
from pathlib import Path

BOT_DIR = Path(__file__).resolve().parent
ROOT_DIR = BOT_DIR.parent
ENV_PATH = ROOT_DIR / "gmail_config.env"
SIGNAL_HTML_PATH = BOT_DIR / "latest_signal.html"
SIGNAL_TXT_PATH = BOT_DIR / "latest_signal.txt"


def load_env_file(env_path: Path) -> None:
    """Load KEY=VALUE pairs from a local env file without overriding existing env vars."""
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def send_signal_email() -> None:
    """Send latest_signal.html (with plain-text alternative) via Gmail SMTP SSL."""
    if not SIGNAL_HTML_PATH.exists():
        print(f"No signal HTML found at {SIGNAL_HTML_PATH}; skipping email.")
        return

    load_env_file(ENV_PATH)

    gmail_sender = os.environ["GMAIL_SENDER"]
    gmail_app_password = os.environ["GMAIL_APP_PASSWORD"]
    recipient_email = os.environ.get("RECIPIENT_EMAIL", gmail_sender)

    html_body = SIGNAL_HTML_PATH.read_text(encoding="utf-8")
    txt_body = (
        SIGNAL_TXT_PATH.read_text(encoding="utf-8")
        if SIGNAL_TXT_PATH.exists()
        else "Weekend Crypto Bot signal summary attached in HTML."
    )

    first_line = txt_body.splitlines()[0].strip() if txt_body.strip() else "Weekend Crypto Bot Signal"
    subject = f"[Practice] {first_line}"

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = gmail_sender
    msg["To"] = recipient_email
    msg.set_content(txt_body)
    msg.add_alternative(html_body, subtype="html")

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as smtp:
        smtp.login(gmail_sender, gmail_app_password)
        smtp.send_message(msg)

    print(f"Signal email sent successfully: {subject}")


if __name__ == "__main__":
    send_signal_email()