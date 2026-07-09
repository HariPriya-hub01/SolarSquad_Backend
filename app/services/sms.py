import os
import logging

# Configure logger for SMS system
logger = logging.getLogger("sms_service")
logging.basicConfig(level=logging.INFO)

def load_env():
    """
    Manually parses the .env file in the root directory to populate environment variables
    without requiring third-party library dependencies.
    """
    env_path = ".env"
    if os.path.exists(env_path):
        with open(env_path, "r") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, val = line.split("=", 1)
                os.environ[key.strip()] = val.strip()

# Run environment loader on module load
load_env()

def send_critical_alert_sms(
    worker_name: str, 
    zone: str, 
    violation: str, 
    severity: str, 
    phone_number: str = "+91 8825472995"
) -> bool:
    """
    Checks for configured Twilio credentials. If present and not default placeholder,
    dispatches a real SMS to the supervisor phone number. Otherwise, runs in simulator mode.
    """
    
    # Construct the SMS message template
    sms_body = (
        f"[SOLAR SQUAD CRITICAL ALERT]\n"
        f"Severity: {severity}\n"
        f"Worker: {worker_name}\n"
        f"Zone: {zone}\n"
        f"Violation: {violation}\n"
        f"Action Required: Direct supervisor intervention."
    )
    
    account_sid = os.getenv("TWILIO_ACCOUNT_SID")
    auth_token = os.getenv("TWILIO_AUTH_TOKEN")
    twilio_phone = os.getenv("TWILIO_PHONE_NUMBER")
    
    # Verify if credentials are valid and not placeholder templates
    is_configured = (
        account_sid and "your_account_sid_here" not in account_sid and
        auth_token and "your_auth_token_here" not in auth_token and
        twilio_phone and "your_twilio_phone_number_here" not in twilio_phone
    )
    
    if is_configured:
        # Clean whitespaces out of phone numbers to satisfy E.164 formatting requirements
        clean_twilio_phone = twilio_phone.replace(" ", "").strip()
        clean_phone = phone_number.replace(" ", "").strip()

        # Determine if we should route via WhatsApp Sandbox or standard SMS
        is_whatsapp = (clean_twilio_phone == "+14155238886" or clean_twilio_phone.startswith("whatsapp:"))
        from_number = f"whatsapp:{clean_twilio_phone}" if is_whatsapp and not clean_twilio_phone.startswith("whatsapp:") else clean_twilio_phone
        to_number = f"whatsapp:{clean_phone}" if is_whatsapp and not clean_phone.startswith("whatsapp:") else clean_phone
        
        channel_name = "WHATSAPP" if is_whatsapp else "SMS"
        print("\n" + "="*60)
        print(f"[SMS] DISPATCHING REAL TWILIO {channel_name} TO: {to_number}")
        print("="*60 + "\n")
        try:
            from twilio.rest import Client
            client = Client(account_sid, auth_token)
            message = client.messages.create(
                body=sms_body,
                from_=from_number,
                to=to_number
            )
            logger.info(f"[SMS SERVICE] Live Twilio {channel_name} sent successfully. SID: {message.sid}")
            return True
        except Exception as e:
            logger.error(f"[SMS SERVICE] Twilio dispatch exception: {e}")
            print(f"[SMS SERVICE] Error details: {str(e)}")
            return False
    else:
        # Fallback simulator mode
        print("\n" + "="*60)
        print(f"[SMS] DISPATCHING SIMULATED SMS TO: {phone_number}")
        print(f"Message Content:\n{sms_body}")
        print("-" * 60)
        print("[INFO] To receive this on your phone: Please fill in valid Twilio credentials inside 'Backend/.env'")
        print("="*60 + "\n")
        logger.info(f"[SMS SIMULATOR] Simulated SMS queued successfully for {phone_number}.")
        return True
