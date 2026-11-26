"""Telegram bot integration for backtalk voice line.

Routes messages from MetaMasterminds Tbot to the voice console and sends
responses back to Telegram.
"""
import json
import requests
import threading
import time
from backtalk.config import CFG

TOKEN = CFG.get("telegram_bot_token", "")
CHAT_ID = CFG.get("telegram_chat_id", "")
API_URL = f"https://api.telegram.org/bot{TOKEN}"

class TelegramHandler:
    def __init__(self):
        self.last_update_id = 0
        self.running = False

    def get_updates(self):
        """Poll Telegram for new messages."""
        if not TOKEN:
            return []
        try:
            url = f"{API_URL}/getUpdates"
            resp = requests.get(url, params={"offset": self.last_update_id + 1, "timeout": 30}, timeout=35)
            data = resp.json()
            if data.get("ok"):
                return data.get("result", [])
        except Exception as e:
            print(f"[telegram] getUpdates error: {e}")
        return []

    def send_message(self, text, chat_id=None):
        """Send a message via Telegram bot."""
        if not TOKEN:
            return False
        target_chat = chat_id or CHAT_ID
        if not target_chat:
            return False
        try:
            url = f"{API_URL}/sendMessage"
            resp = requests.post(url, json={"chat_id": target_chat, "text": text}, timeout=10)
            return resp.json().get("ok", False)
        except Exception as e:
            print(f"[telegram] sendMessage error: {e}")
        return False

    def handle_update(self, update, enqueue_phrase):
        """Process an incoming update and enqueue the message as a voice phrase."""
        msg = update.get("message")
        if not msg:
            return
        self.last_update_id = max(self.last_update_id, update.get("update_id", 0))

        chat_id = msg.get("chat", {}).get("id")
        sender = msg.get("from", {}).get("first_name", "user")
        text = msg.get("text", "").strip()

        if not text:
            return

        # Auto-capture chat_id from first message
        global CHAT_ID
        if not CHAT_ID and chat_id:
            CHAT_ID = str(chat_id)
            print(f"[telegram] captured chat_id: {CHAT_ID}")

        print(f"[telegram] {sender}: {text}")
        enqueue_phrase(text)

    def start_polling(self, enqueue_phrase):
        """Start polling for Telegram messages."""
        if not TOKEN or self.running:
            return
        self.running = True

        def poll_loop():
            while self.running:
                try:
                    updates = self.get_updates()
                    for update in updates:
                        self.handle_update(update, enqueue_phrase)
                except Exception as e:
                    print(f"[telegram] polling error: {e}")
                time.sleep(1)

        t = threading.Thread(target=poll_loop, daemon=True)
        t.start()

    def stop(self):
        """Stop polling."""
        self.running = False
