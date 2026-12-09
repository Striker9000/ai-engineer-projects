"""
PROJECT 02 - Voice receptionist (tool calling)

The diagram from the video:

    Caller -> speech-to-text -> LLM -> tool calling -> API integration (calendar, pricing, CRM)
                                 |
                                 +-> text-to-speech -> Caller

The hard, valuable part is the middle: an LLM that decides WHEN to call a real function
(check the calendar, quote a price, book the gig) instead of guessing. The voice parts are
adapters you bolt on at the ends.

Run:
    python receptionist.py            # type as the caller
    python receptionist.py --speak    # replies are spoken out loud (Windows built-in voice)

Business: "Nightshift DJ Services" - a FAKE demo DJ company. Rates and calendar are made up.
Bookings are written to bookings.json so you can see the "API integration" happen.
"""
import json
import subprocess
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.llm import info, run_agent  # noqa: E402

HERE = Path(__file__).parent
BOOKINGS = HERE / "bookings.json"

# ------------------------------------------------------------ fake "APIs" (swap for real ones later)
BOOKED_DATES = {"2027-01-09", "2027-01-16", "2027-01-23", "2027-02-13", "2027-02-14"}
RATES = {"club": 150, "birthday": 125, "corporate": 250, "wedding": 300}   # demo $/hour
MIN_HOURS = 3


def check_availability(event_date: str):
    """event_date in YYYY-MM-DD."""
    d = date.fromisoformat(event_date)
    if d < date.today():
        return {"date": event_date, "available": False, "reason": "date is in the past"}
    taken = event_date in BOOKED_DATES or any(b["event_date"] == event_date for b in _load())
    return {"date": event_date, "available": not taken}


def get_quote(event_type: str, hours: float):
    event_type = event_type.lower()
    if event_type not in RATES:
        return {"error": f"unknown event type. Options: {list(RATES)}"}
    billable = max(hours, MIN_HOURS)
    total = RATES[event_type] * billable
    return {"event_type": event_type, "hours_billed": billable, "rate_per_hour": RATES[event_type],
            "total": total, "deposit_due": round(total * 0.5, 2), "note": f"{MIN_HOURS}-hour minimum"}


def book_event(caller_name: str, phone: str, event_date: str, event_type: str, hours: float):
    avail = check_availability(event_date)
    if not avail["available"]:
        return {"booked": False, "reason": "date not available"}
    quote = get_quote(event_type, hours)
    if "error" in quote:
        return {"booked": False, "reason": quote["error"]}
    rec = {"caller_name": caller_name, "phone": phone, "event_date": event_date,
           "event_type": event_type, "hours": hours, "total": quote["total"], "status": "HOLD - deposit pending"}
    data = _load()
    data.append(rec)
    BOOKINGS.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return {"booked": True, "confirmation": f"NS-{len(data):04d}", **rec}


def transfer_to_human(reason: str):
    return {"transferred": True, "message": "A team member will call back within one business day.", "reason": reason}


def _load():
    return json.loads(BOOKINGS.read_text(encoding="utf-8")) if BOOKINGS.exists() else []


# ------------------------------------------------------------ tool definitions the LLM sees
TOOLS = {
    "check_availability": {
        "description": "Check whether a date is open for a DJ booking.",
        "parameters": {"type": "object", "properties": {
            "event_date": {"type": "string", "description": "YYYY-MM-DD"}}, "required": ["event_date"]},
        "fn": check_availability},
    "get_quote": {
        "description": "Price an event. event_type is one of club, birthday, corporate, wedding.",
        "parameters": {"type": "object", "properties": {
            "event_type": {"type": "string"}, "hours": {"type": "number"}}, "required": ["event_type", "hours"]},
        "fn": get_quote},
    "book_event": {
        "description": "Place a booking hold. Only call after the caller confirms the date, type, hours, name and phone.",
        "parameters": {"type": "object", "properties": {
            "caller_name": {"type": "string"}, "phone": {"type": "string"},
            "event_date": {"type": "string", "description": "YYYY-MM-DD"},
            "event_type": {"type": "string"}, "hours": {"type": "number"}},
            "required": ["caller_name", "phone", "event_date", "event_type", "hours"]},
        "fn": book_event},
    "transfer_to_human": {
        "description": "Hand off to a person: complaints, legal/contract questions, anything you can't answer.",
        "parameters": {"type": "object", "properties": {"reason": {"type": "string"}}, "required": ["reason"]},
        "fn": transfer_to_human},
}

SYSTEM = f"""You are the phone receptionist for Nightshift DJ Services. Today is {date.today().isoformat()}.
You are talking on the PHONE: short sentences, no lists, no markdown, one question at a time.
Never guess availability or prices. Always use the tools for those.
If the caller asks two things at once (like a date AND a price), call every tool needed and answer both.
Convert dates the caller says (like "January 30th") to YYYY-MM-DD for the tools.
Before booking, repeat back date, event type, hours and total, and get a yes.
If asked something outside bookings and pricing, use transfer_to_human."""


# ------------------------------------------------------------ voice adapters
def speak(text):
    """Text-to-speech with the voice built into Windows. No install needed."""
    safe = text.replace("'", "''")
    subprocess.run(["powershell", "-NoProfile", "-Command",
                    "Add-Type -AssemblyName System.Speech; "
                    f"(New-Object System.Speech.Synthesis.SpeechSynthesizer).Speak('{safe}')"])


def listen():
    """Speech-to-text slot. Typed input for now; see README for Whisper/Deepgram/Twilio."""
    return input("caller> ").strip()


if __name__ == "__main__":
    talk = "--speak" in sys.argv
    print(f"Nightshift DJ receptionist ({info()}). Empty line hangs up.\n")
    greeting = "Thanks for calling Nightshift DJ Services. How can I help?"
    print("agent>", greeting)
    if talk:
        speak(greeting)
    history = []                       # the same list across turns = the call's memory
    while (said := listen()):
        reply = run_agent(said, SYSTEM, TOOLS, history=history)
        print("agent>", reply)
        if talk:
            speak(reply)
