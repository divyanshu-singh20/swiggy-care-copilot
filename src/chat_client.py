"""Class-notes extension, problem 3: talk to the local server through its API from a terminal.

Start the server first:   uvicorn app:app --host 127.0.0.1 --port 8000
Then in a second window:  python -m src.chat_client            (or --session my-id --url http://127.0.0.1:8000)
Type a message and press Enter; type 'exit' to quit. Every reply shows the answer, the tools the agent used,
any ticket it raised and how much of the 10,000-token budget is left.
"""
import argparse
import sys

import httpx


def main():
    ap = argparse.ArgumentParser(description="Terminal chat with the Swiggy Care Copilot API")
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--session", default="terminal")
    a = ap.parse_args()
    client = httpx.Client(base_url=a.url, timeout=120)
    try:
        h = client.get("/health").json()
    except httpx.HTTPError as e:
        sys.exit(f"Cannot reach {a.url} ({e}). Start the server with: uvicorn app:app --host 127.0.0.1 --port 8000")
    print(f"Connected to {a.url} (model {h['model_version']}). Session '{a.session}'. Type 'exit' to quit.\n")
    while True:
        try:
            msg = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if msg.lower() in {"exit", "quit"}:
            break
        r = client.post("/ask", json={"message": msg, "session_id": a.session})
        if r.status_code != 200:
            print(f"  [HTTP {r.status_code}] {r.json()}\n")
            continue
        j = r.json()
        print(f"agent> {j['answer']}")
        extra = [f"tools: {', '.join(j['tools_called']) or 'none'}"]
        if j.get("ticket"):
            extra.append(f"ticket: {j['ticket']['ticket_id']} ({j['ticket']['priority']})")
        tb = j["token_budget"]
        extra.append(f"tokens: {tb['used']:,}/{tb['limit']:,} used")
        print("       " + " | ".join(extra) + "\n")


if __name__ == "__main__":
    main()
