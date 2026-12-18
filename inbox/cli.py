"""Terminal client. Start the FastAPI server in a separate terminal first."""
import json
import httpx

def main():
    with httpx.Client(base_url="http://127.0.0.1:8000", timeout=65, trust_env=False) as client:
        while True:
            try:
                ticket = input("Ticket (/exit to quit)> ")
            except (EOFError, KeyboardInterrupt):
                break
            if ticket.strip() == "/exit":
                break
            try:
                response = client.post("/triage", json={"message": ticket})
                print("HTTP", response.status_code)
                print(json.dumps(response.json(), indent=2, ensure_ascii=False))
            except httpx.HTTPError:
                print("Cannot reach the API. Check the server and try again.")
            except ValueError:
                print("The server response was not JSON.")

if __name__ == "__main__":
    main()
