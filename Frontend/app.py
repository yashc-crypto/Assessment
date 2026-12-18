"""Minimal light-themed Streamlit chatbot UI for the Inbox triage API."""

import httpx
import streamlit as st

DEFAULT_API_URL = "http://127.0.0.1:8000"
INTRO_MESSAGE = (
    "Enter a customer support ticket below to generate a policy-backed draft reply."
)


def request_triage(api_url: str, message: str) -> dict:
    """Send a ticket to POST /triage and return a structured result or safe error."""
    base_url = api_url.strip().rstrip("/") or DEFAULT_API_URL
    try:
        with httpx.Client(base_url=base_url, timeout=65, trust_env=False) as client:
            response = client.post("/triage", json={"message": message})
    except httpx.HTTPError:
        return {"error": "Cannot reach the backend API. Ensure the FastAPI server is running."}

    try:
        payload = response.json()
    except ValueError:
        return {"error": f"Server returned HTTP {response.status_code} with non-JSON content."}

    if response.status_code != 200:
        detail = payload.get("detail") if isinstance(payload, dict) else None
        if isinstance(detail, str) and detail.strip():
            return {"error": f"HTTP {response.status_code}: {detail}"}
        return {"error": f"Request failed with HTTP {response.status_code}."}

    if not isinstance(payload, dict):
        return {"error": "Server returned an unexpected response format."}

    return {"data": payload}


def render_assistant_entry(entry: dict) -> None:
    """Render an assistant chat message from session state."""
    if "intro" in entry:
        st.write(entry["intro"])
        return

    if "error" in entry:
        st.error(entry["error"])
        return

    data = entry.get("data", {})
    category = data.get("category", "other")
    priority = data.get("priority", "normal")
    reply = data.get("reply", "")
    sources = data.get("sources", [])

    st.markdown(f"**Category:** `{category}` | **Priority:** `{priority}`")
    st.write(reply)

    if sources:
        lines = [
            f"- {src.get('document', 'Unknown')} (page {src.get('page', '?')})"
            for src in sources
            if isinstance(src, dict)
        ]
        if lines:
            st.markdown("**Sources:**\n" + "\n".join(lines))
            return
    st.caption("Sources: No supporting policy citations.")


def main() -> None:
    st.set_page_config(page_title="Inbox Policy Assistant", layout="centered")
    st.title("Inbox Policy Assistant")
    st.caption("Draft customer support replies grounded in internal policy documents.")

    with st.sidebar:
        st.header("Settings")
        api_url = st.text_input("Backend API URL", value=DEFAULT_API_URL)
        if st.button("Clear conversation", use_container_width=True):
            st.session_state.messages = [{"role": "assistant", "intro": INTRO_MESSAGE}]
            st.rerun()

    if "messages" not in st.session_state:
        st.session_state.messages = [{"role": "assistant", "intro": INTRO_MESSAGE}]

    for entry in st.session_state.messages:
        with st.chat_message(entry["role"]):
            if entry["role"] == "user":
                st.write(entry["content"])
            else:
                render_assistant_entry(entry)

    prompt = st.chat_input("Enter a customer ticket...")
    if prompt is None:
        return

    user_entry = {"role": "user", "content": prompt}
    st.session_state.messages.append(user_entry)
    with st.chat_message("user"):
        st.write(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Drafting response..."):
            result = request_triage(api_url, prompt)
        assistant_entry = {"role": "assistant", **result}
        render_assistant_entry(assistant_entry)

    st.session_state.messages.append(assistant_entry)


if __name__ == "__main__":
    main()
