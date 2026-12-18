# Inbox | AI/ML trainee coding round

**3 hours including a 15-minute live change • Python 3.11 or 3.12 • Terminal only**

A support agent needs a draft response to each ticket, backed by the correct policy. Repair the supplied FastAPI service and add retrieval using **LangChain or LlamaIndex**. The agent reviews the draft before sending it. This app never sends a customer reply.

Read **issues.md** for the requirements and examples. Use only the synthetic policies and tickets. No frontend, model training, login or external database is required. Docker is optional.

## Before the clock starts

Open a terminal inside the extracted inbox directory. Confirm the interviewer's rules for coding assistants and model access. Create a virtual environment.

    python -m venv .venv
    source .venv/bin/activate

In Windows PowerShell activate with `.venv\Scripts\Activate.ps1`. Choose **one** installation command based on your preferred framework.

    python -m pip install -r rag-langchain.txt

or

    python -m pip install -r rag-llamaindex.txt

These files include the base requirements and suggested OpenAI embedding integrations. If using local embeddings, you can install requirements.txt plus your chosen framework and model packages instead. Record the exact installation command in NOTES.md.

    python policies.py
    python -m unittest -v

Expect eight pages from four PDFs. The starter has **one passing test and two intentional failures**. The tests mock retrieval and generation. No API key is needed for these checks.

For the live demo, ask the interviewer to configure a dedicated test key in OPENAI_API_KEY or a local .env based on .env.example. Use an approved chat model supporting JSON responses. Confirm embedding access if using hosted embeddings. Live requests may incur charges. If access fails, report it immediately, continue with mocked tests and document any unverified behavior. Never submit or print a key.

## Run from two terminals

Activate the same environment in each terminal. Start the server in the first.

    python -m uvicorn app:app --reload

In the second, start the provided client.

    python cli.py

Enter a ticket or type /exit. The starter is intentionally incomplete. You may also test POST /triage directly. No changes to the CLI are required.

## What to submit

Submit your source, tests, policy PDFs, dependency files and completed NOTES.md. Include Docker files only if attempted. Exclude .env, virtual environments, cached models, indexes, logs and credentials. Check the ZIP contents before sharing. Be ready to explain one retrieved passage and one failure case.
