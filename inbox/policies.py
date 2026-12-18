"""Provided PDF reader. Each page has its own citation metadata."""
from pathlib import Path
from pypdf import PdfReader

def load_pages():
    directory = Path(__file__).resolve().parent / "policies"
    for path in sorted(directory.glob("*.pdf")):
        for number, page in enumerate(PdfReader(path).pages, start=1):
            yield {"document": path.name, "page": number, "text": page.extract_text()}

if __name__ == "__main__":
    for page in load_pages():
        print(page["document"], page["page"], len(page["text"]), "characters")
