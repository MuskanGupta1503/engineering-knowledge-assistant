from pathlib import Path
from pypdf import PdfReader


def parse_pdf(file_path):
    reader = PdfReader(file_path)

    documents = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        if text.strip():
            documents.append({
                "text": text,
                "source": Path(file_path).name,
                "page": page_number
            })

    return documents


def parse_text(file_path):
    text = Path(file_path).read_text(encoding="utf-8")

    return [{
        "text": text,
        "source": Path(file_path).name,
        "page": None
    }]


def parse_document(file_path):
    extension = Path(file_path).suffix.lower()

    if extension == ".pdf":
        return parse_pdf(file_path)

    if extension in [".txt", ".md"]:
        return parse_text(file_path)

    raise ValueError(f"Unsupported file type: {extension}")