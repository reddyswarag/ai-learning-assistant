from pathlib import Path
from pypdf import PdfReader


def ingest_documents():
    chunks = []

    for pdf in sorted(Path("docs").glob("ser494_module_*.pdf")):
        reader = PdfReader(pdf)

        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            text = " ".join(text.split())

            chunk_size = 200
            overlap = 40

            words = text.split()

            for start in range(0, len(words), chunk_size - overlap):
                chunk_text = " ".join(words[start:start + chunk_size])

                chunks.append({
                    "chunk_id": f"{pdf.stem}_{page_number}_{start}",
                    "source": pdf.name,
                    "page": page_number,
                    "text": chunk_text
                })

                if start + chunk_size >= len(words):
                    break

    return chunks