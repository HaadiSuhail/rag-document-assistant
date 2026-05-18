from pypdf import PdfReader

def clean_text(text):
    return " ".join(text.replace("\n", " ").split())


def chunk_text(text, size=800, overlap=150):
    chunks = []
    for i in range(0, len(text), size - overlap):
        chunk = text[i:i+size]
        if len(chunk.strip()) > 50:
            chunks.append(chunk)
    return chunks


def extract_text(files):
    texts = []

    for file in files:
        if file.name.endswith(".pdf"):
            reader = PdfReader(file)
            text = ""
            for page in reader.pages:
                text += page.extract_text() or ""
            texts.append(text)

        elif file.name.endswith(".txt") or file.name.endswith(".log"):
            texts.append(file.read().decode("utf-8"))

    return texts