import fitz


def extract_pdf_text(path, skip_pages=10):
    doc = fitz.open(path)
    text = ""

    for page in doc[skip_pages:]:
        text += page.get_text()

    return text







