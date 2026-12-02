import unittest
import fitz

import tests.test_helpers  # noqa: F401
from app.services import pdf_service


def _make_pdf_bytes(pages: list[str]) -> bytes:
    doc = fitz.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


class TestPdfService(unittest.TestCase):
    def test_extract_text_from_valid_pdf(self) -> None:
        pdf_bytes = _make_pdf_bytes(["Page one hello world.", "Page two details."])
        text = pdf_service.extract_text_from_pdf(pdf_bytes)
        self.assertIn("Page one hello world.", text)
        self.assertIn("Page two details.", text)

    def test_extract_text_from_image_only_pdf_raises(self) -> None:
        pdf_bytes = _make_pdf_bytes([""])
        with self.assertRaises(ValueError):
            pdf_service.extract_text_from_pdf(pdf_bytes)

    def test_assess_extraction_quality_clean_and_garbled(self) -> None:
        clean = "This is a clean executive report covering Q4 revenue growth of 24 percent across regions."
        self.assertFalse(pdf_service.assess_extraction_quality(clean)["is_likely_garbled"])

        short = "Too short"
        self.assertTrue(pdf_service.assess_extraction_quality(short)["is_likely_garbled"])

        garbled_symbols = "@#$%^&*~`^#@$%^&*~`^#@$%^&*~`^#@$%^&*~`^#@$%^&*~`^#@$%^&*~`^"
        self.assertTrue(pdf_service.assess_extraction_quality(garbled_symbols)["is_likely_garbled"])

        long_unbroken = "a" * 80
        self.assertTrue(pdf_service.assess_extraction_quality(long_unbroken)["is_likely_garbled"])

    def test_structural_and_recursive_chunking(self) -> None:
        legal_doc = (
            "ARTICLE I Definitions\nThis agreement defines key terms.\n\n"
            "Section 1.1 Term\nThe term shall last twelve months.\n\n"
            "1.2 Termination\nEither party may terminate with 30 days notice."
        )
        chunks = pdf_service.split_text_into_chunks(legal_doc, source_filename="contract.pdf")
        self.assertGreaterEqual(len(chunks), 3)
        self.assertTrue(all(c.metadata["source"] == "contract.pdf" for c in chunks))
        self.assertTrue(all(c.metadata["split_method"] == "structural" for c in chunks))

        huge_section = "Section 1.1 Giant\n" + ("Sentence about compliance and audit controls. " * 90)
        fallback_chunks = pdf_service.split_text_into_chunks(huge_section, source_filename="big.pdf")
        self.assertGreater(len(fallback_chunks), 1)
        self.assertTrue(any(c.metadata["split_method"] == "recursive_fallback" for c in fallback_chunks))


if __name__ == "__main__":
    unittest.main()
