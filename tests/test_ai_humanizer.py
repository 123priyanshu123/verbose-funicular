"""
Unit and integration tests for AI Humanizer, Detector, Document Parser, and PDF Generator.
"""

import os
import tempfile
import unittest
import zipfile

from document_parser import extract_text_from_file
from pdf_generator import generate_humanized_pdf
from ai_detector import AIDetectorEngine
from text_humanizer import TextHumanizerEngine


class TestAIHumanizerPipeline(unittest.TestCase):

    def setUp(self):
        self.sample_ai_text = (
            "In today's fast-paced digital age, artificial intelligence plays a pivotal role in transforming various sectors. "
            "Moreover, it is crucial to note that this technological advancement serves as a testament to human ingenuity. "
            "Furthermore, delving into the realm of neural networks underscores the multifaceted nature of deep learning, "
            "which seamlessly integrates into modern workflows as a game-changer. In conclusion, the ever-evolving landscape "
            "presents a rich tapestry of opportunities."
        )

    def test_ai_detector_heuristics(self):
        detector = AIDetectorEngine()
        result = detector.detect_ai(self.sample_ai_text)
        
        self.assertGreaterEqual(result["ai_score"], 60.0)
        self.assertEqual(result["verdict"], "Likely AI-Generated")
        self.assertEqual(result["risk_level"], "HIGH")
        self.assertGreater(len(result["detected_markers"]), 0)
        self.assertTrue(any("delv" in m.lower() for m in result["detected_markers"]))

    def test_text_humanizer_local(self):
        humanizer = TextHumanizerEngine()
        tokens = []
        humanized = humanizer.humanize_stream(
            self.sample_ai_text,
            tone="Standard / Natural",
            intensity="Moderate (Balanced Rewrite)",
            on_token=lambda t: tokens.append(t)
        )
        self.assertTrue(len(humanized) > 50)
        self.assertNotIn("rich tapestry", humanized.lower())
        self.assertNotIn("delve into", humanized.lower())

    def test_pdf_generation_and_text_extraction(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            pdf_path = os.path.join(tmpdir, "test_doc.pdf")
            generated = generate_humanized_pdf(
                output_path=pdf_path,
                text="This is a test humanized sentence. It flows naturally.",
                title="Testing Document",
                ai_score_before=94.5,
                ai_score_after=8.2,
                tone_used="Academic / Scholarly"
            )
            self.assertTrue(os.path.exists(generated))
            self.assertGreater(os.path.getsize(generated), 500)

            # Test text extraction from generated PDF
            extracted, meta = extract_text_from_file(generated)
            self.assertIn("humanized sentence", extracted.lower())
            self.assertEqual(meta["extension"], ".pdf")

    def test_docx_text_extraction(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            docx_path = os.path.join(tmpdir, "test_doc.docx")
            
            # Create a minimal valid .docx archive
            doc_xml = (
                b'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                b'<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                b'<w:body><w:p><w:r><w:t>Hello from sample Word docx.</w:t></w:r></w:p></w:body>'
                b'</w:document>'
            )
            with zipfile.ZipFile(docx_path, "w") as z:
                z.writestr("word/document.xml", doc_xml)

            extracted, meta = extract_text_from_file(docx_path)
            self.assertIn("Hello from sample Word docx", extracted)
            self.assertEqual(meta["extension"], ".docx")


if __name__ == "__main__":
    unittest.main()
