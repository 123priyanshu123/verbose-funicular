import unittest
from unittest.mock import Mock, patch

from interview_helper import InterviewHelperEngine


class GeminiInterviewAnswerTests(unittest.TestCase):
    def test_gemini_provider_streams_question_to_gemini(self):
        engine = InterviewHelperEngine(provider="gemini", api_key="test-key")
        on_token = Mock()

        with patch.object(engine, "_generate_gemini_stream", return_value="A streamed answer.") as generate:
            answer = engine.generate_interview_response_stream(
                "How would you design a cache?",
                on_token=on_token,
            )

        self.assertEqual(answer, "A streamed answer.")
        generate.assert_called_once()
        self.assertEqual(generate.call_args.args[0], "How would you design a cache?")
        self.assertEqual(generate.call_args.args[1], "test-key")

    def test_gemini_provider_requires_its_own_key(self):
        engine = InterviewHelperEngine(provider="gemini")

        with patch.dict("os.environ", {"GEMINI_API_KEY": "", "GROQ_API_KEY": "other-key"}, clear=True):
            with patch.object(engine, "_generate_smart_fallback_stream") as fallback:
                with self.assertRaisesRegex(ValueError, "Gemini API key"):
                    engine.generate_interview_response_stream("Explain caching.")

        fallback.assert_not_called()

    def test_gemini_errors_are_not_replaced_with_offline_fallback(self):
        engine = InterviewHelperEngine(provider="gemini", api_key="test-key")

        with patch.object(engine, "_generate_gemini_stream", side_effect=RuntimeError("Gemini unavailable")):
            with patch.object(engine, "_generate_smart_fallback_stream") as fallback:
                with self.assertRaisesRegex(RuntimeError, "Gemini unavailable"):
                    engine.generate_interview_response_stream("Explain caching.")

        fallback.assert_not_called()


if __name__ == "__main__":
    unittest.main()
