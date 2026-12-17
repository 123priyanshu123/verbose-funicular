"""
Text Humanizer Engine.
Rewrites AI-generated or rigid text into authentic, organic, human-sounding prose.
Supports real-time token streaming, style/tone customization, and aggressive anti-AI patterns.
"""

import os
import re
from typing import Optional, Callable, Dict, Any, List

HUMANIZER_TONES = [
    "Standard / Natural",
    "Academic / Scholarly",
    "Professional / Executive",
    "Conversational / Casual",
    "Creative / Narrative"
]

HUMANIZER_INTENSITIES = [
    "Moderate (Balanced Rewrite)",
    "Deep (Maximum Human Bypass)",
    "Light (Polished & De-Cliche)"
]


class TextHumanizerEngine:
    def __init__(
        self,
        api_key: Optional[str] = None,
        provider: str = "gemini",
        model_name: Optional[str] = None
    ):
        self.api_key = api_key
        self.provider = provider
        self.model_name = model_name

    def set_credentials(self, api_key: str, provider: str = "gemini", model_name: Optional[str] = None):
        self.api_key = api_key
        self.provider = provider
        if model_name:
            self.model_name = model_name

    def humanize_stream(
        self,
        text: str,
        tone: str = "Standard / Natural",
        intensity: str = "Deep (Maximum Human Bypass)",
        on_token: Optional[Callable[[str], None]] = None
    ) -> str:
        """
        Rewrites the input text to read like genuine human writing, streaming tokens live.
        """
        text = text.strip()
        if not text:
            return ""

        key = self.api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GROQ_API_KEY")

        if key and self.provider == "gemini":
            try:
                return self._humanize_gemini_stream(text, key, tone, intensity, on_token)
            except Exception as e:
                # Fallback to local heuristic humanizer
                pass
        elif key and self.provider == "groq":
            try:
                return self._humanize_groq_stream(text, key, tone, intensity, on_token)
            except Exception:
                pass
        elif key and self.provider == "openai":
            try:
                return self._humanize_openai_stream(text, key, tone, intensity, on_token)
            except Exception:
                pass

        # Local algorithmic humanizer fallback
        return self._local_heuristic_humanize(text, tone, on_token)

    def _build_system_prompt(self, tone: str, intensity: str) -> str:
        intensity_rule = ""
        if "Deep" in intensity:
            intensity_rule = (
                "- Completely restructure sentence syntax. Shatter uniform paragraph pacing.\n"
                "- Introduce significant burstiness: alternate between very brief, punchy sentences (3-6 words) "
                "and flowing, nuanced complex thoughts.\n"
                "- Replace all formal transitions with organic context bridges."
            )
        elif "Light" in intensity:
            intensity_rule = (
                "- Keep the original phrasing mostly intact, but purge robotic cliches and monotonous transitions."
            )
        else:
            intensity_rule = (
                "- Rework robotic sentence rhythms to feel naturally conversational and spontaneous.\n"
                "- Break predictable sentence cadence and vary vocabulary naturally."
            )

        tone_rule = ""
        if "Academic" in tone:
            tone_rule = (
                "TONE: Academic & Scholarly. Maintain intellectual depth, formal precision, and rigorous clarity, "
                "but strip away artificial academic jargon and repetitive passive voice. Write like a seasoned human professor."
            )
        elif "Professional" in tone:
            tone_rule = (
                "TONE: Professional & Executive. Crisp, decisive, persuasive, and results-oriented. Avoid fluff, "
                "corporate babble, or robotic buzzwords."
            )
        elif "Conversational" in tone:
            tone_rule = (
                "TONE: Conversational & Casual. Warm, relatable, authentic human voice. Use first/second person where natural, "
                "colloquial flow, contractions, and engaging pacing."
            )
        elif "Creative" in tone:
            tone_rule = (
                "TONE: Creative & Narrative. Expressive, textured, vivid descriptions, varied cadence, and rhythmic sentence flow."
            )
        else:
            tone_rule = (
                "TONE: Standard & Natural. Balanced, clear, fluent human writing that bypasses AI detectors completely."
            )

        return (
            "You are a master human editor and forensic de-AI humanizer. Your task is to rewrite the provided text so "
            "it reads 100% authentically human and passes all AI detection systems (such as Turnitin, GPTZero, Copyleaks).\n\n"
            "STRICT RULES:\n"
            "1. NEVER use notorious AI clichés: 'delve', 'testament', 'tapestry', 'beacon', 'moreover', 'furthermore', "
            "'in conclusion', 'it is crucial to note', 'pivotal role', 'realm of', 'ever-evolving', 'game-changer', "
            "'underscores', 'harnessing the power', 'paramount'.\n"
            "2. BURSTINESS (Vary sentence lengths dramatically): Mix short, punchy statements with longer, descriptive sentences. "
            "Humans do not speak or write in uniform 18-word sentences.\n"
            "3. PRESERVE ALL CORE FACTS: Keep every factual claim, number, name, technical concept, and code snippet accurate.\n"
            "4. NATURAL CONNECTIVITY: Instead of 'Furthermore,' or 'In addition,', use natural human transitions or just let the thought flow directly.\n"
            f"5. {tone_rule}\n"
            f"6. {intensity_rule}\n\n"
            "Output ONLY the humanized text. Do NOT add any preamble, greeting, markdown backtick fences (unless enclosing actual code), or commentary."
        )

    def _humanize_gemini_stream(
        self,
        text: str,
        key: str,
        tone: str,
        intensity: str,
        on_token: Optional[Callable[[str], None]]
    ) -> str:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=key.strip())
        model = self.model_name or "gemini-flash-lite-latest"
        sys_prompt = self._build_system_prompt(tone, intensity)

        full_text = ""
        try:
            response = client.models.generate_content_stream(
                model=model,
                contents=f"{sys_prompt}\n\nTEXT TO HUMANIZE:\n{text}",
                config=types.GenerateContentConfig(
                    temperature=0.85,
                    top_p=0.95
                )
            )
            for chunk in response:
                if chunk.text:
                    full_text += chunk.text
                    if on_token:
                        on_token(chunk.text)
        except Exception:
            # Non-streaming fallback
            res = client.models.generate_content(
                model=model,
                contents=f"{sys_prompt}\n\nTEXT TO HUMANIZE:\n{text}",
                config=types.GenerateContentConfig(temperature=0.85)
            )
            full_text = res.text or ""
            if on_token and full_text:
                on_token(full_text)

        return full_text.strip()

    def _humanize_groq_stream(
        self,
        text: str,
        key: str,
        tone: str,
        intensity: str,
        on_token: Optional[Callable[[str], None]]
    ) -> str:
        from groq import Groq
        client = Groq(api_key=key.strip())
        model = self.model_name or "llama-3.3-70b-versatile"
        sys_prompt = self._build_system_prompt(tone, intensity)

        completion = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": f"Humanize this text:\n\n{text}"}
            ],
            temperature=0.85,
            stream=True
        )

        full_text = ""
        for chunk in completion:
            delta = chunk.choices[0].delta.content or ""
            if delta:
                full_text += delta
                if on_token:
                    on_token(delta)

        return full_text.strip()

    def _humanize_openai_stream(
        self,
        text: str,
        key: str,
        tone: str,
        intensity: str,
        on_token: Optional[Callable[[str], None]]
    ) -> str:
        import requests
        url = "https://api.openai.com/v1/chat/completions"
        headers = {"Authorization": f"Bearer {key.strip()}", "Content-Type": "application/json"}
        sys_prompt = self._build_system_prompt(tone, intensity)

        payload = {
            "model": self.model_name or "gpt-4o-mini",
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": f"Humanize this text:\n\n{text}"}
            ],
            "temperature": 0.85
        }
        resp = requests.post(url, headers=headers, json=payload, timeout=30)
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"].strip()
        if on_token:
            on_token(content)
        return content

    def _local_heuristic_humanize(
        self,
        text: str,
        tone: str,
        on_token: Optional[Callable[[str], None]]
    ) -> str:
        """
        Smart offline heuristic rewriter that eliminates AI transitions and introduces burstiness.
        """
        replacements = [
            (r"\bdelve into\b", "explore"),
            (r"\bdelves into\b", "explores"),
            (r"\ba testament to\b", "proof of"),
            (r"\btestament to\b", "sign of"),
            (r"\brich tapestry\b", "diverse mix"),
            (r"\btapestry\b", "mosaic"),
            (r"\bbeacon of hope\b", "promising sign"),
            (r"\bbeacon of\b", "model of"),
            (r"\bit is crucial to note that\b", "notably,"),
            (r"\bit is crucial to\b", "we should"),
            (r"\bit is important to note that\b", "in particular,"),
            (r"\bplays a pivotal role in\b", "is central to"),
            (r"\bpivotal role\b", "key part"),
            (r"\bin the realm of\b", "in"),
            (r"\bever-evolving\b", "changing"),
            (r"\bshed light on\b", "clarify"),
            (r"\bgame-changer\b", "breakthrough"),
            (r"\bnavigating the complexities of\b", "working through"),
            (r"\bacts as a cornerstone\b", "forms the base"),
            (r"\bcornerstone\b", "foundation"),
            (r"\bunderscores the importance of\b", "highlights"),
            (r"\bunderscores\b", "stresses"),
            (r"\bharnessing the power of\b", "using"),
            (r"\bmultifaceted\b", "complex"),
            (r"\bat the forefront of\b", "leading"),
            (r"\bseamlessly integrates\b", "blends easily"),
            (r"\bparamount importance\b", "critical value"),
            (r"^Moreover,\s*", ""),
            (r"^Furthermore,\s*", ""),
            (r"^Additionally,\s*", "Also, "),
            (r"^In conclusion,\s*", "Ultimately, "),
            (r"^To sum up,\s*", "All in all, "),
            (r"\bMoreover,\b", "What's more,"),
            (r"\bFurthermore,\b", "Beyond that,"),
            (r"\bAdditionally,\b", "Also,"),
            (r"\bIn conclusion,\b", "In the end,"),
        ]

        result_paras = []
        for para in text.split("\n\n"):
            p = para.strip()
            if not p:
                continue

            for pattern, repl in replacements:
                p = re.sub(pattern, repl, p, flags=re.IGNORECASE)

            # Break long uniform sentences to introduce burstiness
            sentences = re.split(r'(?<=[.!?])\s+', p)
            new_sentences = []
            for s in sentences:
                s_words = s.split()
                # If sentence is extremely long (>30 words), split on natural conjunctions
                if len(s_words) > 30 and " because " in s:
                    parts = s.split(" because ", 1)
                    new_sentences.append(parts[0].strip() + ".")
                    new_sentences.append("This is because " + parts[1].strip())
                elif len(s_words) > 32 and " and " in s:
                    parts = s.split(" and ", 1)
                    new_sentences.append(parts[0].strip() + ".")
                    new_sentences.append("Also, " + parts[1].strip())
                else:
                    new_sentences.append(s)

            result_paras.append(" ".join(new_sentences))

        humanized = "\n\n".join(result_paras)
        if on_token:
            on_token(humanized)
        return humanized
