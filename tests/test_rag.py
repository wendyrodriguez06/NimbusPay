"""Pruebas sin conexión ni clave de API. Uso: python -m unittest discover tests"""

import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

import rag

PDF = "documentacion_tecnica_nimbuspay.pdf"


class FakeEmbeddings(DeterministicFakeEmbedding):
    def embed_documents(self, texts, task_type=None):
        CALLS.append((task_type, texts))
        return super().embed_documents(texts)


class FakeLLM:
    """Entrega la respuesta de tres en tres letras, como el modelo real."""

    def __init__(self, answer):
        self.answer = answer

    def stream(self, prompt):
        self.prompt = prompt
        for i in range(0, len(self.answer), 3):
            yield SimpleNamespace(content=self.answer[i : i + 3])


CALLS = []


def doc(name, page):
    return Document(page_content="texto", metadata={"source_file": name, "page": page})


class RagTest(unittest.TestCase):
    def setUp(self):
        CALLS.clear()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        for name, value in {
            "get_embeddings": lambda: FakeEmbeddings(size=32),
            "EMBEDDINGS_CACHE": Path(folder.name) / "embeddings",
        }.items():
            fake = patch.object(rag, name, value)
            fake.start()
            self.addCleanup(fake.stop)
        self.pdf = (rag.DATA_DIR / PDF).read_bytes()

    def ask(self, llm, question, history=()):
        """Devuelve (lo que se vio en pantalla, la respuesta)."""
        store = rag.build_vectorstore({PDF: self.pdf})
        with patch.object(rag, "get_llm", lambda name: llm):
            answer = rag.Answer(store, question, list(history))
            return "".join(answer), answer

    def test_paginas_desde_uno(self):
        docs = [doc("a.pdf", 2), doc("a.pdf", 0), doc("b.pdf", 1)]
        self.assertEqual(rag.format_sources(docs), "a.pdf (pág. 1, 3) · b.pdf (pág. 2)")

    def test_solo_cita_lo_usado(self):
        docs = [doc("a.pdf", 0), doc("b.pdf", 0)]
        for line in ("FUENTES: 2", "**FUENTES:** 2", "Fuentes: 2, 9\n"):
            self.assertEqual(rag.split_answer(f"Hola.\n\n{line}", docs), ("Hola.", docs[1:]))
        self.assertEqual(rag.split_answer("Hola.", docs), ("Hola.", docs))

    def test_no_muestra_la_linea_de_fuentes(self):
        for text in ("Hola.\n\nFin.", "Una lista:\n\n- Fuentes de datos\n- F", "FUENTES de agua."):
            shown, answer = self.ask(FakeLLM(f"{text}\n\n**FUENTES:** 1"), "¿Qué es?")
            self.assertEqual((shown, answer.text, len(answer.docs)), (text, text, 1))

    def test_sin_respuesta_no_cita(self):
        shown, answer = self.ask(FakeLLM("No encontré esa información.\nFUENTES: ninguna"), "¿Quién ganó?")
        self.assertEqual((shown, answer.docs), ("No encontré esa información.", []))

    def test_pregunta_de_seguimiento(self):
        llm = FakeLLM("React 18.\nFUENTES: 1")
        history = [
            {"role": "user", "content": "¿Qué usa el backend?"},
            {"role": "assistant", "content": "Python con FastAPI."},
        ]
        self.ask(llm, "¿y el frontend?", history)
        self.assertEqual(
            CALLS[-1],
            ("RETRIEVAL_QUERY", ["¿y el frontend?", "¿Qué usa el backend?\n¿y el frontend?"]),
        )
        self.assertIn("Agente: Python con FastAPI.", llm.prompt)

    def test_si_el_modelo_se_cuelga_usa_el_de_respaldo(self):
        hang = threading.Event()
        self.addCleanup(hang.set)
        stuck = SimpleNamespace(stream=lambda prompt: iter(lambda: hang.wait(), True))
        models = {rag.CHAT_MODEL: stuck, rag.FALLBACK_MODEL: FakeLLM("Hola.")}
        with patch.object(rag, "MODEL_WAIT", 0.2), patch.object(rag, "get_llm", models.get):
            self.assertEqual("".join(rag.stream_model("x")), "Hola.")
        with (
            patch.object(rag, "MODEL_WAIT", 0.2),
            patch.object(rag, "FALLBACK_WAIT", 0.2),
            patch.object(rag, "get_llm", lambda name: stuck),
            self.assertRaisesRegex(rag.RagError, "no respondió a tiempo"),
        ):
            list(rag.stream_model("x"))

    def test_cada_pdf_se_procesa_una_vez(self):
        first = rag.embed_pdf(PDF, self.pdf)
        again = rag.embed_pdf(PDF, self.pdf)
        self.assertEqual(len(CALLS), 1)
        self.assertEqual([d for d, _ in first], [d for d, _ in again])

    def test_los_pdf_subidos_no_se_guardan(self):
        rag.embed_pdf(PDF, self.pdf, save=False)
        self.assertFalse(rag.EMBEDDINGS_CACHE.exists())

    def test_pdf_invalido(self):
        with self.assertRaises(rag.RagError):
            rag.read_pdf("malo.pdf", b"esto no es un PDF")


if __name__ == "__main__":
    unittest.main()
