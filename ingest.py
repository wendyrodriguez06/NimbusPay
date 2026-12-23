"""
ingest.py
---------
Etapa 1 del proyecto: lee uno o varios PDF, los divide en fragmentos y crea
la base de conocimiento vectorial (FAISS) que usa el agente.

Uso:
    python ingest.py data/documento.pdf [data/otro.pdf ...]
"""

import sys
from pathlib import Path

import rag


def main(paths: list[str]):
    if not paths:
        sys.exit("Uso: python ingest.py <pdf> [<pdf> ...]")
    if not rag.has_api_key():
        sys.exit("❌ Falta GOOGLE_API_KEY. Copia .env.example como .env y coloca tu clave.")

    pdfs = {}
    for path in map(Path, paths):
        if not path.is_file():
            sys.exit(f"❌ No se encontró el archivo: {path}")
        pdfs[path.name] = path.read_bytes()

    print(f"🧠 Procesando {len(pdfs)} documento(s) y generando embeddings...")
    try:
        vectorstore = rag.build_vectorstore(pdfs)
    except Exception as error:
        sys.exit(f"❌ {rag.friendly_error(error)}\n   Detalle: {error}")
    rag.save_vectorstore(vectorstore)

    print(f"✅ Base de conocimiento creada con {vectorstore.index.ntotal} fragmentos.")
    print("   Ahora puedes ejecutar: python agent.py")


if __name__ == "__main__":
    main(sys.argv[1:])
