"""
agent.py
--------
Etapa 2 del proyecto: chat por consola con el agente, que responde usando
como única fuente la base de conocimiento creada por ingest.py.

Uso:
    python agent.py
"""

import sys

import rag


def run_cli():
    if not rag.VECTORSTORE_PATH.exists():
        sys.exit("❌ No hay base de conocimiento. Ejecuta: python ingest.py data/tu_documento.pdf")
    if not rag.has_api_key():
        sys.exit("❌ Falta GOOGLE_API_KEY. Copia .env.example como .env y coloca tu clave.")

    vectorstore = rag.load_vectorstore()
    history = []
    print("🤖 NimbusPay — pregunta lo que quieras sobre tus documentos.")
    print("   (escribe 'salir' para terminar)\n")

    while True:
        try:
            question = input("Tú: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if question.lower() in ("salir", "exit", "quit"):
            break
        if not question:
            continue

        try:
            answer = rag.Answer(vectorstore, question, history)
            print("\nAgente: ", end="")
            for piece in answer:
                print(piece, end="", flush=True)
            print("\n")
        except Exception as error:
            print(f"\n❌ {rag.friendly_error(error)}\n   Detalle: {error}\n")
            continue

        history += [
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer.text},
        ]
        if answer.docs:
            print(f"   📎 Fuente: {rag.format_sources(answer.docs)}\n")

    print("👋 ¡Hasta luego!")


if __name__ == "__main__":
    run_cli()
