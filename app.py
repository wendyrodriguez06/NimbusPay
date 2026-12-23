"""
app.py
------
Interfaz web de NimbusPay, construida con Streamlit. Los colores y la
tipografía están en .streamlit/config.toml.

Uso:
    streamlit run app.py
"""

import base64
import hashlib
import html
import itertools
import logging

import streamlit as st

import rag

rag.DATA_DIR.mkdir(exist_ok=True)

# Preguntas de ejemplo para los documentos incluidos en data/
SUGGESTIONS = {
    "documentacion_tecnica_nimbuspay.pdf": [
        "¿Qué lenguaje usa el backend de NimbusPay?",
        "¿Cómo se protege la información de las tarjetas?",
    ],
    "Brief_Tecnico_EcoAventura_Completo.pdf": ["¿Qué es EcoAventura y a quién va dirigida?"],
}

LOGO = rag.BASE_DIR / "static" / "nimbuspay.svg"
AVATARS = {"user": ":material/person:", "assistant": ":material/description:"}

st.set_page_config(page_title="NimbusPay", page_icon=str(LOGO), layout="centered")

# Los colores salen del tema (config.toml); aquí solo van tamaños y detalles que
# el tema no cubre. `currentColor` hace que sirvan en modo claro y oscuro.
st.html("""
<style>
    .marca { display: flex; align-items: center; gap: 0.7rem; font-size: 1.55rem; font-weight: 700; }
    .marca img { width: 2.4rem; height: 2.4rem; flex: none; }

    /* Streamlit achica botones, etiquetas y casillas: se igualan al texto */
    .stButton button p, .stCheckbox label p, [data-testid="stWidgetLabel"] p,
    [data-testid="stChatInput"] textarea, [data-testid="stAlert"] p { font-size: 1rem !important; }
    [data-testid="stChatMessage"] p, [data-testid="stChatMessage"] li { font-size: 1.05rem; line-height: 1.65; }

    [data-testid="stChatMessage"] { background: transparent; padding: 1rem 1.1rem; }
    [class*="st-key-usuario_"] [data-testid="stChatMessage"] {
        background: color-mix(in srgb, #2F6FE0 12%, transparent);
    }

    /* Streamlit no permite traducir estos dos textos del botón de subida */
    [data-testid="stFileUploaderDropzone"] [data-testid="stBaseButton-secondary"] p { font-size: 0; }
    [data-testid="stFileUploaderDropzone"] [data-testid="stBaseButton-secondary"] p::after { content: "Elegir archivos"; font-size: 1rem; }
    [data-testid="stFileUploaderDropzoneInstructions"] span { font-size: 0; }
    [data-testid="stFileUploaderDropzoneInstructions"] span::after { content: "PDF de hasta 30 MB"; font-size: 0.9rem; }

    @media (max-width: 640px) {
        h1 { font-size: 1.45rem !important; }
        [data-testid="stMainBlockContainer"] { padding-top: 4.5rem; }
    }

    /* Las citas se ven como texto resaltado con marcador sobre un documento */
    [class*="st-key-fuentes_"] button {
        background: #FFE08A; color: #14243A; border: 0; border-radius: 4px;
        padding: 0.2rem 0.65rem; min-height: 2rem;
    }
    [class*="st-key-fuentes_"] button:hover { background: #FFD257; color: #14243A; }
    [class*="st-key-fuentes_"] button * { color: #14243A !important; }
    [class*="st-key-fuentes_"] button p { font-size: 0.92rem !important; }
    .pasaje { border-left: 4px solid #FFD257; padding-left: 0.9rem; line-height: 1.6; margin: 0 0 1rem; }

    .st-key-ejemplos button, .st-key-ejemplos button > div { justify-content: flex-start; text-align: left; }
    .st-key-ejemplos button { padding: 0.65rem 1rem; }
</style>
""")

state = st.session_state
state.setdefault("messages", [])
state.setdefault("failed", {})  # documentos que no se pudieron leer: {huella: motivo}


# ----------------------------------------------------------------------
# Funciones auxiliares
# ----------------------------------------------------------------------
@st.cache_resource(show_spinner=False, max_entries=20)
def embed_pdf(name: str, fingerprint: str, _content: bytes, save: bool):
    return rag.embed_pdf(name, _content, save)


@st.cache_resource(show_spinner=False, max_entries=20)
def join_documents(fingerprints: tuple, _parts: list):
    return rag.join_vectorstore(_parts)


def explain(error: Exception) -> str:
    logging.error("Fallo del agente", exc_info=error)
    return rag.friendly_error(error)


def show_sources(sources: list[dict], index: int):
    if not sources:
        return
    with st.container(horizontal=True, key=f"fuentes_{index}"):
        for source in sources:
            with st.popover(source["label"]):
                for text in source["texts"]:
                    st.html(f'<blockquote class="pasaje">{html.escape(text)}</blockquote>')


def show_message(message: dict, index: int):
    with st.container(key=f"{'usuario' if message['role'] == 'user' else 'agente'}_{index}"):
        with st.chat_message(message["role"], avatar=AVATARS[message["role"]]):
            st.markdown(message["content"])
            show_sources(message.get("sources"), index)


# ----------------------------------------------------------------------
# Barra lateral: documentos
# ----------------------------------------------------------------------
api_ready = rag.has_api_key()
documents = {}  # {nombre: (contenido, ¿es de data/?)}

with st.sidebar:
    logo = base64.b64encode(LOGO.read_bytes()).decode()
    st.html(f'<div class="marca"><img src="data:image/svg+xml;base64,{logo}" alt="">NimbusPay</div>')
    st.subheader("Documentos")
    checklist = st.container(gap="xsmall")

    uploads = st.file_uploader(
        "Agregar PDF", type=["pdf"], accept_multiple_files=True,
        help="Solo tú los ves, y se descartan al cerrar la página.",
    )
    if st.button("Nueva conversación", icon=":material/add:", width="stretch"):
        state.messages = []
        st.rerun()

    for path in sorted(rag.DATA_DIR.glob("*.pdf")):
        documents[path.name] = (path.read_bytes(), True)
    for file in uploads:
        documents[file.name] = (file.getvalue(), False)

    parts, fingerprints, active = [], [], []
    with checklist:
        if not documents:
            st.caption("Aún no hay documentos.")
        for name, (content, is_base) in documents.items():
            # El nombre y el origen forman parte de la clave del documento
            fingerprint = hashlib.sha256(content + f"|{name}|{is_base}".encode()).hexdigest()
            if not st.checkbox(rag.short_name(name), value=True, key=f"doc_{name}") or not api_ready:
                continue
            if fingerprint not in state.failed:
                try:
                    with st.spinner("Leyendo el documento…"):
                        parts += embed_pdf(name, fingerprint, content, is_base)
                    fingerprints.append(fingerprint)
                    active.append(name)
                except Exception as error:
                    state.failed[fingerprint] = explain(error)
            if fingerprint in state.failed:
                st.error(state.failed[fingerprint])
                if st.button("Reintentar", key=f"retry_{fingerprint}"):
                    del state.failed[fingerprint]
                    st.rerun()

# ----------------------------------------------------------------------
# Conversación
# ----------------------------------------------------------------------
question = st.chat_input("Escribe tu pregunta", disabled=not parts) or state.pop("example", None)

intro = st.empty()  # se vacía al instante cuando llega la primera pregunta
if not state.messages and not question:
    with intro.container():
        st.title("Pregunta a tus documentos")
        if not api_ready:
            st.error("Falta la clave de Gemini. Ponla como GOOGLE_API_KEY en el archivo .env "
                     "(o en los Secrets de Streamlit) y reinicia la app.")
        elif not parts:
            st.write("Marca o agrega un PDF en la barra lateral para empezar.")
        else:
            st.write("Respuestas basadas solo en tus documentos, con la página de donde salió cada una.")
            examples = [q for name in active for q in SUGGESTIONS.get(name, [])]
            with st.container(key="ejemplos", gap="xsmall"):
                for example in examples or ["¿De qué tratan estos documentos?"]:
                    st.button(example, width="stretch",
                              on_click=state.__setitem__, args=("example", example))

for index, message in enumerate(state.messages):
    show_message(message, index)

if question and parts:
    show_message({"role": "user", "content": question}, len(state.messages))
    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        try:
            with st.spinner("Buscando en los documentos…"):
                store = join_documents(tuple(fingerprints), parts)
                answer = rag.Answer(store, question, state.messages)
                pieces = iter(answer)
                first = next(pieces)
            st.write_stream(itertools.chain([first], pieces))
        except Exception as error:
            st.error(explain(error))
        else:
            sources = rag.source_list(answer.docs)
            show_sources(sources, len(state.messages) + 1)
            state.messages += [
                {"role": "user", "content": question},
                {"role": "assistant", "content": answer.text, "sources": sources},
            ]
