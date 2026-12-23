# NimbusPay — Asistente de Documentos con IA

> Agente de inteligencia artificial que responde preguntas en **lenguaje
> natural** sobre documentos internos de una empresa, usando una
> arquitectura de **RAG (Retrieval Augmented Generation)** sobre el modelo
> **Gemini** de Google.

Proyecto final del programa de IA de Alura — convierte documentos PDF
estáticos (manuales, políticas, informes) en una fuente de conocimiento
conversacional, accesible por cualquier persona del equipo sin necesidad
de abrir o buscar dentro de los archivos.

---

## Tabla de contenidos

- [¿Qué problema resuelve?](#qué-problema-resuelve)
- [Arquitectura](#arquitectura)
- [Cómo funciona el agente, paso a paso](#cómo-funciona-el-agente-paso-a-paso)
- [Tecnologías](#tecnologías)
- [Estructura del proyecto](#estructura-del-proyecto)
- [Cómo ejecutarlo localmente](#cómo-ejecutarlo-localmente)
- [Interfaz web (Streamlit)](#funcionalidades-de-la-interfaz-web)
- [Ejemplos de preguntas y respuestas](#ejemplos-de-preguntas-y-respuestas)
- [Despliegue](#despliegue)
- [Limitaciones conocidas](#limitaciones-conocidas)

---

## ¿Qué problema resuelve?

Los equipos internos de una empresa (fintech, consultora o startup) suelen
tener grandes volúmenes de documentos —manuales, políticas, informes,
hojas de cálculo— y las personas colaboradoras pierden tiempo valioso
buscando información específica dentro de ellos.

**NimbusPay** resuelve esto exponiendo el contenido de esos documentos
a través de un chat: cualquier persona puede preguntar en español natural
(*"¿cuántos días de vacaciones tengo?"*, *"¿qué lenguaje usa el backend?"*)
y recibir una respuesta directa, sin abrir un solo PDF.

---

## Arquitectura

```
 ┌───────────────┐     ┌────────────────┐     ┌──────────────────────┐
 │   Documento    │ →   │   ingest.py    │ →   │    Base vectorial     │
 │   PDF          │     │  (PyPDF +      │     │    FAISS (local)      │
 │                │     │   LangChain)   │     │                       │
 └───────────────┘     └────────────────┘     └───────────┬───────────┘
                                                            │
                          Pregunta del usuario              │
                                 │                          ▼
                                 ▼                 ┌──────────────────┐
                          ┌─────────────┐          │    Retriever      │
                          │  agent.py   │ ←──────  │  (busca los k      │
                          │  / app.py   │          │  fragmentos más    │
                          └──────┬──────┘          │  relevantes)       │
                                 │                  └──────────────────┘
                                 ▼
                        ┌──────────────────┐
                        │   Gemini (LLM)    │
                        │   genera la       │
                        │   respuesta final │
                        └──────────────────┘
```

El proyecto sigue el patrón **RAG**: en lugar de "entrenar" un modelo con
los documentos (costoso y lento), se indexan sus fragmentos como vectores
y, en el momento de cada pregunta, se recuperan solo los fragmentos
relevantes para dárselos al modelo de lenguaje como contexto. Esto permite
que el agente responda con información **actualizada y verificable**,
citando la página exacta de donde salió cada respuesta, y sin inventar
datos que no estén en el documento.

---

## Cómo funciona el agente, paso a paso

### Etapa 1 — Ingesta del documento (`ingest.py`)

1. **Carga:** `PyPDFLoader` (LangChain) lee el PDF página por página.
2. **Fragmentación (chunking):** `RecursiveCharacterTextSplitter` divide el
   texto en fragmentos de ~1000 caracteres, con un solape (overlap) de 150
   caracteres entre fragmentos consecutivos, para no perder contexto en los
   cortes.
3. **Embeddings:** cada fragmento se convierte en un vector numérico
   (3072 dimensiones) usando el modelo `gemini-embedding-001` de Google —
   estos vectores capturan el *significado* del texto, no solo las
   palabras.
4. **Indexación:** los vectores se guardan en un índice **FAISS**
   (Facebook AI Similarity Search), una base de datos vectorial que corre
   100% local y permite búsquedas de similitud casi instantáneas.

### Etapa 2 — Conversación (`agent.py` / `app.py`)

1. El usuario escribe una pregunta en lenguaje natural.
2. La pregunta se convierte también en un vector de embeddings. Si es un
   seguimiento (*"¿y el frontend?"*), se busca además unida a la pregunta
   anterior, para conservar el tema.
3. El **retriever** compara esos vectores contra el índice FAISS y recupera
   los **4 fragmentos más similares** de cada búsqueda.
4. Esos fragmentos se insertan como contexto en un *prompt* junto con la
   conversación reciente y la pregunta, y se envían al modelo
   `gemini-3.5-flash-lite`. Si falla o agota su cuota, responde
   `gemini-flash-latest`.
5. La respuesta aparece **mientras se va generando**, con la instrucción
   explícita de **no inventar información** que no esté en el contexto.
6. Al terminar se muestran las páginas que el modelo indicó haber usado; al
   tocarlas se lee el pasaje original. Si no encontró la información, no se
   cita ninguna fuente.

> Este diseño (recuperar antes de generar, y prohibir inventar datos)
> es lo que distingue a un agente RAG confiable de un chatbot genérico:
> las respuestas están **ancladas** a una fuente verificable.

---

## Tecnologías

| Componente | Tecnología |
|---|---|
| Lenguaje | Python 3.12 o superior (probado en 3.12 y 3.14) |
| Orquestación del agente | LangChain |
| Lectura de PDF | PyPDF |
| Base vectorial | FAISS (local, en disco) |
| Modelo de embeddings | Gemini (`gemini-embedding-001`) |
| Modelo de lenguaje (LLM) | Gemini (`gemini-3.5-flash-lite`; se cambia con `GEMINI_MODEL` en `.env`) |
| Interfaz web | Streamlit |
| Infraestructura / despliegue | Oracle Cloud Infrastructure (OCI Compute) |

---

## Estructura del proyecto

```
NimbusPay/
├── data/                  # Documentos PDF de entrada
├── vectorstore/           # Índice y vectores generados (no se sube a git)
├── rag.py                 # Lógica común: PDF, índice, preguntas y fuentes
├── tests/                 # Pruebas (no necesitan clave de API)
├── ingest.py              # Etapa 1: procesamiento del documento
├── agent.py               # Etapa 2: agente conversacional (consola)
├── app.py                 # Etapa 2: interfaz web (Streamlit)
├── .streamlit/config.toml # Colores, tipografía y límite de subida
├── static/                # Logo y tipografía
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## Cómo ejecutarlo localmente

1. **Clonar el repositorio y crear un entorno virtual**
   ```bash
   git clone <url-de-tu-repo>
   cd NimbusPay
   python -m venv venv
   source venv/bin/activate   # En Windows: venv\Scripts\Activate.ps1
   ```

2. **Instalar dependencias**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configurar la clave de API**
   ```bash
   cp .env.example .env
   ```
   Edita `.env` y coloca tu clave gratuita de
   [Google AI Studio](https://aistudio.google.com/app/apikey).

4. **Colocar tu(s) documento(s)**
   Copia tu(s) PDF dentro de la carpeta `data/`, por ejemplo:
   `data/Brief_Tecnico_EcoAventura_Completo.pdf`

5. **Elegir cómo correr el agente — dos opciones:**

   **Opción A — Chat por consola:**
   ```bash
   python ingest.py data/Brief_Tecnico_EcoAventura_Completo.pdf
   python agent.py
   ```
   `ingest.py` procesa el documento una sola vez (crea la base de
   conocimiento en `vectorstore/`), y `agent.py` abre el chat en la
   terminal, donde escribes tu pregunta y presionas Enter. Para combinar
   varios documentos: `python ingest.py data/uno.pdf data/otro.pdf`.

   **Opción B — Interfaz web (recomendada):**
   ```bash
   streamlit run app.py
   ```
   Se abre automáticamente en `http://localhost:8501`. Los documentos de
   `data/` se leen solos la primera vez (no hace falta correr `ingest.py`)
   y puedes conversar directamente en el navegador.

6. **Ejecutar las pruebas (opcional):** `python -m unittest discover tests`

---

##  Funcionalidades de la interfaz web

La interfaz de `app.py` (ver Opción B más arriba) incluye:
- **Selección de documentos:** marca o desmarca cada PDF y el cambio se
  aplica al instante. Cada documento se procesa una sola vez.
- **Subida directa:** arrastra uno o varios PDF. Solo los ve quien los subió
  y no se guardan en `data/`; para dejar un documento fijo, agrégalo a esa
  carpeta.
- **Citas verificables:** cada respuesta muestra sus páginas; al tocarlas se
  abre el pasaje original.
- **Tema claro / oscuro:** sigue el del sistema y se cambia en el menú ⋮.
- **Conversación** con preguntas de seguimiento y botón para empezar otra.

---

##  Ejemplos de preguntas y respuestas

El agente puede combinar el contenido de **varios documentos a la vez**
dentro de una sola base de conocimiento (en este caso, un brief técnico
de producto, un manual de políticas de RH y documentación técnica de una
fintech). Cada respuesta indica de qué archivo y página específica salió
la información:

> **Pregunta:** ¿Qué es EcoAventura?
> **Agente:** EcoAventura es una aplicación móvil de educación ambiental
> dirigida a niños y jóvenes de 8 a 18 años. Enseña conceptos de
> ecología, biodiversidad y hábitos sostenibles de manera lúdica,
> mediante mecánicas de juego, retos diarios, colecciones de especies y
> narrativas interactivas.
>  `Brief_Tecnico_EcoAventura_Completo.pdf` (pág. 1, 2, 3, 13)

> **Pregunta:** Háblame sobre las políticas de RH
> **Agente:** Con base en el Manual de Políticas de Recursos Humanos, las
> políticas generales abarcan: objetivo y alcance (lineamientos, derechos
> y obligaciones para todos los colaboradores); reclutamiento y selección
> basado en mérito e igualdad de oportunidades; compensación y beneficios
> (bandas salariales, seguro médico, bono de desempeño, auxilios de
> alimentación y transporte, plan de capacitación); evaluación de
> desempeño periódica; y proceso de salida (notificación formal,
> entrevista de salida, liquidación y devolución de activos).
>  `Politicas_RH.pdf` (pág. 1, 2, 4, 5)

> **Pregunta:** ¿Qué es NimbusPay?
> **Agente:** NimbusPay es una fintech que ofrece servicios de pagos
> digitales y billetera electrónica para pequeñas y medianas empresas en
> Latinoamérica.
>  `documentacion_tecnica_nimbuspay.pdf` (pág. 1, 2, 3)

---

##  Despliegue

> **Nota sobre la infraestructura elegida:** el enunciado del challenge
> sugiere Oracle Cloud Infrastructure (OCI) como opción de despliegue, pero
> aclara explícitamente que es una sugerencia y no una obligación. Se
> intentó el despliegue en una instancia `VM.Standard.A1.Flex` de OCI
> (documentado más abajo), pero la región de Bogotá presentó falta de
> capacidad disponible de forma persistente para ese shape (error *"Out of
> capacity"*, una limitación de infraestructura de Oracle, no del
> proyecto). Por esa razón, el despliegue final se realizó en **Streamlit
> Community Cloud**, una plataforma gratuita más adecuada para una app
> Streamlit como esta.

###  Aplicación desplegada

**URL pública:** [https://nimbuspay-alura.streamlit.app/](https://nimbuspay-alura.streamlit.app/)

### Pasos del despliegue en Streamlit Community Cloud

1. Subir el repositorio a GitHub (con `.env` excluido vía `.gitignore`).
2. Ingresar a [share.streamlit.io](https://share.streamlit.io) con la
   cuenta de GitHub.
3. Crear una nueva app, seleccionando este repositorio, la rama `main` y
   el archivo `app.py` como punto de entrada.
4. Configurar la clave de API como **Secret** (`GOOGLE_API_KEY`) desde el
   panel de configuración de la app, en lugar de subir el archivo `.env`.
5. Desplegar. Streamlit instala automáticamente las dependencias de
   `requirements.txt` y publica la app en una URL pública.

### Intento de despliegue en OCI (referencia)

Se documentó y probó la siguiente configuración en OCI, por si se retoma
en el futuro cuando haya capacidad disponible:

| Parámetro | Valor |
|---|---|
| Shape | `VM.Standard.A1.Flex` (Always Free-eligible) |
| Recursos | 1 OCPU / 6 GB RAM |
| Boot volume | 50 GB |
| Sistema operativo | Oracle Linux 9 |
| Región | South America Central (Bogotá) |

Pasos generales: crear la instancia con SSH keys → conectarse por SSH →
instalar Python y `git` → clonar el repositorio → configurar `.env` →
correr `ingest.py` → abrir el puerto 8501 en las reglas de seguridad →
levantar `streamlit run app.py --server.port 8501 --server.address 0.0.0.0`.

---

## Limitaciones conocidas

- Las respuestas dependen enteramente del contenido del PDF indexado; el
  agente está instruido para **no inventar información** que no esté en
  el documento.
- Los PDF escaneados (solo imágenes) no se pueden leer sin pasarlos antes
  por un OCR.
- El índice FAISS se genera localmente en disco; si se despliega en más
  de una instancia, cada una necesita su propia copia del índice o un
  proceso de sincronización.
- La capacidad gratuita de instancias `A1.Flex` en algunas regiones de OCI
  (incluida Bogotá) puede estar limitada por alta demanda, lo que puede
  retrasar la creación de la instancia (error *"Out of capacity"*); no es
  un problema de configuración del proyecto.