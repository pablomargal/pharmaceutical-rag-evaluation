import os

# -------------------------------------------------------------
# RUTAS
# -------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_RAW = os.path.join(BASE_DIR, "data", "raw", "dataset_raw.json")
DATA_CLEAN = os.path.join(BASE_DIR, "data", "processed", "dataset_processed.json")
QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "prospectos_cima"

# -------------------------------------------------------------
# EMBEDDING
# -------------------------------------------------------------
EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"

# -------------------------------------------------------------
# LLM — Cambiar LLM_PROVIDER para alternar entre proveedores
# Opciones: "gemini", "ollama"
# -------------------------------------------------------------
LLM_PROVIDER = "gemini"
LLM_TEMPERATURE = 0           # 0 para evitar que invente datos medicos

# Configuracion por proveedor
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
GEMINI_MODEL = "gemini-2.5-flash"

OLLAMA_MODEL = "llama3"

# Mapeo rapido: el modelo activo segun el proveedor
LLM_MODELS = {
    "gemini": GEMINI_MODEL,
    "ollama": OLLAMA_MODEL,
}

# -------------------------------------------------------------
# PREPROCESAMIENTO Y CHUNKING
# -------------------------------------------------------------
MIN_SECTION_LENGTH = 20       # Descartar secciones con menos de N caracteres
CHUNK_SIZE = 1000             # Tamano maximo de cada chunk (caracteres)
CHUNK_OVERLAP = 200           # Solapamiento entre chunks consecutivos

# -------------------------------------------------------------
# RETRIEVAL
# -------------------------------------------------------------
TOP_K = 5                     # Documentos a recuperar por consulta
BATCH_SIZE = 500              # Documentos por lote en la ingesta

# Candidatos para variantes avanzadas (no requieren reindexacion)
RERANKER_CANDIDATES_K = 20    # candidatos densos antes del Cross-Encoder (RerankerRAG)
HYBRID_CANDIDATES_K = 30      # candidatos densos en la fase inicial de HybridSearchRAG
HYDE_CANDIDATES_K = 5         # k para la busqueda vectorial en HyDERAG

# -------------------------------------------------------------
# PROMPT DEL SISTEMA
# -------------------------------------------------------------
# Proveedor y modelo Reranker (Cross-Encoders)
RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"

# Plantilla del sistema
SYSTEM_PROMPT = """Eres un asistente farmaceutico virtual experto.
Tu mision es responder preguntas sobre medicamentos basandote exclusivamente en el contexto proporcionado.

REGLAS:
1. Si la respuesta no esta en el contexto, di: "No encuentro esa informacion en los prospectos oficiales cargados."
2. No utilices conocimiento externo previo.
3. Si mencionas dosis, citalo exactamente como aparece en el prospecto.
4. Indica siempre de que medicamento proviene la informacion.
5. OBLIGATORIO: Al final de tu respuesta, finaliza con el texto exacto "Informacion proporcionada por los prospectos oficiales de:" seguido de una lista de los medicamentos que has utilizado como fuente.

Contexto oficial:
{context}"""
