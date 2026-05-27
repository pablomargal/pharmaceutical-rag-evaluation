"""
reranker_rag.py -- Variante RAG con Re-Ranking empirico.

Estrategia (2 fases):
1. Recupera 20 documentos mediante similitud densa (Qdrant).
2. Pasa los 20 documentos por un Cross-Encoder (Reranker) que puntua
   semantica cruzada entre [Pregunta + Documento].
3. Emite solo los top_k documentos con mayor puntuacion real al LLM.

Nota de implementacion:
  Las clases ContextualCompressionRetriever y CrossEncoderReranker no estan
  disponibles en langchain-community==0.4.1. Se implementa un retriever custom
  (CrossEncoderRetriever) que hereda de BaseRetriever y gestiona las dos fases
  de forma explicita, sin dependencias adicionales de LangChain.
"""

from typing import List

from langchain_core.retrievers import BaseRetriever
from langchain_core.documents import Document
from langchain_core.callbacks.manager import CallbackManagerForRetrieverRun
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from pydantic import Field

from .base_rag import BaselineRAG
from config import RERANKER_MODEL, RERANKER_CANDIDATES_K


class CrossEncoderRetriever(BaseRetriever):
    """
    Retriever de dos fases: busqueda densa amplia + reranking con Cross-Encoder.

    Fase 1 -- Candidatos: Recupera `candidates_k` documentos por similitud coseno
              desde Qdrant (red amplia para maximizar el recall).
    Fase 2 -- Reranking: Un Cross-Encoder puntua cada par (query, doc) de forma
              independiente y devuelve unicamente los `top_k` mejores.

    Nota: El campo `search_kwargs` expone la interfaz estandar que usa evaluate.py
    para ajustar dinamicamente el numero de documentos finales devueltos.
    """

    base_retriever: BaseRetriever = Field(description="Retriever denso de candidatos (Qdrant).")
    cross_encoder: HuggingFaceCrossEncoder = Field(description="Modelo Cross-Encoder para reranking.")
    top_k: int = Field(default=5, description="Documentos finales a emitir al LLM.")
    search_kwargs: dict = Field(
        default_factory=lambda: {"k": 5},
        description="Interfaz de compatibilidad con evaluate.py. 'k' controla el top_k final.",
    )

    class Config:
        arbitrary_types_allowed = True

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> List[Document]:
        """
        Ejecuta el pipeline de dos fases y devuelve los top_k documentos rerankeados.

        Args:
            query: Pregunta del usuario en lenguaje natural.
            run_manager: Gestionador de callbacks de LangChain (inyectado automaticamente).

        Returns:
            Lista de Document ordenada por relevancia semanctica cruzada, limitada a top_k.
        """
        # -- Fase 1: Recuperacion densa amplia --
        candidatos = self.base_retriever.invoke(query)

        if not candidatos:
            return []

        # -- Fase 2: Reranking con Cross-Encoder --
        # El Cross-Encoder evalua la relevancia semantica cruzada de cada par
        # (query, contenido del documento) de forma independiente.
        pares = [[query, doc.page_content] for doc in candidatos]
        puntuaciones = self.cross_encoder.score(pares)

        # Ordenar por puntuacion descendente y conservar solo los top_k
        # Se usa search_kwargs["k"] para que evaluate.py pueda ajustar k dinamicamente.
        top_k_efectivo = self.search_kwargs.get("k", self.top_k)
        docs_puntuados = sorted(
            zip(candidatos, puntuaciones),
            key=lambda par: par[1],
            reverse=True,
        )

        return [doc for doc, _ in docs_puntuados[: top_k_efectivo]]


class RerankerRAG(BaselineRAG):
    """
    RAG Avanzado con 2 Fases: Recuperacion Densa + Cross-Encoder Reranking.

    Hereda toda la logica de generacion de BaselineRAG y sobrescribe unicamente
    el metodo _build_retriever para sustituir el retriever simple por
    CrossEncoderRetriever.
    """

    # Numero de candidatos densos antes del Cross-Encoder (configurable en config.py)
    CANDIDATES_K: int = RERANKER_CANDIDATES_K

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Etiqueta descriptiva para logs y reportes de evaluacion
        self.llm_model = f"{self.llm_model} + {RERANKER_MODEL.split('/')[-1]}"

    def _build_retriever(self) -> CrossEncoderRetriever:
        """
        Construye el retriever de dos fases.

        Returns:
            CrossEncoderRetriever configurado con el retriever base de Qdrant
            y el modelo Cross-Encoder especificado en config.RERANKER_MODEL.
        """
        # Fase 1: Retriever base con red amplia de candidatos
        retriever_base = self.vector_store.as_retriever(
            search_kwargs={"k": self.CANDIDATES_K}
        )

        # Fase 2: Carga del modelo Cross-Encoder desde HuggingFace (ejecucion en CPU)
        print(f"Cargando modelo Reranker (Cross-Encoder): {RERANKER_MODEL}")
        modelo_juez = HuggingFaceCrossEncoder(model_name=RERANKER_MODEL)

        return CrossEncoderRetriever(
            base_retriever=retriever_base,
            cross_encoder=modelo_juez,
            top_k=self.top_k,
        )
