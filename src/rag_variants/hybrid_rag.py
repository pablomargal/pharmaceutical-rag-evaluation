"""
hybrid_rag.py -- Variante RAG con busqueda hibrida (Dense + BM25 con RRF).

Estrategia:
1. Fase Densa:  Recupera HYBRID_CANDIDATES_K documentos por similitud coseno desde Qdrant.
2. Fase BM25:   Aplica BM25Okapi (rank_bm25) sobre los textos candidatos para obtener
                un ranking lexical independiente del semantico.
3. Fusion RRF:  Combina ambos rankings con Reciprocal Rank Fusion (constante k=60,
                Cormack et al., 2009).
4. Emite los top_k documentos del ranking fusionado al LLM.

Ventaja sobre Baseline: Captura mejor terminos exactos (nombres de farmacos, codigos
de dosis, nombres de moleculas) que los embeddings tienden a suavizar semanticamente.
No requiere reindexacion — BM25 se calcula en memoria sobre los candidatos densos.

Dependencia: rank-bm25>=0.2.2 (añadir a requirements.txt).
"""

import re
from typing import List

from langchain_core.retrievers import BaseRetriever
from langchain_core.documents import Document
from langchain_core.callbacks.manager import CallbackManagerForRetrieverRun
from pydantic import Field

from .base_rag import BaselineRAG
from config import HYBRID_CANDIDATES_K, TOP_K


class HybridRetriever(BaseRetriever):
    """
    Retriever hibrido: busqueda densa Qdrant + BM25 lexical con fusion RRF.

    Fase 1 -- Dense:  Recupera candidates_k documentos por similitud coseno (Qdrant).
    Fase 2 -- BM25:   Ranking lexical sobre los candidatos usando rank_bm25.BM25Okapi.
              La tokenizacion es simplificada (minusculas + regex \\w+) para funcionar
              correctamente con terminologia medica multilingue.
    Fase 3 -- RRF:    Reciprocal Rank Fusion de ambas listas de ranking.
              score(d) = 1/(k_rrf + rank_dense) + 1/(k_rrf + rank_bm25)
    """

    base_retriever: BaseRetriever = Field(description="Retriever denso de candidatos (Qdrant).")
    top_k: int = Field(default=TOP_K, description="Documentos finales a emitir al LLM.")
    rrf_k: int = Field(default=60, description="Constante de suavizado RRF (Cormack et al., 2009).")
    search_kwargs: dict = Field(
        default_factory=lambda: {"k": TOP_K},
        description="Interfaz de compatibilidad con evaluate.py. 'k' controla los docs finales emitidos. "
                    "El numero de candidatos densos lo controla base_retriever (HYBRID_CANDIDATES_K).",
    )

    class Config:
        arbitrary_types_allowed = True

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        """
        Tokenizacion simplificada para terminologia medica multilingue.

        Convierte a minusculas y extrae tokens alfanumericos con regex \\w+,
        lo que preserva numeros de dosis y terminos compuestos por guion bajo.

        Args:
            text: Texto a tokenizar.

        Returns:
            Lista de tokens en minusculas.
        """
        return re.findall(r'\w+', text.lower())

    @staticmethod
    def _doc_key(doc: Document) -> tuple:
        """
        Genera una clave estable para identificar un documento de forma inequivoca.

        Usa nregistro + titulo_seccion + chunk_index del payload, que juntos
        identifican univocamente cada chunk en la coleccion. Mas robusto que id()
        de Python, que dejaria de funcionar si los documentos fuesen copiados.

        Args:
            doc: Documento recuperado de Qdrant con metadata de prospecto.

        Returns:
            Tupla (nregistro, titulo_seccion, chunk_index) como clave de deduplicacion.
        """
        return (
            doc.metadata.get("nregistro"),
            doc.metadata.get("titulo_seccion"),
            doc.metadata.get("chunk_index"),
        )

    def _rrf_fusion(
        self,
        dense_docs: List[Document],
        bm25_docs: List[Document],
    ) -> List[Document]:
        """
        Aplica Reciprocal Rank Fusion sobre dos rankings de documentos.

        Los documentos se identifican mediante _doc_key() (nregistro + seccion +
        chunk_index), garantizando robustez incluso si los objetos Document
        son copiados o reconstruidos entre fases.

        Formula: score(d) = sum_over_rankings( 1 / (k_rrf + rank(d, ranking)) )

        Args:
            dense_docs: Ranking por similitud densa (orden descendente de relevancia).
            bm25_docs:  Ranking por BM25 (orden descendente de relevancia).

        Returns:
            Lista unica fusionada y ordenada por RRF score descendente.
        """
        scores = {}
        key_to_doc = {}

        for ranking in [dense_docs, bm25_docs]:
            for rank, doc in enumerate(ranking, start=1):
                key = self._doc_key(doc)
                scores[key] = scores.get(key, 0.0) + 1.0 / (self.rrf_k + rank)
                key_to_doc[key] = doc

        sorted_keys = sorted(scores.keys(), key=lambda k: scores[k], reverse=True)
        return [key_to_doc[k] for k in sorted_keys]

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> List[Document]:
        """
        Ejecuta la busqueda hibrida Dense + BM25 con RRF y devuelve los top_k mejores.

        Args:
            query: Pregunta del usuario en lenguaje natural.
            run_manager: Gestionador de callbacks de LangChain (inyectado automaticamente).

        Returns:
            Lista de Document fusionada por RRF, limitada a top_k.
        """
        from rank_bm25 import BM25Okapi

        # Fase 1: Recuperacion densa amplia (candidatos para ambos rankings)
        candidatos = self.base_retriever.invoke(query)
        if not candidatos:
            return []

        # Fase 2: Ranking BM25 sobre los textos candidatos
        corpus_tokenizado = [self._tokenize(doc.page_content) for doc in candidatos]
        bm25 = BM25Okapi(corpus_tokenizado)
        query_tokens = self._tokenize(query)
        puntuaciones_bm25 = bm25.get_scores(query_tokens)

        # Reconstruir la lista ordenada por BM25 (indices de mayor a menor puntuacion)
        indices_bm25 = sorted(
            range(len(candidatos)),
            key=lambda i: puntuaciones_bm25[i],
            reverse=True,
        )
        bm25_docs = [candidatos[i] for i in indices_bm25]

        # Fase 3: Fusion RRF
        top_k_efectivo = self.search_kwargs.get("k", self.top_k)
        fusionados = self._rrf_fusion(candidatos, bm25_docs)
        return fusionados[:top_k_efectivo]


class HybridSearchRAG(BaselineRAG):
    """
    RAG Hibrido: Busqueda Densa (Qdrant) + BM25 Lexical con Reciprocal Rank Fusion.

    Hereda toda la logica de generacion de BaselineRAG y sobrescribe _build_retriever
    para utilizar HybridRetriever, que combina similitud semantica con coincidencia
    lexical exacta mediante RRF.

    Especialmente util para consultas sobre nombres de farmacos poco frecuentes,
    codigos ATC, nombres de moleculas o terminos de dosis exactos.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.llm_model = f"{self.llm_model} [Hybrid BM25+RRF]"

    def _build_retriever(self) -> HybridRetriever:
        """
        Construye el retriever hibrido con red amplia de candidatos densos.

        Returns:
            HybridRetriever configurado con HYBRID_CANDIDATES_K candidatos densos
            y constante RRF estandar (k=60).
        """
        retriever_base = self.vector_store.as_retriever(
            search_kwargs={"k": HYBRID_CANDIDATES_K}
        )
        return HybridRetriever(
            base_retriever=retriever_base,
            top_k=self.top_k,
            search_kwargs={"k": self.top_k},
        )
