"""
rag_variants -- Modulo de variantes del pipeline RAG.

Variantes disponibles:
  - BaselineRAG:      Naive dense RAG (busqueda por similitud coseno en Qdrant, top-k).
  - RerankerRAG:      Dense (top-20) + Cross-Encoder reranking (top-k). 2 fases.
  - SelfQueryRAG:     Extraccion de entidades con LLM + filtro de metadatos Qdrant.
  - HybridSearchRAG:  Dense (top-30) + BM25 lexical con Reciprocal Rank Fusion.
  - HyDERAG:          Hypothetical Document Embeddings (Gao et al., 2022).

Todas las variantes heredan de BaselineRAG y sobrescriben unicamente el metodo
_build_retriever() (o el retriever en __init__ para las variantes que requieren self.llm).
"""

from .base_rag import BaselineRAG
from .reranker_rag import RerankerRAG
from .selfquery_rag import SelfQueryRAG
from .hybrid_rag import HybridSearchRAG
from .hyde_rag import HyDERAG

__all__ = [
    "BaselineRAG",
    "RerankerRAG",
    "SelfQueryRAG",
    "HybridSearchRAG",
    "HyDERAG",
]
