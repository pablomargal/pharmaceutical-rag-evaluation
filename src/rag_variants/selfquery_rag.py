"""
selfquery_rag.py -- Variante RAG con filtrado previo por metadatos (Self-Querying).

Estrategia:
1. El LLM analiza la pregunta y extrae el nombre del medicamento mencionado (si existe).
2. Se construye un filtro Qdrant sobre el campo 'nombre' con ese valor extraido.
3. La busqueda vectorial densa se realiza solo sobre los chunks del medicamento filtrado.
4. Si no se detecta ningun medicamento, se hace fallback a busqueda densa global.

Ventaja sobre Baseline: Elimina ruido de medicamentos irrelevantes cuando la pregunta
menciona un farmaco concreto, concentrando el contexto del LLM en la fuente correcta.
"""

import json
from typing import List, Optional

from langchain_core.retrievers import BaseRetriever
from langchain_core.documents import Document
from langchain_core.callbacks.manager import CallbackManagerForRetrieverRun
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from qdrant_client.http.models import Filter, FieldCondition, MatchText
from pydantic import Field

from .base_rag import BaselineRAG
from config import TOP_K


# Prompt para extraccion de entidades farmaceuticas en formato JSON
EXTRACTION_PROMPT = PromptTemplate.from_template(
    """Eres un extractor de entidades farmaceuticas. Analiza la siguiente pregunta y extrae
el nombre del medicamento mencionado.

Responde UNICAMENTE con un objeto JSON valido con este formato exacto:
{{"nombre_medicamento": "<nombre del farmaco o null si no se menciona ninguno>"}}

No incluyas texto adicional fuera del JSON. Si no se menciona un medicamento concreto,
devuelve null en el campo nombre_medicamento.

Pregunta: {pregunta}
Respuesta JSON:"""
)


class SelfQueryRetriever(BaseRetriever):
    """
    Retriever con filtrado previo por metadatos via extraccion de entidades con LLM.

    Fase 1 -- Extraccion: El LLM analiza la pregunta y devuelve el nombre del
              medicamento mencionado en formato JSON estructurado (temperatura=0
              para maxima determinicidad).
    Fase 2 -- Filtrado: Se construye un Filter de Qdrant sobre el campo 'nombre'
              del payload usando MatchText (coincidencia lexica parcial).
    Fase 3 -- Busqueda: Similitud coseno densa sobre el subconjunto filtrado.
    Fallback: Si no se extrae ningun medicamento o el filtro no produce resultados,
              se aplica busqueda densa global sin restricciones.
    """

    vector_store: object = Field(description="QdrantVectorStore para busqueda vectorial.")
    llm: object = Field(description="LLM para extraccion de entidades farmaceuticas.")
    top_k: int = Field(default=TOP_K, description="Documentos finales a devolver.")
    search_kwargs: dict = Field(
        default_factory=lambda: {"k": TOP_K},
        description="Interfaz de compatibilidad con evaluate.py. 'k' controla el top_k final.",
    )

    class Config:
        arbitrary_types_allowed = True

    def _extract_nombre_medicamento(self, query: str) -> Optional[str]:
        """
        Invoca el LLM para extraer el nombre del medicamento de la query.

        Args:
            query: Pregunta del usuario en lenguaje natural.

        Returns:
            Nombre del medicamento extraido, o None si no se detecto ninguno.
        """
        chain = EXTRACTION_PROMPT | self.llm | StrOutputParser()
        raw = chain.invoke({"pregunta": query})
        try:
            # Limpiar posibles bloques de codigo markdown que el LLM pueda añadir
            texto = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
            data = json.loads(texto)
            nombre = data.get("nombre_medicamento")
            if nombre and str(nombre).lower() not in ("null", "none", ""):
                return str(nombre)
        except (json.JSONDecodeError, AttributeError, TypeError):
            pass
        return None

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> List[Document]:
        """
        Ejecuta extraccion de metadatos + busqueda filtrada con fallback a densa global.

        Args:
            query: Pregunta del usuario en lenguaje natural.
            run_manager: Gestionador de callbacks de LangChain (inyectado automaticamente).

        Returns:
            Lista de Document filtrados por medicamento (si se detecto) y ordenados
            por similitud coseno. Fallback a busqueda densa global si no hay filtro.
        """
        k = self.search_kwargs.get("k", self.top_k)
        nombre = self._extract_nombre_medicamento(query)

        if nombre:
            print(f"[SelfQuery] Medicamento detectado: '{nombre}' — aplicando filtro de metadatos.")
            qdrant_filter = Filter(
                must=[FieldCondition(key="metadata.nombre", match=MatchText(text=nombre))]
            )
            docs = self.vector_store.similarity_search(query, k=k, filter=qdrant_filter)

            # Fallback si el filtro no produce resultados (nombre mal extraido o no indexado)
            if not docs:
                print(f"[SelfQuery] Filtro sin resultados para '{nombre}' — usando busqueda densa global.")
                docs = self.vector_store.similarity_search(query, k=k)
        else:
            print("[SelfQuery] No se detecto medicamento — usando busqueda densa global.")
            docs = self.vector_store.similarity_search(query, k=k)

        return docs


class SelfQueryRAG(BaselineRAG):
    """
    RAG con filtrado previo por metadatos (Self-Querying RAG).

    Hereda toda la logica de generacion de BaselineRAG y sustituye el retriever
    por SelfQueryRetriever, que aplica un filtro de metadatos sobre el nombre del
    medicamento antes de la busqueda vectorial densa.

    Nota sobre inicializacion: BaselineRAG.__init__ invoca _build_retriever() antes
    de que self.llm exista. Para resolver este orden, SelfQueryRAG sobrescribe __init__
    para reconstruir el retriever (y la cadena LCEL) una vez self.llm esta disponible.
    """

    def __init__(self, *args, **kwargs):
        # 1. Init del padre: genera un retriever baseline temporal (sin LLM)
        super().__init__(*args, **kwargs)

        # 2. Ahora self.llm ya existe — construir el retriever real
        self.retriever = self._build_selfquery_retriever()

        # 3. Reconstruir cadena LCEL con el retriever correcto (via metodo del padre)
        self.chain = self._rebuild_chain()

        self.llm_model = f"{self.llm_model} [SelfQuery]"

    def _build_retriever(self):
        """
        Retriever baseline temporal usado durante la inicializacion del padre.

        BaselineRAG.__init__ llama a este metodo antes de que self.llm exista,
        por lo que se devuelve el retriever denso estandar. Sera sustituido por
        _build_selfquery_retriever() al final del __init__ de esta clase.
        """
        return self.vector_store.as_retriever(search_kwargs={"k": self.top_k})

    def _build_selfquery_retriever(self) -> SelfQueryRetriever:
        """
        Construye el SelfQueryRetriever real (requiere self.llm disponible).

        Returns:
            SelfQueryRetriever configurado con el vector store y el LLM de la instancia.
        """
        return SelfQueryRetriever(
            vector_store=self.vector_store,
            llm=self.llm,
            top_k=self.top_k,
            search_kwargs={"k": self.top_k},
        )
