"""
hyde_rag.py -- Variante RAG con Hypothetical Document Embeddings (HyDE).

Estrategia (Gao et al., 2022 — "Precise Zero-Shot Dense Retrieval without Relevance Labels"):
1. El LLM genera una respuesta hipotetica a la pregunta sin acceso al corpus real.
2. Se embebe el texto hipotetico (en lugar de la pregunta original).
3. El vector hipotetico se usa como query de busqueda en Qdrant.
4. Los chunks reales recuperados se pasan al LLM junto con la pregunta original.

Ventaja sobre Baseline: Cierra la brecha entre el espacio de embedding de preguntas
(cortas, interrogativas) y el espacio de embedding del corpus (fragmentos de prospecto,
descriptivos). Un fragmento hipotetico de prospecto es semanticamente mas similar a
los chunks reales que la pregunta original.

Nota sobre inicializacion: mismo patron que SelfQueryRAG — el retriever se reconstruye
al final del __init__ una vez self.llm y self.embeddings estan disponibles.
"""

from typing import List

from langchain_core.retrievers import BaseRetriever
from langchain_core.documents import Document
from langchain_core.callbacks.manager import CallbackManagerForRetrieverRun
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from pydantic import Field

from .base_rag import BaselineRAG
from config import HYDE_CANDIDATES_K, TOP_K


# Prompt para la generacion de la hipotesis de respuesta farmaceutica
HYDE_GENERATION_PROMPT = PromptTemplate.from_template(
    """Eres un experto farmaceutico. Escribe un fragmento breve de prospecto de medicamento
que responderia directamente a la siguiente pregunta. Usa terminologia medica precisa
y estilo formal de prospecto oficial. El fragmento debe tener entre 2 y 4 oraciones.

Pregunta: {pregunta}
Fragmento hipotetico de prospecto:"""
)


class HyDERetriever(BaseRetriever):
    """
    Retriever basado en Hypothetical Document Embeddings (HyDE).

    Genera una respuesta hipotetica de prospecto con el LLM, embebe ese texto,
    y usa el vector resultante como query de busqueda en Qdrant en lugar del
    vector de la pregunta original.
    """

    vector_store: object = Field(description="QdrantVectorStore para busqueda vectorial.")
    llm: object = Field(description="LLM para generar la hipotesis de respuesta.")
    top_k: int = Field(default=TOP_K, description="Documentos finales a devolver.")
    search_kwargs: dict = Field(
        default_factory=lambda: {"k": HYDE_CANDIDATES_K},
        description="Interfaz de compatibilidad con evaluate.py. 'k' controla el top_k final.",
    )

    class Config:
        arbitrary_types_allowed = True

    def _generate_hypothesis(self, query: str) -> str:
        """
        Genera un fragmento hipotetico de prospecto usando el LLM.

        El fragmento hipotetico actua como puente semantico entre la pregunta
        (espacio de embedding de consultas) y los chunks reales del corpus
        (espacio de embedding de respuestas de prospecto).

        Args:
            query: Pregunta del usuario en lenguaje natural.

        Returns:
            Texto hipotetico de prospecto que responderia a la pregunta.
        """
        chain = HYDE_GENERATION_PROMPT | self.llm | StrOutputParser()
        hipotesis = chain.invoke({"pregunta": query})
        print(f"[HyDE] Hipotesis generada: {hipotesis[:120]}...")
        return hipotesis

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> List[Document]:
        """
        Genera hipotesis, la embebe y busca en Qdrant con el vector hipotetico.

        La busqueda se realiza con el texto hipotetico (no con la query original),
        aprovechando que los embeddings de texto de prospecto son semanticamente
        mas cercanos a otros fragmentos de prospecto que los embeddings de preguntas.

        Args:
            query: Pregunta del usuario en lenguaje natural.
            run_manager: Gestionador de callbacks de LangChain (inyectado automaticamente).

        Returns:
            Lista de Document reales recuperados usando el vector hipotetico.
        """
        k = self.search_kwargs.get("k", self.top_k)
        hipotesis = self._generate_hypothesis(query)

        # similarity_search embebe el texto hipotetico internamente con el mismo
        # modelo de embeddings configurado en el vector_store (MiniLM multilingue)
        return self.vector_store.similarity_search(hipotesis, k=k)


class HyDERAG(BaselineRAG):
    """
    RAG con Hypothetical Document Embeddings (HyDE).

    Hereda la logica de generacion de BaselineRAG. Sobrescribe el retriever para
    utilizar HyDERetriever, que transforma la query en un fragmento hipotetico de
    prospecto antes de la busqueda vectorial.

    Nota: Cada consulta realiza dos llamadas al LLM — una para la generacion de la
    hipotesis (HyDERetriever) y otra para la respuesta final (cadena LCEL heredada).
    Esto implica mayor latencia y consumo de tokens respecto al Baseline.
    """

    def __init__(self, *args, **kwargs):
        # 1. Init del padre: genera un retriever baseline temporal (sin LLM)
        super().__init__(*args, **kwargs)

        # 2. Ahora self.llm ya existe — construir el retriever real
        self.retriever = self._build_hyde_retriever()

        # 3. Reconstruir cadena LCEL con el retriever correcto (via metodo del padre)
        self.chain = self._rebuild_chain()

        self.llm_model = f"{self.llm_model} [HyDE]"

    def _build_retriever(self):
        """
        Retriever baseline temporal usado durante la inicializacion del padre.

        BaselineRAG.__init__ llama a este metodo antes de que self.llm exista.
        Sera sustituido por _build_hyde_retriever() al final del __init__.
        """
        return self.vector_store.as_retriever(search_kwargs={"k": self.top_k})

    def _build_hyde_retriever(self) -> HyDERetriever:
        """
        Construye el HyDERetriever real (requiere self.llm disponible).

        Returns:
            HyDERetriever configurado con el vector store y el LLM de la instancia.
        """
        return HyDERetriever(
            vector_store=self.vector_store,
            llm=self.llm,
            top_k=self.top_k,
            search_kwargs={"k": self.top_k},
        )
