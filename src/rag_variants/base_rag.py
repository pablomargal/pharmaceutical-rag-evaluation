"""
base_rag.py -- Pipeline RAG base parametrizable (Baseline RAG).

Esta clase sirve como padre evolutivo para todas las variantes de RAG.
Aisla la creacion del retriever en el metodo _build_retriever(), 
permitiendo que las clases hijas lo sobrescriban facilmente (ej: ReRanker, Hybrid).
"""

from langchain_qdrant import QdrantVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from qdrant_client import QdrantClient

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    QDRANT_URL, COLLECTION_NAME, EMBEDDING_MODEL,
    LLM_PROVIDER, LLM_MODELS, LLM_TEMPERATURE,
    TOP_K, SYSTEM_PROMPT
)


def crear_llm(provider=LLM_PROVIDER, temperature=LLM_TEMPERATURE):
    """Crea la instancia del LLM segun el proveedor configurado."""
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        from config import GEMINI_API_KEY, GEMINI_MODEL
        if not GEMINI_API_KEY:
            raise ValueError(
                "GEMINI_API_KEY no configurada."
            )
        return ChatGoogleGenerativeAI(
            model=GEMINI_MODEL,
            google_api_key=GEMINI_API_KEY,
            temperature=temperature,
        )

    elif provider == "ollama":
        from langchain_ollama import ChatOllama
        from config import OLLAMA_MODEL
        return ChatOllama(
            model=OLLAMA_MODEL,
            temperature=temperature,
        )

    else:
        raise ValueError(f"Proveedor LLM no soportado: {provider}")


class BaselineRAG:
    """
    Pipeline RAG base (Naive RAG). 
    Recupera los K documentos mas similares usando Embeddings densos.
    """

    def __init__(self, collection_name=COLLECTION_NAME, embedding_model=EMBEDDING_MODEL, 
                 llm_provider=LLM_PROVIDER, temperature=LLM_TEMPERATURE, top_k=TOP_K):
        
        self.top_k = top_k
        self.llm_provider = llm_provider
        self.llm_model = LLM_MODELS.get(llm_provider, "desconocido")
        self.collection_name = collection_name

        # 1. Embeddings
        print(f"Cargando modelo de embeddings: {embedding_model}")
        self.embeddings = HuggingFaceEmbeddings(model_name=embedding_model)

        # 2. Vector store
        self.client = QdrantClient(url=QDRANT_URL)
        self.vector_store = QdrantVectorStore(
            client=self.client,
            collection_name=self.collection_name,
            embedding=self.embeddings,
        )

        # 3. Retriever (ABSTRAIDO para herencia)
        self.retriever = self._build_retriever()

        # 4. LLM
        print(f"Conectando con LLM: {self.llm_model} ({llm_provider})")
        self.llm = crear_llm(provider=llm_provider, temperature=temperature)

        # 5. Prompt
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", SYSTEM_PROMPT),
            ("human", "{question}"),
        ])

        # 6. Cadena LCEL
        self.chain = (
            {"context": self.retriever | self._format_docs, "question": RunnablePassthrough()}
            | self.prompt
            | self.llm
            | StrOutputParser()
        )

        print(f"Pipeline RAG listo (Variante: {self.__class__.__name__}, model={self.llm_model}, top_k={top_k})\n")

    def _build_retriever(self):
        """Construye y devuelve el retriever. A sobrescribir por clases hijas."""
        return self.vector_store.as_retriever(
            search_kwargs={"k": self.top_k}
        )

    def _rebuild_chain(self):
        """
        Reconstruye la cadena LCEL usando el retriever actual de la instancia.

        Util para subclases que necesitan reemplazar self.retriever despues de
        que el padre haya completado su __init__ (ej: SelfQueryRAG, HyDERAG),
        evitando duplicar la definicion de la cadena.
        """
        return (
            {"context": self.retriever | self._format_docs, "question": RunnablePassthrough()}
            | self.prompt
            | self.llm
            | StrOutputParser()
        )

    @staticmethod
    def _format_docs(docs):
        """Formatea los documentos recuperados con metadata contextual."""
        partes = []
        for d in docs:
            nombre = d.metadata.get('nombre', 'Desconocido')
            seccion = d.metadata.get('titulo_seccion', 'Sin titulo')
            nregistro = d.metadata.get('nregistro', '')
            receta = d.metadata.get('receta')
            conduccion = d.metadata.get('conduccion')

            atributos = []
            if nregistro:
                atributos.append(f"Nº reg.: {nregistro}")
            if receta is not None:
                atributos.append(f"Requiere receta: {'Sí' if receta else 'No'}")
            if conduccion is not None:
                atributos.append(f"Afecta conducción: {'Sí' if conduccion else 'No'}")

            cabecera = f"[{nombre} | {seccion}"
            if atributos:
                cabecera += " | " + " | ".join(atributos)
            cabecera += "]"

            partes.append(f"{cabecera}\n{d.page_content}")
        return "\n\n---\n\n".join(partes)

    def query(self, pregunta):
        """Realiza una consulta al pipeline RAG."""
        # Recuperar documentos
        docs = self.retriever.invoke(pregunta)

        # Generar respuesta
        respuesta = self.chain.invoke(pregunta)

        return {
            "pregunta": pregunta,
            "respuesta": respuesta,
            "llm_provider": self.llm_provider,
            "llm_model": self.llm_model,
            "documentos_fuente": [
                {
                    "nombre": d.metadata.get('nombre'),
                    "seccion": d.metadata.get('titulo_seccion'),
                    "atc": d.metadata.get('atc'),
                    "texto": d.page_content[:200] + "..."
                }
                for d in docs
            ]
        }

    def close(self):
        """Cierra la conexion con Qdrant."""
        self.client.close()
