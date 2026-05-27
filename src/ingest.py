"""
ingest.py — Ingesta de prospectos preprocesados en Qdrant (Docker Server).

Entrada:  data/processed/dataset_processed.json
Salida:   Qdrant server (http://localhost:6333)
"""

import json
from tqdm import tqdm
from langchain_qdrant import QdrantVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from qdrant_client import QdrantClient
from config import (
    DATA_CLEAN, QDRANT_URL, COLLECTION_NAME,
    EMBEDDING_MODEL, BATCH_SIZE, MIN_SECTION_LENGTH
)


def crear_documentos(medicamentos: list) -> list[Document]:
    """Transforma el dataset procesado en objetos Document de LangChain."""
    documentos = []

    for med in tqdm(medicamentos, desc="Creando documentos", unit="med"):
        nombre = med.get('nombre', '')
        nregistro = med.get('nregistro', '')
        atc = med.get('atc_completo', '')
        meta_api = med.get('metadatos_api', {})

        for sec in med.get('secciones', []):
            titulo = sec.get('titulo', '')
            chunks = sec.get('chunks', [])

            if not chunks:
                texto = sec.get('contenido_limpio', '')
                if len(texto) >= MIN_SECTION_LENGTH:
                    chunks = [texto]
                else:
                    continue

            for i, chunk in enumerate(chunks):
                if len(chunk) < MIN_SECTION_LENGTH:
                    continue

                documentos.append(Document(
                    page_content=chunk,
                    metadata={
                        "nregistro": nregistro,
                        "nombre": nombre,
                        "atc": atc,
                        "titulo_seccion": titulo,
                        "chunk_index": i,
                        "total_chunks": len(chunks),
                        "receta": meta_api.get('receta'),
                        "conduccion": meta_api.get('conduccion'),
                        "principios": [
                            pa.get('nombre', '') for pa in meta_api.get('principios_activos', [])
                        ],
                        "excipientes": [
                            ex.get('nombre', '') for ex in meta_api.get('excipientes', [])
                        ]
                    }
                ))

    return documentos


def ingestar():
    """Pipeline de ingesta: carga datos -> crea documentos -> vectoriza en Qdrant."""
    # 1. Cargar dataset preprocesado
    print("Cargando dataset desde: %s" % DATA_CLEAN)
    with open(DATA_CLEAN, 'r', encoding='utf-8') as f:
        medicamentos = json.load(f)

    print("Medicamentos cargados: %d" % len(medicamentos))

    # 2. Crear documentos LangChain
    documentos = crear_documentos(medicamentos)
    print("Total documentos (chunks): %d" % len(documentos))

    # Liberar dataset crudo
    del medicamentos

    # 3. Cargar modelo de embeddings
    print("\nCargando modelo: %s" % EMBEDDING_MODEL)
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    # 4. Ingesta en lotes
    print("Ingesta en lotes de %d documentos..." % BATCH_SIZE)
    total_lotes = (len(documentos) + BATCH_SIZE - 1) // BATCH_SIZE

    # Primer lote: crear la coleccion
    primer_lote = documentos[:BATCH_SIZE]
    vector_store = QdrantVectorStore.from_documents(
        documents=primer_lote,
        embedding=embeddings,
        url=QDRANT_URL,
        collection_name=COLLECTION_NAME,
        force_recreate=True
    )
    print("  Lote 1/%d completado (%d docs)" % (total_lotes, len(primer_lote)))

    # Lotes restantes
    if len(documentos) > BATCH_SIZE:
        client = QdrantClient(url=QDRANT_URL)
        vector_store = QdrantVectorStore(
            client=client,
            collection_name=COLLECTION_NAME,
            embedding=embeddings,
        )

        for i in tqdm(range(BATCH_SIZE, len(documentos), BATCH_SIZE),
                      desc="Ingesta", unit="lote",
                      initial=1, total=total_lotes):
            lote = documentos[i:i + BATCH_SIZE]
            vector_store.add_documents(lote)

    # 5. Estadisticas finales
    client = QdrantClient(url=QDRANT_URL)
    info = client.get_collection(COLLECTION_NAME)
    client.close()

    print("\n" + "=" * 50)
    print("INGESTA COMPLETADA")
    print("=" * 50)
    print("  Modelo:       %s" % EMBEDDING_MODEL)
    print("  Coleccion:    %s" % COLLECTION_NAME)
    print("  Vectores:     %d" % info.points_count)
    vec_config = info.config.params.vectors
    if isinstance(vec_config, dict):
        dim = list(vec_config.values())[0].size
    else:
        dim = vec_config.size
    print("  Dimensiones:  %d" % dim)
    print("  Qdrant:       %s" % QDRANT_URL)


if __name__ == "__main__":
    ingestar()
