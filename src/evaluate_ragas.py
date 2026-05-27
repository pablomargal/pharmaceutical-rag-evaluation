"""
evaluate_ragas.py — Evaluación end-to-end del pipeline RAG con RAGAS.

Complementa evaluate.py (que solo evalúa el retriever) con métricas
sobre la calidad de las respuestas generadas:

  - Faithfulness:       ¿La respuesta es fiel al contexto recuperado?
                        LLM descompone la respuesta en claims y verifica
                        cuáles están soportados por el contexto.
                        Rango [0,1]. 1.0 = sin alucinaciones.

  - Answer Relevancy:   ¿La respuesta es relevante a la pregunta?
                        Similitud coseno entre embeddings de pregunta y respuesta.
                        Rango [0,1]. 1.0 = respuesta perfectamente relevante.

  - Citation Compliance: ¿Incluye la coletilla obligatoria del SYSTEM_PROMPT?
                        Métrica custom (no RAGAS). Binaria por pregunta.

Nota sobre context_precision/recall:
  Estas métricas RAGAS requieren una respuesta de referencia (ground_truth)
  por pregunta, que no tenemos anotada. No se incluyen en este script.

Uso:
    python evaluate_ragas.py                           # baseline por defecto
    python evaluate_ragas.py --variant hybrid
    python evaluate_ragas.py --variant selfquery
    python evaluate_ragas.py --variant reranker
"""

import argparse
import json
import os
import sys
import csv
import time
from datetime import datetime

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rag_variants.base_rag import BaselineRAG
from config import BASE_DIR, EMBEDDING_MODEL

# Importar el TEST_SET centralizado desde evaluate.py
from evaluate import TEST_SET


# ─────────────────────────────────────────────────────────
# COMPROBACIÓN DE CITACIÓN (métrica custom farmacéutica)
# ─────────────────────────────────────────────────────────

CITATION_MARKER = "Informacion proporcionada por los prospectos oficiales de:"


def check_citation(respuesta: str) -> bool:
    """Verifica que la respuesta incluye la coletilla obligatoria del SYSTEM_PROMPT."""
    return CITATION_MARKER in respuesta


# ─────────────────────────────────────────────────────────
# EVALUACIÓN PRINCIPAL
# ─────────────────────────────────────────────────────────

def evaluar_ragas(rag_instance=None):
    """
    Ejecuta el pipeline completo (retriever + LLM) sobre el TEST_SET
    y evalúa faithfulness y answer_relevancy con RAGAS.
    """
    if rag_instance is None:
        rag_instance = BaselineRAG()

    print(f"\nEvaluación end-to-end: {rag_instance.__class__.__name__}")
    print(f"Modelo LLM: {rag_instance.llm_model}")
    print(f"Preguntas: {len(TEST_SET)}\n")

    # ── 1. Ejecutar el pipeline completo para cada pregunta ──────────────
    preguntas      = []
    respuestas     = []
    contextos      = []       # list[list[str]] — textos para RAGAS
    contextos_docs = []       # list[list[Document]] — objetos completos para serializar
    citas_ok       = []
    latencias_ms   = []

    for i, caso in enumerate(TEST_SET, 1):
        pregunta = caso["pregunta"]
        print(f"  [{i:02d}/{len(TEST_SET)}] {pregunta[:65]}...")

        # Recuperar documentos
        t0 = time.perf_counter()
        docs = rag_instance.retriever.invoke(pregunta)
        lat = (time.perf_counter() - t0) * 1000
        latencias_ms.append(lat)

        # Generar respuesta con el LLM
        respuesta = rag_instance.chain.invoke(pregunta)

        preguntas.append(pregunta)
        respuestas.append(respuesta)
        contextos.append([d.page_content for d in docs])
        contextos_docs.append(docs)
        citas_ok.append(check_citation(respuesta))

    rag_instance.close()

    # ── 2. Construir Dataset de RAGAS ────────────────────────────────────
    print("\nPreparando dataset RAGAS...")
    from datasets import Dataset

    ragas_dataset = Dataset.from_dict({
        "user_input":         preguntas,
        "response":           respuestas,
        "retrieved_contexts": contextos,
    })

    # ── 3. Configurar LLM y embeddings para RAGAS ────────────────────────
    # Se usan las métricas legacy de RAGAS (ragas.metrics._*) con
    # LangchainLLMWrapper, que son compatibles con evaluate() en RAGAS 0.4.
    # Las métricas de ragas.metrics.collections requieren InstructorLLM y
    # no heredan de la clase base Metric que valida evaluate().
    import warnings
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    from ragas.llms import LangchainLLMWrapper
    from ragas.embeddings import LangchainEmbeddingsWrapper

    ragas_llm = LangchainLLMWrapper(rag_instance.llm)
    ragas_emb = LangchainEmbeddingsWrapper(rag_instance.embeddings)

    # ── 4. Ejecutar métricas RAGAS ───────────────────────────────────────
    from ragas import evaluate
    from ragas.metrics import Faithfulness, AnswerRelevancy

    faithfulness_metric = Faithfulness(llm=ragas_llm)
    answer_relevancy_metric = AnswerRelevancy(llm=ragas_llm, embeddings=ragas_emb)
    answer_relevancy_metric.strictness = 1

    print("Calculando faithfulness y answer_relevancy con RAGAS...")
    print("(Esto realiza llamadas LLM — puede tardar 1-2 minutos)\n")

    resultado_ragas = evaluate(
        dataset=ragas_dataset,
        metrics=[faithfulness_metric, answer_relevancy_metric],
        llm=ragas_llm,
        embeddings=ragas_emb,
        show_progress=True,
        raise_exceptions=False,
    )

    # ── 5. Agregar y mostrar resultados ──────────────────────────────────
    df = resultado_ragas.to_pandas()

    avg_faithfulness      = float(df["faithfulness"].mean())
    avg_answer_relevancy  = float(df["answer_relevancy"].mean())
    citation_rate         = sum(citas_ok) / len(citas_ok)
    avg_latencia          = sum(latencias_ms) / len(latencias_ms)

    print("\n" + "=" * 60)
    print(f"RESULTADOS RAGAS — {rag_instance.__class__.__name__}")
    print("=" * 60)
    print(f"  Faithfulness:         {avg_faithfulness:.3f}  (fidelidad al contexto, sin alucinaciones)")
    print(f"  Answer Relevancy:     {avg_answer_relevancy:.3f}  (relevancia de la respuesta)")
    print(f"  Citation Compliance:  {citation_rate:.3f}  (coletilla obligatoria presente)")
    print(f"  Latencia media LLM:   {avg_latencia:.0f} ms")

    # ── 6. Guardar resultados ─────────────────────────────────────────────
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = os.path.join(BASE_DIR, "data", "results")
    os.makedirs(results_dir, exist_ok=True)

    _CLASS_SLUG = {
        "BaselineRAG": "baseline", "RerankerRAG": "reranker",
        "SelfQueryRAG": "selfquery", "HybridSearchRAG": "hybrid", "HyDERAG": "hyde",
    }
    variant_slug = _CLASS_SLUG.get(rag_instance.__class__.__name__,
                                   rag_instance.__class__.__name__.lower())

    # CSV detallado (una fila por pregunta)
    df["citation_ok"]  = citas_ok
    df["latencia_ms"]  = [round(l, 1) for l in latencias_ms]
    csv_path = os.path.join(results_dir, f"ragas_{variant_slug}.csv")
    df.to_csv(csv_path, index=False, encoding="utf-8")

    # JSON resumen
    json_path = os.path.join(results_dir, f"ragas_{variant_slug}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "timestamp":           timestamp,
                "variante":            rag_instance.__class__.__name__,
                "modelo_embedding":    EMBEDDING_MODEL,
                "test_set_size":       len(TEST_SET),
                "faithfulness":        round(avg_faithfulness, 4),
                "answer_relevancy":    round(avg_answer_relevancy, 4),
                "citation_compliance": round(citation_rate, 4),
                "latencia_media_ms":   round(avg_latencia, 1),
                "detalle": [
                    {
                        "pregunta":               preguntas[i],
                        "faithfulness":           round(float(df["faithfulness"][i]), 4),
                        "answer_relevancy":       round(float(df["answer_relevancy"][i]), 4),
                        "citation_ok":            citas_ok[i],
                        "latencia_ms":            round(latencias_ms[i], 1),
                        "respuesta":              respuestas[i],
                        "documentos_recuperados": [
                            {
                                "nregistro":      d.metadata.get("nregistro", ""),
                                "nombre":         d.metadata.get("nombre", ""),
                                "titulo_seccion": d.metadata.get("titulo_seccion", ""),
                                "atc":            d.metadata.get("atc", ""),
                                "chunk_index":    d.metadata.get("chunk_index", ""),
                                "contenido":      d.page_content,
                            }
                            for d in contextos_docs[i]
                        ],
                    }
                    for i in range(len(preguntas))
                ],
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print(f"\nResultados guardados en:")
    print(f"   CSV:  {csv_path}")
    print(f"   JSON: {json_path}")

    return {
        "faithfulness":        avg_faithfulness,
        "answer_relevancy":    avg_answer_relevancy,
        "citation_compliance": citation_rate,
    }


if __name__ == "__main__":
    from rag_variants import BaselineRAG, RerankerRAG, SelfQueryRAG, HybridSearchRAG, HyDERAG

    VARIANTES = {
        "baseline":  BaselineRAG,
        "reranker":  RerankerRAG,
        "selfquery": SelfQueryRAG,
        "hybrid":    HybridSearchRAG,
        "hyde":      HyDERAG,
    }

    parser = argparse.ArgumentParser(description="Evaluación end-to-end RAG con RAGAS")
    parser.add_argument(
        "--variant",
        choices=list(VARIANTES.keys()),
        default="baseline",
        help="Variante RAG a evaluar (default: baseline)",
    )
    args = parser.parse_args()

    rag_instance = VARIANTES[args.variant]()
    evaluar_ragas(rag_instance=rag_instance)
