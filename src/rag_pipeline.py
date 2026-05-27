"""
rag_pipeline.py -- Interfaz de ejecucion para los distintos Pipelines RAG.

Uso:
    python src/rag_pipeline.py                                        # Modo interactivo (Baseline)
    python src/rag_pipeline.py "Que es el Ibuprofeno?"                # Consulta directa (Baseline)
    python src/rag_pipeline.py --variant reranker                     # Modo interactivo (Reranker)
    python src/rag_pipeline.py --variant hybrid "Dosis del Enalapril" # Consulta directa (Hybrid)
"""

import sys
import argparse
from rag_variants.base_rag import BaselineRAG

def modo_interactivo(rag_instance):
    """Modo chat interactivo por terminal."""
    print("=" * 50)
    print("Asistente Farmaceutico RAG")
    print(f"  Variante: {rag_instance.__class__.__name__}")
    print(f"  Provider: {rag_instance.llm_provider} | Modelo: {rag_instance.llm_model}")
    print("  Escribe 'salir' para terminar")
    print("=" * 50)

    while True:
        pregunta = input("\n> Tu pregunta: ").strip()
        if pregunta.lower() in ('salir', 'exit', 'quit', ''):
            break

        print("Buscando en prospectos...\n")
        resultado = rag_instance.query(pregunta)

        print("RESPUESTA:\n%s" % resultado['respuesta'])
        print("\nFuentes (%d):" % len(resultado['documentos_fuente']))
        for i, doc in enumerate(resultado['documentos_fuente'], 1):
            print("   %d. %s -- %s" % (i, doc['nombre'], doc['seccion']))

    rag_instance.close()
    print("\nSesion finalizada.")


if __name__ == "__main__":
    from rag_variants import BaselineRAG, RerankerRAG, SelfQueryRAG, HybridSearchRAG, HyDERAG

    VARIANTES = {
        "baseline":  BaselineRAG,
        "reranker":  RerankerRAG,
        "selfquery": SelfQueryRAG,
        "hybrid":    HybridSearchRAG,
        "hyde":      HyDERAG,
    }

    parser = argparse.ArgumentParser(description="Asistente Farmaceutico RAG")
    parser.add_argument("--variant", choices=list(VARIANTES.keys()), default="baseline",
                        help="Variante RAG a utilizar (default: baseline)")
    parser.add_argument("pregunta", nargs="*",
                        help="Pregunta directa (sin este argumento se entra en modo interactivo)")
    args = parser.parse_args()

    rag = VARIANTES[args.variant]()

    if args.pregunta:
        # Modo consulta directa
        pregunta = " ".join(args.pregunta)
        resultado = rag.query(pregunta)
        print("RESPUESTA:\n%s" % resultado['respuesta'])
        rag.close()
    else:
        modo_interactivo(rag)
