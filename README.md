# Asistente Farmacéutico RAG: Diseño, Implementación y Evaluación de Variantes sobre Prospectos Oficiales de la AEMPS

Este repositorio contiene la implementación y evaluación de un **Asistente Farmacéutico basado en Arquitectura RAG (Retrieval-Augmented Generation)**, desarrollado como **Trabajo de Fin de Grado (TFG)** para el **Grado en Ciencia e Ingeniería de Datos** de la **Universidad de Murcia (FIUM)**.

## 📋 Descripción del Proyecto

El objetivo principal de este proyecto es mitigar las alucinaciones de los Modelos de Lenguaje Grandes (LLMs) en el ámbito médico/farmacéutico mediante el uso de la base de datos oficial del **Centro de Información Online de Medicamentos de la AEMPS (CIMA)** de España. 

El sistema utiliza técnicas avanzadas de recuperación documental para restringir la generación de respuestas por parte de un LLM (Google Gemini) exclusivamente al contenido de los prospectos farmacéuticos oficiales correspondientes, garantizando respuestas fiables y clínicamente correctas.

---

## 🏗️ Arquitectura y Variantes RAG

El proyecto implementa y evalúa de manera comparativa **cinco variantes** de la arquitectura RAG:

1. **Baseline RAG (RAG Base):** Recuperación densa estándar mediante búsqueda vectorial (similitud coseno) sobre embeddings multilingües y paso de contexto directo al LLM.
2. **Hybrid Search RAG (Búsqueda Híbrida):** Fusión de recuperación densa (Qdrant) y recuperación léxica (BM25 en memoria) utilizando el algoritmo **Reciprocal Rank Fusion (RRF)**. Mejora la captura de nombres exactos y términos específicos de dosis.
3. **Reranker RAG (Re-ranking):** Búsqueda densa ampliada a nivel de candidatos ($k=20$) re-ordenada mediante un modelo Cross-Encoder local (`BAAI/bge-reranker-v2-m3`).
4. **Self-Query RAG (Consulta Filtrada):** Utiliza un LLM en el paso de recuperación para extraer el nombre del fármaco de la pregunta y aplicar un filtro estructurado en los metadatos de Qdrant antes de realizar la búsqueda densa.
5. **HyDE RAG (Hypothetical Document Embeddings):** Genera una respuesta hipotética de prospecto mediante el LLM que se utiliza posteriormente como vector de búsqueda, reduciendo la brecha semántica entre preguntas del usuario y textos del prospecto.

---

## 📁 Estructura del Repositorio

La organización del código y los datos sigue una estructura limpia, modular y orientada a objetos:

```text
tfg-rag-farmaceutico/
├── data/                       # Datos de entrada y salida
│   ├── raw/                    # [Ignorado en Git] Dataset original crudo de CIMA (>2GB)
│   ├── processed/              # [Ignorado en Git] Dataset procesado y segmentado (>1GB)
│   └── results/                # Resultados de evaluación en formato JSON y CSV
│       └── evaluacion20/       # Resultados consolidados con las 20 métricas del test set
├── docs/                       # Documentación adicional y cuadernos de análisis
│   ├── pdfs/                   # Documentación oficial de APIs y marcos de evaluación de referencia
│   ├── resumen_proyecto.ipynb  # Cuaderno interactivo con resumen de funcionalidades
│   └── evaluacion_metricas_rag.ipynb # Visualización de métricas y correlaciones
├── src/                        # Código fuente del proyecto
│   ├── config.py               # Configuración centralizada, SYSTEM_PROMPT e hiperparámetros
│   ├── preprocess.py           # Script de limpieza HTML, filtrado de secciones y chunking
│   ├── ingest.py               # Script de generación de embeddings e indexación masiva en Qdrant
│   ├── rag_pipeline.py         # Interfaz de línea de comandos (CLI) interactiva para el usuario
│   ├── evaluate.py             # Evaluación de métricas del retriever (P@k, R@k, MRR, NDCG@k)
│   ├── evaluate_ragas.py       # Evaluación end-to-end de generación con métricas de RAGAS
│   ├── build_testset.py        # Generación asistida de datasets de prueba
│   └── rag_variants/           # Módulo principal con la lógica de las variantes RAG (POO)
│       ├── __init__.py         # Exportación modular de variantes
│       ├── base_rag.py         # Clase base y cadena LCEL general
│       ├── hybrid_rag.py       # Variante HybridSearchRAG
│       ├── hyde_rag.py         # Variante HyDERAG
│       ├── reranker_rag.py     # Variante RerankerRAG
│       └── selfquery_rag.py    # Variante SelfQueryRAG
├── .env.example                # Plantilla para la configuración de credenciales locales
├── .gitignore                  # Reglas de exclusión de archivos
└── requirements.txt            # Dependencias de Python necesarias para el proyecto
```

---

## ⚙️ Requisitos e Instalación

### Requisitos Previos

- **Python 3.12** o superior.
- **Docker** (para el despliegue del contenedor de Qdrant).
- Una **API Key de Google Gemini** (para ejecutar el modelo `gemini-2.5-flash`).

### Instalación Paso a Paso

1. **Clonar el repositorio:**
   ```bash
   git clone https://github.com/tu_usuario/tfg-rag-farmaceutico.git
   cd tfg-rag-farmaceutico
   ```

2. **Crear e inicializar el entorno virtual:**
   ```bash
   python -m venv .venv
   # En Windows:
   .venv\Scripts\activate
   # En Linux/macOS:
   source .venv/bin/activate
   ```

3. **Instalar dependencias:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configurar variables de entorno:**
   Copia el archivo de plantilla `.env.example`, renombralo a `.env` y añade tu clave de API:
   ```bash
   copy .env.example .env
   ```
   Edita `.env` e introduce tu clave:
   ```env
   GEMINI_API_KEY=tu_api_key_de_gemini
   QDRANT_URL=http://localhost:6333
   ```

5. **Iniciar el servidor vectorial Qdrant:**
   El proyecto requiere Qdrant ejecutándose localmente en el puerto `6333`. Puedes iniciarlo con Docker:
   ```bash
   docker run -d -p 6333:6333 -p 6334:6334 -v ${pwd}/qdrant_storage:/qdrant/storage qdrant/qdrant
   ```

---

## 🚀 Uso del Proyecto

### 1. Ingesta y Preparación del Vector DB
Para indexar la base de datos de medicamentos en Qdrant (nota: requiere los archivos de datos correspondientes en `data/`):
```bash
# Limpiar y fragmentar (chunking) los prospectos crudos
python src/preprocess.py

# Generar embeddings e indexar en Qdrant (726.405 chunks)
python src/ingest.py
```

### 2. Ejecutar el Asistente en Modo Interactivo
El archivo `rag_pipeline.py` provee un CLI conversacional que permite realizar preguntas en lenguaje natural utilizando cualquiera de las cinco variantes RAG:
```bash
# Iniciar chat usando la variante híbrida
python src/rag_pipeline.py --variant hybrid

# Hacer una consulta directa a una variante específica
python src/rag_pipeline.py --variant selfquery "¿Cuál es la dosis máxima diaria de ibuprofeno?"
```

---

## 📊 Resultados y Evaluación

El rendimiento de las variantes fue evaluado cuantitativamente con un test set de 20 preguntas farmacéuticas con ground-truth manual.

### 1. Rendimiento del Retriever (Búsqueda de Prospecto Correcto)

El **Modo Nombre** mide si se recupera un fragmento del medicamento correcto. El **Modo Estricto** valida si además coincide la sección del prospecto esperada.

| Variante RAG | P@1 (Nombre) | R@5 (Nombre) | MRR (Nombre) | NDCG@5 (Nombre) | P@1 (Estricto) | NDCG@5 (Estricto) | Latencia media |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Self-Query** | **1.000** | **1.000** | **1.000** | **1.000** | **0.950** | **0.853** | 1.22 s |
| **Reranker** | 0.800 | 0.900 | 0.842 | 0.854 | 0.650 | 0.729 | 30.19 s |
| **Baseline** | 0.700 | 0.900 | 0.725 | 0.788 | 0.550 | 0.663 | **51 ms** |
| **Hybrid Search** | 0.600 | **1.000** | 0.683 | 0.773 | 0.450 | 0.613 | 93 ms |
| **HyDE** | 0.400 | 0.700 | 0.454 | 0.544 | 0.300 | 0.446 | 5.67 s |

### 2. Evaluación de Respuestas End-to-End (LLM: Gemini-2.5-Flash)

Evaluado utilizando el framework **RAGAS** para determinar la fidelidad de la respuesta (ausencia de alucinación), su relevancia y cumplimiento de formato.

| Variante RAG | Faithfulness (Fidelidad) | Answer Relevancy | Citation Compliance |
| :--- | :---: | :---: | :---: |
| **Hybrid Search** | **0.763** | 0.683 | 1.000 |
| **Self-Query** | 0.704 | 0.692 | 1.000 |
| **Baseline** | 0.688 | 0.553 | 1.000 |
| **Reranker** | 0.643 | **0.699** | 1.000 |
| **HyDE** | 0.448 | 0.537 | 0.950 |

*Nota: Para más detalles de las métricas y el código de evaluación, consulte `src/evaluate.py` y `src/evaluate_ragas.py`.*

---

## 🎓 Información Académica

- **Autor:** Pablo Martínez Galindo (p.martinezgalindo@um.es)
- **Tutor Principal:** Rafael Valencia García
- **Cotutor:** Ronghao Pan
- **Institución:** Universidad de Murcia (UMU) - Facultad de Informática (FIUM)
- **Departamento:** Informática y Sistemas
- **Convocatoria:** Mayo 2026
