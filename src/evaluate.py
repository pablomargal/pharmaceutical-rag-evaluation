"""
evaluate.py — Evaluación del retriever con métricas estándar de IR.

Métricas implementadas:
  - Precision@k:  Proporción de docs recuperados que son relevantes
  - Recall@k:     Proporción de docs relevantes que fueron recuperados
  - MRR:          Reciprocal Rank del primer documento relevante
  - NDCG@k:       Normalized Discounted Cumulative Gain (relevancia gradada)
  - Latencia:     Tiempo de recuperación por consulta (ms)

Modos de relevancia:
  - 'nombre':   Principio activo correcto (cualquier sección)
  - 'seccion':  nregistro exacto correcto (cualquier sección)
  - 'estricto': Principio activo correcto + tipo de sección correcto
                Usa el campo 'seccion_tipo' del TEST_SET como keyword de sección.

Uso:
    python evaluate.py                          # Evalúa baseline
    python evaluate.py --variant hybrid --k 1 3 5
    python evaluate.py --variant reranker --k 1 3 5
"""

import argparse
import json
import math
import os
import sys
import csv
import time
from datetime import datetime

# Añadir el raíz del proyecto para importar módulos correctamente
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rag_variants.base_rag import BaselineRAG
from config import TOP_K, BASE_DIR, EMBEDDING_MODEL

# -------------------------------------------------------------
# CONJUNTO DE TEST (GROUND TRUTH)
# -------------------------------------------------------------
# Cada entrada: pregunta + nregistros de medicamentos relevantes esperados
# Estos deben coincidir con medicamentos reales del dataset

TEST_SET = [
    # ────────────────────────────────────────────────────────────
    # POSIBLES EFECTOS ADVERSOS (20)
    # ────────────────────────────────────────────────────────────
    {
        "pregunta":         "¿Qué efectos adversos puede producir el ibuprofeno?",
        "nregistro":        "70039",
        "nombre_esperado":  "IBUPROFENO CINFA 600 mg COMPRIMIDOS RECUBIERTOS CON PELICULA EFG",
        "seccion_esperada": "Posibles efectos adversos",
        "seccion_tipo":     "Posibles efectos adversos",
    },
    {
        "pregunta":         "¿El lorazepam puede causar somnolencia y dependencia?",
        "nregistro":        "68477",
        "nombre_esperado":  "LORAZEPAM CINFA 1 mg COMPRIMIDOS EFG",
        "seccion_esperada": "Posibles efectos adversos",
        "seccion_tipo":     "Posibles efectos adversos",
    },
    {
        "pregunta":         "¿Cuáles son los efectos secundarios de la fluoxetina?",
        "nregistro":        "62426",
        "nombre_esperado":  "FLUOXETINA NORMON 20 mg CAPSULAS DURAS EFG",
        "seccion_esperada": "Posibles efectos adversos",
        "seccion_tipo":     "Posibles efectos adversos",
    },
    {
        "pregunta":         "¿Qué reacciones adversas puede provocar la azitromicina?",
        "nregistro":        "65600",
        "nombre_esperado":  "AZITROMICINA CINFA 500 mg COMPRIMIDOS RECUBIERTOS CON PELICULA EFG",
        "seccion_esperada": "Posibles efectos adversos",
        "seccion_tipo":     "Posibles efectos adversos",
    },
    {
        "pregunta":         "¿Qué efectos secundarios tiene el paracetamol?",
        "nregistro":        "70310",
        "nombre_esperado":  "PARACETAMOL CINFA 1 g COMPRIMIDOS EFG",
        "seccion_esperada": "Posibles efectos adversos",
        "seccion_tipo":     "Posibles efectos adversos",
    },
    {
        "pregunta":         "¿El omeprazol puede causar dolor de cabeza?",
        "nregistro":        "82921",
        "nombre_esperado":  "ESOMEPRAZOL CINFA 20 MG CAPSULAS DURAS GASTRORRESISTENTES EFG",
        "seccion_esperada": "Posibles efectos adversos",
        "seccion_tipo":     "Posibles efectos adversos",
    },
    {
        "pregunta":         "¿Qué reacciones adversas puede provocar el TRAMADOL CINFA 50 mg cápsulas duras EFG?",
        "nregistro":        "63440",
        "nombre_esperado":  "TRAMADOL CINFA 50 mg CAPSULAS DURAS EFG",
        "seccion_esperada": "Posibles efectos adversos",
        "seccion_tipo":     "Posibles efectos adversos",
    },
    {
        "pregunta":         "¿Cuáles son los efectos adversos del alprazolam?",
        "nregistro":        "64214",
        "nombre_esperado":  "ALPRAZOLAM CINFA 0,25 mg COMPRIMIDOS EFG",
        "seccion_esperada": "Posibles efectos adversos",
        "seccion_tipo":     "Posibles efectos adversos",
    },
    {
        "pregunta":         "¿Qué efectos secundarios puede producir la metformina?",
        "nregistro":        "83865",
        "nombre_esperado":  "METFORMINA NORMON 850 MG COMPRIMIDOS RECUBIERTOS CON PELICULA EFG",
        "seccion_esperada": "Posibles efectos adversos",
        "seccion_tipo":     "Posibles efectos adversos",
    },
    {
        "pregunta":         "¿El enalapril puede causar tos seca?",
        "nregistro":        "73300",
        "nombre_esperado":  "ENALAPRIL CINFA 10 mg COMPRIMIDOS",
        "seccion_esperada": "Posibles efectos adversos",
        "seccion_tipo":     "Posibles efectos adversos",
    },
    {
        "pregunta":         "¿Qué efectos adversos tiene la atorvastatina?",
        "nregistro":        "69534",
        "nombre_esperado":  "ATORVASTATINA CINFA 10 mg COMPRIMIDOS RECUBIERTOS CON PELICULA EFG",
        "seccion_esperada": "Posibles efectos adversos",
        "seccion_tipo":     "Posibles efectos adversos",
    },
    {
        "pregunta":         "¿Puede el diazepam producir confusión mental?",
        "nregistro":        "80698",
        "nombre_esperado":  "DIAZEPAM CINFA 5 MG COMPRIMIDOS EFG",
        "seccion_esperada": "Posibles efectos adversos",
        "seccion_tipo":     "Posibles efectos adversos",
    },
    {
        "pregunta":         "¿Qué efectos secundarios tiene la amoxicilina?",
        "nregistro":        "62880",
        "nombre_esperado":  "AMOXICILINA CINFA 1000 MG COMPRIMIDOS EFG",
        "seccion_esperada": "Posibles efectos adversos",
        "seccion_tipo":     "Posibles efectos adversos",
    },
    {
        "pregunta":         "¿Qué reacciones adversas produce el ciprofloxacino?",
        "nregistro":        "62765",
        "nombre_esperado":  "CIPROFLOXACINO CINFA 500 MG COMPRIMIDOS RECUBIERTOS EFG",
        "seccion_esperada": "Posibles efectos adversos",
        "seccion_tipo":     "Posibles efectos adversos",
    },
    {
        "pregunta":         "¿Cuáles son los efectos adversos del amlodipino?",
        "nregistro":        "65460",
        "nombre_esperado":  "AMLODIPINO CINFA 5 mg COMPRIMIDOS EFG",
        "seccion_esperada": "Posibles efectos adversos",
        "seccion_tipo":     "Posibles efectos adversos",
    },
    {
        "pregunta":         "¿La sertralina puede producir insomnio?",
        "nregistro":        "66057",
        "nombre_esperado":  "SERTRALINA CINFA 50 mg COMPRIMIDOS RECUBIERTOS CON PELICULA EFG",
        "seccion_esperada": "Posibles efectos adversos",
        "seccion_tipo":     "Posibles efectos adversos",
    },
    {
        "pregunta":         "¿Qué efectos secundarios tiene el lisinopril?",
        "nregistro":        "64563",
        "nombre_esperado":  "LISINOPRIL CINFA 5 mg COMPRIMIDOS EFG",
        "seccion_esperada": "Posibles efectos adversos",
        "seccion_tipo":     "Posibles efectos adversos",
    },
    {
        "pregunta":         "¿Puede el captopril causar mareos?",
        "nregistro":        "62304",
        "nombre_esperado":  "CAPTOPRIL CINFA 25 mg COMPRIMIDOS EFG",
        "seccion_esperada": "Posibles efectos adversos",
        "seccion_tipo":     "Posibles efectos adversos",
    },
    {
        "pregunta":         "¿Qué reacciones adversas produce el metronidazol?",
        "nregistro":        "62223",
        "nombre_esperado":  "METRONIDAZOL NORMON 250 mg COMPRIMIDOS EFG",
        "seccion_esperada": "Posibles efectos adversos",
        "seccion_tipo":     "Posibles efectos adversos",
    },
    {
        "pregunta":         "¿Puede el ATORVASTATINA NORMON 20 mg comprimidos recubiertos EFG provocar dolor muscular?",
        "nregistro":        "69864",
        "nombre_esperado":  "ATORVASTATINA NORMON 20 mg COMPRIMIDOS RECUBIERTOS CON PELICULA EFG",
        "seccion_esperada": "Posibles efectos adversos",
        "seccion_tipo":     "Posibles efectos adversos",
    },
    # ────────────────────────────────────────────────────────────
    # QUÉ NECESITA SABER (25)
    # ────────────────────────────────────────────────────────────
    {
        "pregunta":         "¿Se puede tomar enalapril durante el embarazo?",
        "nregistro":        "73300",
        "nombre_esperado":  "ENALAPRIL CINFA 10 mg COMPRIMIDOS",
        "seccion_esperada": "Qué necesita saber antes de empezar a tomar enalapril cinfa",
        "seccion_tipo":     "Qué necesita saber",
    },
    {
        "pregunta":         "¿El tramadol tiene interacciones con antidepresivos?",
        "nregistro":        "63440",
        "nombre_esperado":  "TRAMADOL CINFA 50 mg CAPSULAS DURAS EFG",
        "seccion_esperada": "Qué necesita saber antes de empezar a tomar tramadol cinfa",
        "seccion_tipo":     "Qué necesita saber",
    },
    {
        "pregunta":         "¿Está contraindicado el ALPRAZOLAM CINFA 0,25 mg comprimidos EFG en pacientes con miastenia gravis?",
        "nregistro":        "64214",
        "nombre_esperado":  "ALPRAZOLAM CINFA 0,25 mg COMPRIMIDOS EFG",
        "seccion_esperada": "Qué necesita saber antes de empezar a tomar alprazolam cinfa",
        "seccion_tipo":     "Qué necesita saber",
    },
    {
        "pregunta":         "¿Con qué medicamentos interactúa la atorvastatina?",
        "nregistro":        "69534",
        "nombre_esperado":  "ATORVASTATINA CINFA 10 mg COMPRIMIDOS RECUBIERTOS CON PELICULA EFG",
        "seccion_esperada": "Qué necesita saber antes de empezar a tomar atorvastatina cinfa",
        "seccion_tipo":     "Qué necesita saber",
    },
    {
        "pregunta":         "¿Puede tomarse ibuprofeno si se tiene insuficiencia renal?",
        "nregistro":        "70039",
        "nombre_esperado":  "IBUPROFENO CINFA 600 mg COMPRIMIDOS RECUBIERTOS CON PELICULA EFG",
        "seccion_esperada": "Qué necesita saber antes de empezar a tomar Ibuprofeno cinfa",
        "seccion_tipo":     "Qué necesita saber",
    },
    {
        "pregunta":         "¿El DIAZEPAM CINFA 5 MG comprimidos EFG está contraindicado en pacientes con apnea del sueño?",
        "nregistro":        "80698",
        "nombre_esperado":  "DIAZEPAM CINFA 5 MG COMPRIMIDOS EFG",
        "seccion_esperada": "Qué necesita saber antes de empezar a tomar diazepam cinfa",
        "seccion_tipo":     "Qué necesita saber",
    },
    {
        "pregunta":         "¿Puede tomarse amoxicilina si se es alérgico a la penicilina?",
        "nregistro":        "62880",
        "nombre_esperado":  "AMOXICILINA CINFA 1000 MG COMPRIMIDOS EFG",
        "seccion_esperada": "Qué necesita saber antes de empezar a tomar amoxicilina cinfa",
        "seccion_tipo":     "Qué necesita saber",
    },
    {
        "pregunta":         "¿La fluoxetina interactúa con el litio?",
        "nregistro":        "62426",
        "nombre_esperado":  "FLUOXETINA NORMON 20 mg CAPSULAS DURAS EFG",
        "seccion_esperada": "Qué necesita saber antes de empezar a tomar Fluoxetina Normon",
        "seccion_tipo":     "Qué necesita saber",
    },
    {
        "pregunta":         "¿Está contraindicado el omeprazol en niños menores de un año?",
        "nregistro":        "82921",
        "nombre_esperado":  "ESOMEPRAZOL CINFA 20 MG CAPSULAS DURAS GASTRORRESISTENTES EFG",
        "seccion_esperada": "Qué necesita saber antes de empezar a tomar esomeprazol cinfa",
        "seccion_tipo":     "Qué necesita saber",
    },
    {
        "pregunta":         "¿Puede tomarse ciprofloxacino durante la lactancia?",
        "nregistro":        "62765",
        "nombre_esperado":  "CIPROFLOXACINO CINFA 500 MG COMPRIMIDOS RECUBIERTOS EFG",
        "seccion_esperada": "Qué necesita saber antes de empezar a tomar ciprofloxacino cinfa",
        "seccion_tipo":     "Qué necesita saber",
    },
    {
        "pregunta":         "¿La metformina está contraindicada en insuficiencia hepática?",
        "nregistro":        "83865",
        "nombre_esperado":  "METFORMINA NORMON 850 MG COMPRIMIDOS RECUBIERTOS CON PELICULA EFG",
        "seccion_esperada": "Qué necesita saber antes de empezar a tomar Metformina Normon",
        "seccion_tipo":     "Qué necesita saber",
    },
    {
        "pregunta":         "¿El amlodipino tiene interacciones con la simvastatina?",
        "nregistro":        "65460",
        "nombre_esperado":  "AMLODIPINO CINFA 5 mg COMPRIMIDOS EFG",
        "seccion_esperada": "Qué necesita saber antes de empezar a tomar amlodipino cinfa",
        "seccion_tipo":     "Qué necesita saber",
    },
    {
        "pregunta":         "¿Puede tomarse lorazepam si se consume alcohol?",
        "nregistro":        "68477",
        "nombre_esperado":  "LORAZEPAM CINFA 1 mg COMPRIMIDOS EFG",
        "seccion_esperada": "Qué necesita saber antes de empezar a tomar lorazepam cinfa",
        "seccion_tipo":     "Qué necesita saber",
    },
    {
        "pregunta":         "¿La sertralina está contraindicada con el tramadol?",
        "nregistro":        "66057",
        "nombre_esperado":  "SERTRALINA CINFA 50 mg COMPRIMIDOS RECUBIERTOS CON PELICULA EFG",
        "seccion_esperada": "Qué necesita saber antes de empezar a tomar sertralina cinfa",
        "seccion_tipo":     "Qué necesita saber",
    },
    {
        "pregunta":         "¿El lisinopril puede usarse durante el embarazo?",
        "nregistro":        "64563",
        "nombre_esperado":  "LISINOPRIL CINFA 5 mg COMPRIMIDOS EFG",
        "seccion_esperada": "Qué necesita saber antes de empezar a tomar lisinopril cinfa",
        "seccion_tipo":     "Qué necesita saber",
    },
    {
        "pregunta":         "¿Afecta a la conducción el LORAZEPAM CINFA 1 mg comprimidos EFG?",
        "nregistro":        "68477",
        "nombre_esperado":  "LORAZEPAM CINFA 1 mg COMPRIMIDOS EFG",
        "seccion_esperada": "Qué necesita saber antes de empezar a tomar lorazepam cinfa",
        "seccion_tipo":     "Qué necesita saber",
    },
    {
        "pregunta":         "¿Puedo conducir tomando diazepam?",
        "nregistro":        "80698",
        "nombre_esperado":  "DIAZEPAM CINFA 5 MG COMPRIMIDOS EFG",
        "seccion_esperada": "Qué necesita saber antes de empezar a tomar diazepam cinfa",
        "seccion_tipo":     "Qué necesita saber",
    },
    {
        "pregunta":         "¿El tramadol afecta a la capacidad de conducir?",
        "nregistro":        "63440",
        "nombre_esperado":  "TRAMADOL CINFA 50 mg CAPSULAS DURAS EFG",
        "seccion_esperada": "Qué necesita saber antes de empezar a tomar tramadol cinfa",
        "seccion_tipo":     "Qué necesita saber",
    },
    {
        "pregunta":         "¿Puede afectar el alprazolam a la conducción de vehículos?",
        "nregistro":        "64214",
        "nombre_esperado":  "ALPRAZOLAM CINFA 0,25 mg COMPRIMIDOS EFG",
        "seccion_esperada": "Qué necesita saber antes de empezar a tomar alprazolam cinfa",
        "seccion_tipo":     "Qué necesita saber",
    },
    {
        "pregunta":         "¿La fluoxetina influye en la capacidad de conducir?",
        "nregistro":        "62426",
        "nombre_esperado":  "FLUOXETINA NORMON 20 mg CAPSULAS DURAS EFG",
        "seccion_esperada": "Qué necesita saber antes de empezar a tomar Fluoxetina Normon",
        "seccion_tipo":     "Qué necesita saber",
    },
    {
        "pregunta":         "¿Afecta el ciprofloxacino a la conducción?",
        "nregistro":        "62765",
        "nombre_esperado":  "CIPROFLOXACINO CINFA 500 MG COMPRIMIDOS RECUBIERTOS EFG",
        "seccion_esperada": "Qué necesita saber antes de empezar a tomar ciprofloxacino cinfa",
        "seccion_tipo":     "Qué necesita saber",
    },
    {
        "pregunta":         "¿La metformina afecta a la conducción de vehículos?",
        "nregistro":        "83865",
        "nombre_esperado":  "METFORMINA NORMON 850 MG COMPRIMIDOS RECUBIERTOS CON PELICULA EFG",
        "seccion_esperada": "Qué necesita saber antes de empezar a tomar Metformina Normon",
        "seccion_tipo":     "Qué necesita saber",
    },
    {
        "pregunta":         "¿Puedo conducir mientras tomo sertralina?",
        "nregistro":        "66057",
        "nombre_esperado":  "SERTRALINA CINFA 50 mg COMPRIMIDOS RECUBIERTOS CON PELICULA EFG",
        "seccion_esperada": "Qué necesita saber antes de empezar a tomar sertralina cinfa",
        "seccion_tipo":     "Qué necesita saber",
    },
    {
        "pregunta":         "¿El amlodipino afecta a la capacidad de conducir?",
        "nregistro":        "65460",
        "nombre_esperado":  "AMLODIPINO CINFA 5 mg COMPRIMIDOS EFG",
        "seccion_esperada": "Qué necesita saber antes de empezar a tomar amlodipino cinfa",
        "seccion_tipo":     "Qué necesita saber",
    },
    {
        "pregunta":         "¿Puedo conducir si estoy tomando enalapril?",
        "nregistro":        "73300",
        "nombre_esperado":  "ENALAPRIL CINFA 10 mg COMPRIMIDOS",
        "seccion_esperada": "Qué necesita saber antes de empezar a tomar enalapril cinfa",
        "seccion_tipo":     "Qué necesita saber",
    },
    # ────────────────────────────────────────────────────────────
    # CÓMO TOMAR (15)
    # ────────────────────────────────────────────────────────────
    {
        "pregunta":         "¿Cuál es la dosis recomendada para adultos del AMOXICILINA CINFA 1000 MG comprimidos EFG?",
        "nregistro":        "62880",
        "nombre_esperado":  "AMOXICILINA CINFA 1000 MG COMPRIMIDOS EFG",
        "seccion_esperada": "Cómo tomar amoxicilina cinfa",
        "seccion_tipo":     "Cómo tomar",
    },
    {
        "pregunta":         "¿Cómo debe tomarse el METFORMINA NORMON 850 MG comprimidos recubiertos respecto a las comidas?",
        "nregistro":        "83865",
        "nombre_esperado":  "METFORMINA NORMON 850 MG COMPRIMIDOS RECUBIERTOS CON PELICULA EFG",
        "seccion_esperada": "Cómo tomar Metformina Normon",
        "seccion_tipo":     "Cómo tomar",
    },
    {
        "pregunta":         "¿Cuántas veces al día se administra el ciprofloxacino?",
        "nregistro":        "62765",
        "nombre_esperado":  "CIPROFLOXACINO CINFA 500 MG COMPRIMIDOS RECUBIERTOS EFG",
        "seccion_esperada": "Cómo tomar ciprofloxacino cinfa",
        "seccion_tipo":     "Cómo tomar",
    },
    {
        "pregunta":         "¿Cuál es la dosis inicial recomendada de sertralina para la depresión?",
        "nregistro":        "66057",
        "nombre_esperado":  "SERTRALINA CINFA 50 mg COMPRIMIDOS RECUBIERTOS CON PELICULA EFG",
        "seccion_esperada": "Cómo tomar sertralina cinfa",
        "seccion_tipo":     "Cómo tomar",
    },
    {
        "pregunta":         "¿Cuál es la dosis máxima diaria de ibuprofeno para adultos?",
        "nregistro":        "70039",
        "nombre_esperado":  "IBUPROFENO CINFA 600 mg COMPRIMIDOS RECUBIERTOS CON PELICULA EFG",
        "seccion_esperada": "Cómo tomar Ibuprofeno cinfa",
        "seccion_tipo":     "Cómo tomar",
    },
    {
        "pregunta":         "¿Cómo se debe tomar el omeprazol, antes o después de comer?",
        "nregistro":        "82921",
        "nombre_esperado":  "ESOMEPRAZOL CINFA 20 MG CAPSULAS DURAS GASTRORRESISTENTES EFG",
        "seccion_esperada": "Cómo tomar esomeprazol cinfa",
        "seccion_tipo":     "Cómo tomar",
    },
    {
        "pregunta":         "¿Cuál es la dosis habitual de lorazepam para la ansiedad?",
        "nregistro":        "68477",
        "nombre_esperado":  "LORAZEPAM CINFA 1 mg COMPRIMIDOS EFG",
        "seccion_esperada": "Cómo tomar lorazepam cinfa",
        "seccion_tipo":     "Cómo tomar",
    },
    {
        "pregunta":         "¿Cómo se administra el tramadol en dolor intenso?",
        "nregistro":        "63440",
        "nombre_esperado":  "TRAMADOL CINFA 50 mg CAPSULAS DURAS EFG",
        "seccion_esperada": "Cómo tomar tramadol cinfa",
        "seccion_tipo":     "Cómo tomar",
    },
    {
        "pregunta":         "¿Cuál es la pauta de dosificación del enalapril en hipertensión?",
        "nregistro":        "73300",
        "nombre_esperado":  "ENALAPRIL CINFA 10 mg COMPRIMIDOS",
        "seccion_esperada": "Cómo tomar enalapril cinfa",
        "seccion_tipo":     "Cómo tomar",
    },
    {
        "pregunta":         "¿Cómo se toma el alprazolam y con qué frecuencia?",
        "nregistro":        "64214",
        "nombre_esperado":  "ALPRAZOLAM CINFA 0,25 mg COMPRIMIDOS EFG",
        "seccion_esperada": "Cómo tomar alprazolam cinfa",
        "seccion_tipo":     "Cómo tomar",
    },
    {
        "pregunta":         "¿Cuánto tiempo debe tomarse la azitromicina?",
        "nregistro":        "65600",
        "nombre_esperado":  "AZITROMICINA CINFA 500 mg COMPRIMIDOS RECUBIERTOS CON PELICULA EFG",
        "seccion_esperada": "Cómo tomar azitromicina cinfa",
        "seccion_tipo":     "Cómo tomar",
    },
    {
        "pregunta":         "¿Cuál es la dosis de paracetamol recomendada para adultos?",
        "nregistro":        "70310",
        "nombre_esperado":  "PARACETAMOL CINFA 1 g COMPRIMIDOS EFG",
        "seccion_esperada": "Cómo tomar paracetamol cinfa",
        "seccion_tipo":     "Cómo tomar",
    },
    {
        "pregunta":         "¿Cómo debe ajustarse la dosis de metformina en pacientes de edad avanzada?",
        "nregistro":        "83865",
        "nombre_esperado":  "METFORMINA NORMON 850 MG COMPRIMIDOS RECUBIERTOS CON PELICULA EFG",
        "seccion_esperada": "Cómo tomar Metformina Normon",
        "seccion_tipo":     "Cómo tomar",
    },
    {
        "pregunta":         "¿Cuándo se debe tomar la atorvastatina, por la mañana o por la noche?",
        "nregistro":        "69534",
        "nombre_esperado":  "ATORVASTATINA CINFA 10 mg COMPRIMIDOS RECUBIERTOS CON PELICULA EFG",
        "seccion_esperada": "Cómo tomar atorvastatina cinfa",
        "seccion_tipo":     "Cómo tomar",
    },
    {
        "pregunta":         "¿Cuál es la dosis de lisinopril en insuficiencia cardíaca?",
        "nregistro":        "64563",
        "nombre_esperado":  "LISINOPRIL CINFA 5 mg COMPRIMIDOS EFG",
        "seccion_esperada": "Cómo tomar lisinopril cinfa",
        "seccion_tipo":     "Cómo tomar",
    },
    # ────────────────────────────────────────────────────────────
    # PARA QUÉ SE UTILIZA (15)
    # ────────────────────────────────────────────────────────────
    {
        "pregunta":         "¿Para qué enfermedad está indicado el omeprazol?",
        "nregistro":        "82921",
        "nombre_esperado":  "ESOMEPRAZOL CINFA 20 MG CAPSULAS DURAS GASTRORRESISTENTES EFG",
        "seccion_esperada": "Qué es esomeprazol cinfa y para qué se utiliza",
        "seccion_tipo":     "para qué se utiliza",
    },
    {
        "pregunta":         "¿Para qué patologías cardiovasculares se usa el lisinopril?",
        "nregistro":        "64563",
        "nombre_esperado":  "LISINOPRIL CINFA 5 mg COMPRIMIDOS EFG",
        "seccion_esperada": "Qué es lisinopril cinfa y para qué se utiliza",
        "seccion_tipo":     "para qué se utiliza",
    },
    {
        "pregunta":         "¿Para qué está indicado el AMLODIPINO CINFA 5 mg comprimidos EFG?",
        "nregistro":        "65460",
        "nombre_esperado":  "AMLODIPINO CINFA 5 mg COMPRIMIDOS EFG",
        "seccion_esperada": "Qué es amlodipino cinfa y para qué se utiliza",
        "seccion_tipo":     "para qué se utiliza",
    },
    {
        "pregunta":         "¿Para qué infecciones se usa la azitromicina?",
        "nregistro":        "65600",
        "nombre_esperado":  "AZITROMICINA CINFA 500 mg COMPRIMIDOS RECUBIERTOS CON PELICULA EFG",
        "seccion_esperada": "Qué es azitromicina cinfa y para qué se utiliza",
        "seccion_tipo":     "para qué se utiliza",
    },
    {
        "pregunta":         "¿Para qué trastornos psiquiátricos se indica la fluoxetina?",
        "nregistro":        "62426",
        "nombre_esperado":  "FLUOXETINA NORMON 20 mg CAPSULAS DURAS EFG",
        "seccion_esperada": "Qué es Fluoxetina Normon y para qué se utiliza",
        "seccion_tipo":     "para qué se utiliza",
    },
    {
        "pregunta":         "¿Para qué se usa el tramadol?",
        "nregistro":        "63440",
        "nombre_esperado":  "TRAMADOL CINFA 50 mg CAPSULAS DURAS EFG",
        "seccion_esperada": "Qué es tramadol cinfa y para qué se utiliza",
        "seccion_tipo":     "para qué se utiliza",
    },
    {
        "pregunta":         "¿Para qué enfermedades se indica la metformina?",
        "nregistro":        "83865",
        "nombre_esperado":  "METFORMINA NORMON 850 MG COMPRIMIDOS RECUBIERTOS CON PELICULA EFG",
        "seccion_esperada": "Qué es Metformina Normon y para qué se utiliza",
        "seccion_tipo":     "para qué se utiliza",
    },
    {
        "pregunta":         "¿Para qué está indicado el lorazepam?",
        "nregistro":        "68477",
        "nombre_esperado":  "LORAZEPAM CINFA 1 mg COMPRIMIDOS EFG",
        "seccion_esperada": "Qué es lorazepam cinfa y para qué se utiliza",
        "seccion_tipo":     "para qué se utiliza",
    },
    {
        "pregunta":         "¿Para qué infecciones se utiliza el ciprofloxacino?",
        "nregistro":        "62765",
        "nombre_esperado":  "CIPROFLOXACINO CINFA 500 MG COMPRIMIDOS RECUBIERTOS EFG",
        "seccion_esperada": "Qué es ciprofloxacino cinfa y para qué se utiliza",
        "seccion_tipo":     "para qué se utiliza",
    },
    {
        "pregunta":         "¿Para qué se usa la sertralina?",
        "nregistro":        "66057",
        "nombre_esperado":  "SERTRALINA CINFA 50 mg COMPRIMIDOS RECUBIERTOS CON PELICULA EFG",
        "seccion_esperada": "Qué es sertralina cinfa y para qué se utiliza",
        "seccion_tipo":     "para qué se utiliza",
    },
    {
        "pregunta":         "¿Para qué está indicado el enalapril?",
        "nregistro":        "73300",
        "nombre_esperado":  "ENALAPRIL CINFA 10 mg COMPRIMIDOS",
        "seccion_esperada": "Qué es enalapril cinfa y para qué se utiliza",
        "seccion_tipo":     "para qué se utiliza",
    },
    {
        "pregunta":         "¿Para qué se utiliza el alprazolam?",
        "nregistro":        "64214",
        "nombre_esperado":  "ALPRAZOLAM CINFA 0,25 mg COMPRIMIDOS EFG",
        "seccion_esperada": "Qué es alprazolam cinfa y para qué se utiliza",
        "seccion_tipo":     "para qué se utiliza",
    },
    {
        "pregunta":         "¿Para qué se usa la atorvastatina?",
        "nregistro":        "69534",
        "nombre_esperado":  "ATORVASTATINA CINFA 10 mg COMPRIMIDOS RECUBIERTOS CON PELICULA EFG",
        "seccion_esperada": "Qué es atorvastatina cinfa y para qué se utiliza",
        "seccion_tipo":     "para qué se utiliza",
    },
    {
        "pregunta":         "¿Para qué infecciones está indicada la amoxicilina?",
        "nregistro":        "62880",
        "nombre_esperado":  "AMOXICILINA CINFA 1000 MG COMPRIMIDOS EFG",
        "seccion_esperada": "Qué es amoxicilina cinfa y para qué se utiliza",
        "seccion_tipo":     "para qué se utiliza",
    },
    {
        "pregunta":         "¿Para qué está indicado el diazepam?",
        "nregistro":        "80698",
        "nombre_esperado":  "DIAZEPAM CINFA 5 MG COMPRIMIDOS EFG",
        "seccion_esperada": "Qué es diazepam cinfa y para qué se utiliza",
        "seccion_tipo":     "para qué se utiliza",
    },
    # ────────────────────────────────────────────────────────────
    # CONSERVACIÓN (10)
    # ────────────────────────────────────────────────────────────
    {
        "pregunta":         "¿Cómo se debe conservar el metronidazol?",
        "nregistro":        "62223",
        "nombre_esperado":  "METRONIDAZOL NORMON 250 mg COMPRIMIDOS EFG",
        "seccion_esperada": "Conservación de Metronidazol Normon",
        "seccion_tipo":     "Conservación",
    },
    {
        "pregunta":         "¿Cuáles son las condiciones de almacenamiento del CAPTOPRIL CINFA 25 mg comprimidos EFG?",
        "nregistro":        "62304",
        "nombre_esperado":  "CAPTOPRIL CINFA 25 mg COMPRIMIDOS EFG",
        "seccion_esperada": "Conservación de captopril cinfa",
        "seccion_tipo":     "Conservación",
    },
    {
        "pregunta":         "¿A qué temperatura debe conservarse el ibuprofeno?",
        "nregistro":        "70039",
        "nombre_esperado":  "IBUPROFENO CINFA 600 mg COMPRIMIDOS RECUBIERTOS CON PELICULA EFG",
        "seccion_esperada": "Conservación de Ibuprofeno cinfa",
        "seccion_tipo":     "Conservación",
    },
    {
        "pregunta":         "¿Cómo debe almacenarse el omeprazol?",
        "nregistro":        "82921",
        "nombre_esperado":  "ESOMEPRAZOL CINFA 20 MG CAPSULAS DURAS GASTRORRESISTENTES EFG",
        "seccion_esperada": "Conservación de esomeprazol cinfa",
        "seccion_tipo":     "Conservación",
    },
    {
        "pregunta":         "¿Cuál es el periodo de validez del paracetamol tras apertura?",
        "nregistro":        "70310",
        "nombre_esperado":  "PARACETAMOL CINFA 1 g COMPRIMIDOS EFG",
        "seccion_esperada": "Conservación de paracetamol cinfa",
        "seccion_tipo":     "Conservación",
    },
    {
        "pregunta":         "¿Cómo se debe conservar la amoxicilina?",
        "nregistro":        "62880",
        "nombre_esperado":  "AMOXICILINA CINFA 1000 MG COMPRIMIDOS EFG",
        "seccion_esperada": "Conservación de amoxicilina cinfa",
        "seccion_tipo":     "Conservación",
    },
    {
        "pregunta":         "¿A qué temperatura debe almacenarse el lorazepam?",
        "nregistro":        "68477",
        "nombre_esperado":  "LORAZEPAM CINFA 1 mg COMPRIMIDOS EFG",
        "seccion_esperada": "Conservación de lorazepam cinfa",
        "seccion_tipo":     "Conservación",
    },
    {
        "pregunta":         "¿Cómo deben conservarse los comprimidos de metformina?",
        "nregistro":        "83865",
        "nombre_esperado":  "METFORMINA NORMON 850 MG COMPRIMIDOS RECUBIERTOS CON PELICULA EFG",
        "seccion_esperada": "Conservación de Metformina Normon",
        "seccion_tipo":     "Conservación",
    },
    {
        "pregunta":         "¿Cuáles son las condiciones de conservación del enalapril?",
        "nregistro":        "73300",
        "nombre_esperado":  "ENALAPRIL CINFA 10 mg COMPRIMIDOS",
        "seccion_esperada": "Conservación de enalapril cinfa",
        "seccion_tipo":     "Conservación",
    },
    {
        "pregunta":         "¿Cómo se conserva la azitromicina?",
        "nregistro":        "65600",
        "nombre_esperado":  "AZITROMICINA CINFA 500 mg COMPRIMIDOS RECUBIERTOS CON PELICULA EFG",
        "seccion_esperada": "Conservación de azitromicina cinfa",
        "seccion_tipo":     "Conservación",
    },
    # ────────────────────────────────────────────────────────────
    # CONTENIDO DEL ENVASE (15)
    # ────────────────────────────────────────────────────────────
    {
        "pregunta":         "¿Qué contiene el DIAZEPAM CINFA 5 MG comprimidos EFG además del principio activo?",
        "nregistro":        "80698",
        "nombre_esperado":  "DIAZEPAM CINFA 5 MG COMPRIMIDOS EFG",
        "seccion_esperada": "Contenido del envase e información adicional",
        "seccion_tipo":     "Contenido del envase",
    },
    {
        "pregunta":         "¿Cuáles son los excipientes del paracetamol?",
        "nregistro":        "77758",
        "nombre_esperado":  "PARACETAMOL ABAMED 1 G COMPRIMIDOS EFG",
        "seccion_esperada": "Contenido del envase e información adicional",
        "seccion_tipo":     "Contenido del envase",
    },
    {
        "pregunta":         "¿Qué componentes contiene el alprazolam?",
        "nregistro":        "64214",
        "nombre_esperado":  "ALPRAZOLAM CINFA 0,25 mg COMPRIMIDOS EFG",
        "seccion_esperada": "Contenido del envase e información adicional",
        "seccion_tipo":     "Contenido del envase",
    },
    {
        "pregunta":         "¿Qué excipientes contiene el omeprazol?",
        "nregistro":        "82921",
        "nombre_esperado":  "ESOMEPRAZOL CINFA 20 MG CAPSULAS DURAS GASTRORRESISTENTES EFG",
        "seccion_esperada": "Contenido del envase e información adicional",
        "seccion_tipo":     "Contenido del envase",
    },
    {
        "pregunta":         "¿Cuál es la composición completa del ibuprofeno 400 mg?",
        "nregistro":        "65250",
        "nombre_esperado":  "IBUPROFENO NORMON 400 mg COMPRIMIDOS RECUBIERTOS CON PELICULA EFG",
        "seccion_esperada": "Contenido del envase e información adicional",
        "seccion_tipo":     "Contenido del envase",
    },
    {
        "pregunta":         "¿Qué excipientes lleva la amoxicilina?",
        "nregistro":        "62880",
        "nombre_esperado":  "AMOXICILINA CINFA 1000 MG COMPRIMIDOS EFG",
        "seccion_esperada": "Contenido del envase e información adicional",
        "seccion_tipo":     "Contenido del envase",
    },
    {
        "pregunta":         "¿Cuál es la composición del lorazepam?",
        "nregistro":        "68477",
        "nombre_esperado":  "LORAZEPAM CINFA 1 mg COMPRIMIDOS EFG",
        "seccion_esperada": "Contenido del envase e información adicional",
        "seccion_tipo":     "Contenido del envase",
    },
    {
        "pregunta":         "¿Qué contiene la fluoxetina además del principio activo?",
        "nregistro":        "62426",
        "nombre_esperado":  "FLUOXETINA NORMON 20 mg CAPSULAS DURAS EFG",
        "seccion_esperada": "Contenido del envase e información adicional",
        "seccion_tipo":     "Contenido del envase",
    },
    {
        "pregunta":         "¿Cuáles son los excipientes del enalapril?",
        "nregistro":        "73300",
        "nombre_esperado":  "ENALAPRIL CINFA 10 mg COMPRIMIDOS",
        "seccion_esperada": "Contenido del envase e información adicional",
        "seccion_tipo":     "Contenido del envase",
    },
    {
        "pregunta":         "¿Qué componentes tiene la sertralina?",
        "nregistro":        "66057",
        "nombre_esperado":  "SERTRALINA CINFA 50 mg COMPRIMIDOS RECUBIERTOS CON PELICULA EFG",
        "seccion_esperada": "Contenido del envase e información adicional",
        "seccion_tipo":     "Contenido del envase",
    },
    {
        "pregunta":         "¿Qué excipientes contiene la atorvastatina?",
        "nregistro":        "69534",
        "nombre_esperado":  "ATORVASTATINA CINFA 10 mg COMPRIMIDOS RECUBIERTOS CON PELICULA EFG",
        "seccion_esperada": "Contenido del envase e información adicional",
        "seccion_tipo":     "Contenido del envase",
    },
    {
        "pregunta":         "¿Cuál es la composición del metronidazol comprimidos?",
        "nregistro":        "62223",
        "nombre_esperado":  "METRONIDAZOL NORMON 250 mg COMPRIMIDOS EFG",
        "seccion_esperada": "Contenido del envase e información adicional",
        "seccion_tipo":     "Contenido del envase",
    },
    {
        "pregunta":         "¿Qué contiene el amlodipino además del principio activo?",
        "nregistro":        "65460",
        "nombre_esperado":  "AMLODIPINO CINFA 5 mg COMPRIMIDOS EFG",
        "seccion_esperada": "Contenido del envase e información adicional",
        "seccion_tipo":     "Contenido del envase",
    },
    {
        "pregunta":         "¿Cuáles son los excipientes del ciprofloxacino?",
        "nregistro":        "62765",
        "nombre_esperado":  "CIPROFLOXACINO CINFA 500 MG COMPRIMIDOS RECUBIERTOS EFG",
        "seccion_esperada": "Contenido del envase e información adicional",
        "seccion_tipo":     "Contenido del envase",
    },
    {
        "pregunta":         "¿Qué componentes tiene la metformina?",
        "nregistro":        "83865",
        "nombre_esperado":  "METFORMINA NORMON 850 MG COMPRIMIDOS RECUBIERTOS CON PELICULA EFG",
        "seccion_esperada": "Contenido del envase e información adicional",
        "seccion_tipo":     "Contenido del envase",
    },
]


# ─────────────────────────────────────────────────────────
# MÉTRICAS
# ─────────────────────────────────────────────────────────

def es_relevante(doc, caso_test, modo="estricto"):
    """Determina si un documento recuperado es relevante para un caso de test.

    Modos:
        'nombre':   Principio activo correcto (cualquier sección, cualquier marca).
        'seccion':  nregistro exacto correcto (cualquier sección).
        'estricto': Principio activo correcto + tipo de sección correcto.
                    Usa el campo 'seccion_tipo' del TEST_SET como keyword de sección,
                    lo que permite que distintas marcas del mismo principio activo sean
                    consideradas relevantes (evita falsos negativos por multimarca).

    Nota sobre modo 'estricto':
        El campo 'seccion_tipo' es un keyword corto (ej: "Cómo tomar", "Conservación")
        que aparece como substring en el titulo_seccion real de Qdrant. Esto funciona
        porque los prospectos CIMA siguen una estructura uniforme de secciones.
    """
    nregistro_doc = doc.metadata.get('nregistro') or ''
    nombre_doc = (doc.metadata.get('nombre') or '').upper()
    seccion_doc = doc.metadata.get('titulo_seccion') or ''

    nregistro_esperado = caso_test.get('nregistro', '')
    nombre_esperado = caso_test.get('nombre_esperado', '').upper()
    seccion_esperada = caso_test.get('seccion_esperada', '')

    # Principio activo = primera palabra del nombre esperado (ej: "IBUPROFENO")
    principio_activo = nombre_esperado.split()[0] if nombre_esperado else ''

    if modo == "nombre":
        return principio_activo in nombre_doc

    elif modo == "seccion":
        return nregistro_doc == nregistro_esperado

    else:  # estricto
        # Principio activo correcto + tipo de sección correcto (por keyword).
        # Resuelve el problema de multimarca: "IBUPROFENO CINFA" y "IBUPROFENO STADA"
        # son ambos relevantes si la sección es la correcta.
        seccion_tipo = caso_test.get('seccion_tipo', seccion_esperada)
        return principio_activo in nombre_doc and seccion_tipo.lower() in seccion_doc.lower()


def ndcg_at_k(docs_recuperados, caso_test, k, modo="estricto"):
    """NDCG@k para un único documento relevante (relevancia binaria).

    Usa descuento logarítmico estándar (Järvelin & Kekäläinen, 2002):
        DCG@k  = 1 / log₂(rank + 1)   si el doc relevante aparece en top-k
        IDCG@k = 1 / log₂(2) = 1.0    (ideal: relevante en posición 1)
        NDCG@k = DCG@k / IDCG@k

    A diferencia de MRR (1/rank), NDCG usa descuento logarítmico, lo que
    penaliza menos bruscamente posiciones intermedias y es el estándar en
    benchmarks de IR modernos (TREC, BEIR, MS MARCO).
    """
    for i, doc in enumerate(docs_recuperados[:k], start=1):
        if es_relevante(doc, caso_test, modo=modo):
            return (1.0 / math.log2(i + 1)) / 1.0  # IDCG = 1/log2(2) = 1.0
    return 0.0


def precision_at_k(docs_recuperados, caso_test, k, modo="estricto"):
    """Precision@k: Que proporcion de los k docs son relevantes?"""
    docs_k = docs_recuperados[:k]
    relevantes = sum(1 for d in docs_k if es_relevante(d, caso_test, modo=modo))
    return relevantes / k if k > 0 else 0.0


def recall_at_k(docs_recuperados, caso_test, k, modo="estricto"):
    """Recall@k: Se encontro al menos un doc relevante entre los k?"""
    # Para nuestro caso, si hay al menos 1 relevante es recall=1, si no es 0
    docs_k = docs_recuperados[:k]
    encontrado = any(es_relevante(d, caso_test, modo=modo) for d in docs_k)
    return 1.0 if encontrado else 0.0


def reciprocal_rank(docs_recuperados, caso_test, modo="estricto"):
    """MRR: 1/posicion del primer documento relevante."""
    for i, doc in enumerate(docs_recuperados):
        if es_relevante(doc, caso_test, modo=modo):
            return 1.0 / (i + 1)
    return 0.0


# ─────────────────────────────────────────────────────────
# EVALUACIÓN
# ─────────────────────────────────────────────────────────

def evaluar(rag_instance=None, k_values=None):
    """
    Ejecuta la evaluacion completa sobre el conjunto de test.
    Si no se proporciona rag_instance, usa el BaselineRAG por defecto.
    """
    if rag_instance is None:
        rag_instance = BaselineRAG()

    if k_values is None:
        k_values = [1, 3, 5, rag_instance.top_k]

    # Remover duplicados y ordenar
    k_values = sorted(set(k_values))
    max_k = max(k_values)

    print(f"\nEvaluando variante: {rag_instance.__class__.__name__}")
    print(f"Evaluando {len(TEST_SET)} preguntas con k={k_values}\n")

    # Resultados por pregunta
    resultados_detalle = []
    modos = ["nombre", "estricto"]
    metricas_globales = {
        modo: {k: {"precision": [], "recall": [], "mrr": [], "ndcg": []} for k in k_values}
        for modo in modos
    }
    latencias_ms = []

    n_test_cases = len(TEST_SET)
    for i, caso in enumerate(TEST_SET, 1):
        pregunta = caso['pregunta']
        print("  [%d/%d] %s..." % (i, n_test_cases, pregunta[:60]))

        # Ajustar k dinámicamente si el retriever lo soporta
        try:
            rag_instance.retriever.search_kwargs["k"] = max_k
        except AttributeError:
            pass

        # Medir latencia de recuperación
        t0 = time.perf_counter()
        docs = rag_instance.retriever.invoke(pregunta)
        latencia_ms = (time.perf_counter() - t0) * 1000
        latencias_ms.append(latencia_ms)

        fila = {
            "pregunta": pregunta,
            "nregistro_esperado": caso['nregistro'],
            "seccion_tipo": caso.get('seccion_tipo', ''),
            "seccion_esperada": caso['seccion_esperada'],
            "latencia_ms": round(latencia_ms, 1),
        }

        # Info del primer doc recuperado
        if docs:
            fila["primer_doc"]       = docs[0].metadata.get('nombre', '?')
            fila["primer_nregistro"] = docs[0].metadata.get('nregistro', '?')
            fila["primer_seccion"]   = docs[0].metadata.get('titulo_seccion', '?')

        # Documentos recuperados completos (para análisis cualitativo)
        fila["documentos_recuperados"] = [
            {
                "nregistro":      d.metadata.get("nregistro", ""),
                "nombre":         d.metadata.get("nombre", ""),
                "titulo_seccion": d.metadata.get("titulo_seccion", ""),
                "atc":            d.metadata.get("atc", ""),
                "chunk_index":    d.metadata.get("chunk_index", ""),
                "contenido":      d.page_content,
            }
            for d in docs
        ]

        # Calcular métricas en ambos modos
        for modo in modos:
            rr = reciprocal_rank(docs, caso, modo=modo)
            fila["mrr_%s" % modo] = rr

            for k in k_values:
                p = precision_at_k(docs, caso, k, modo=modo)
                r = recall_at_k(docs, caso, k, modo=modo)
                ndcg = ndcg_at_k(docs, caso, k, modo=modo)
                metricas_globales[modo][k]["precision"].append(p)
                metricas_globales[modo][k]["recall"].append(r)
                metricas_globales[modo][k]["mrr"].append(rr)
                metricas_globales[modo][k]["ndcg"].append(ndcg)
                fila["p@%d_%s" % (k, modo)] = p
                fila["r@%d_%s" % (k, modo)] = r
                fila["ndcg@%d_%s" % (k, modo)] = ndcg

        resultados_detalle.append(fila)

    rag_instance.close()

    # Calcular medias
    avg_latencia = sum(latencias_ms) / len(latencias_ms)
    print("\n" + "=" * 60)
    print("RESULTADOS - Variante RAG: %s" % rag_instance.__class__.__name__)
    print("Latencia media de recuperación: %.1f ms" % avg_latencia)
    print("=" * 60)

    resumen = {}
    for modo in modos:
        etiqueta = "MEDICAMENTO CORRECTO" if modo == "nombre" else "MEDICAMENTO + SECCION CORRECTA"
        print("\n  --- %s ---" % etiqueta)
        resumen[modo] = {}
        for k in k_values:
            avg_p    = sum(metricas_globales[modo][k]["precision"]) / len(TEST_SET)
            avg_r    = sum(metricas_globales[modo][k]["recall"])    / len(TEST_SET)
            avg_mrr  = sum(metricas_globales[modo][k]["mrr"])       / len(TEST_SET)
            avg_ndcg = sum(metricas_globales[modo][k]["ndcg"])      / len(TEST_SET)

            resumen[modo][k] = {
                "precision": avg_p, "recall": avg_r,
                "mrr": avg_mrr, "ndcg": avg_ndcg,
            }

            print("\n  k=%d:" % k)
            print("    Precision@%d:  %.3f" % (k, avg_p))
            print("    Recall@%d:     %.3f" % (k, avg_r))
            print("    MRR:            %.3f" % avg_mrr)
            print("    NDCG@%d:        %.3f" % (k, avg_ndcg))

    # Guardar resultados
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = os.path.join(BASE_DIR, "data", "results")
    os.makedirs(results_dir, exist_ok=True)

    _CLASS_SLUG = {
        "BaselineRAG": "baseline", "RerankerRAG": "reranker",
        "SelfQueryRAG": "selfquery", "HybridSearchRAG": "hybrid", "HyDERAG": "hyde",
    }
    variant_slug = _CLASS_SLUG.get(rag_instance.__class__.__name__,
                                   rag_instance.__class__.__name__.lower())

    # CSV detallado (excluye documentos_recuperados: no serializable en columnas planas)
    campos_csv = [k for k in resultados_detalle[0].keys() if k != "documentos_recuperados"]
    csv_path = os.path.join(results_dir, f"eval_{variant_slug}.csv")
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=campos_csv, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(resultados_detalle)

    # JSON resumen
    json_path = os.path.join(results_dir, f"eval_{variant_slug}.json")
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump({
            "timestamp": timestamp,
            "variante": rag_instance.__class__.__name__,
            "modelo_embedding": EMBEDDING_MODEL,
            "test_set_size": len(TEST_SET),
            "k_values": k_values,
            "latencia_media_ms": round(avg_latencia, 1),
            "metricas": {str(k): v for k, v in resumen.items()},
            "detalle": resultados_detalle,
        }, f, ensure_ascii=False, indent=2)

    print(f"\nResultados guardados en:")
    print(f"   CSV: {csv_path}")
    print(f"   JSON: {json_path}")

    return resumen


if __name__ == "__main__":
    from rag_variants import BaselineRAG, RerankerRAG, SelfQueryRAG, HybridSearchRAG, HyDERAG

    VARIANTES = {
        "baseline":  BaselineRAG,
        "reranker":  RerankerRAG,
        "selfquery": SelfQueryRAG,
        "hybrid":    HybridSearchRAG,
        "hyde":      HyDERAG,
    }

    parser = argparse.ArgumentParser(description="Evaluar el retriever RAG")
    parser.add_argument("--k", type=int, nargs="+", default=[1, 3, 5],
                        help="Valores de k para evaluar (default: 1 3 5)")
    parser.add_argument("--variant", choices=list(VARIANTES.keys()), default="baseline",
                        help="Variante RAG a evaluar (default: baseline)")
    args = parser.parse_args()

    rag_instance = VARIANTES[args.variant]()
    evaluar(rag_instance=rag_instance, k_values=args.k)
