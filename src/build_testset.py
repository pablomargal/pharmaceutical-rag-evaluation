"""
build_testset.py -- Generador automático de casos de test para evaluate.py

Lee PREGUNTAS_BASE (lista de dicts con pregunta, nombre_busqueda y seccion_tipo),
consulta la API REST de CIMA para resolver nregistro, nombre_esperado y seccion_esperada,
y vuelca el TEST_SET resultante como código Python listo para pegar en evaluate.py.

Uso:
    python src/build_testset.py

Salida:
    data/results/test_set_generado.py   (bloque TEST_SET listo para copiar)
    data/results/test_set_fallidos.json (entradas que no se pudieron resolver)
"""

import json
import os
import time
import requests

BASE_URL = "https://cima.aemps.es/cima/rest"
HEADERS = {"Accept": "application/json"}
PAUSA = 0.3  # segundos entre peticiones para no saturar la API

OUTPUT_OK  = "data/results/test_set_generado.py"
OUTPUT_ERR = "data/results/test_set_fallidos.json"


# ─────────────────────────────────────────────────────────
# LISTA DE PREGUNTAS BASE
# Campos:
#   pregunta       : texto de la consulta tal como la haría un usuario
#   nombre_busqueda: término a buscar en la API (/medicamentos?nombre=X)
#   seccion_tipo   : keyword para identificar la sección en el prospecto
# ─────────────────────────────────────────────────────────
PREGUNTAS_BASE = [
    # ── EFECTOS ADVERSOS (20) ─────────────────────────────
    {"pregunta": "¿Qué efectos adversos puede producir el ibuprofeno?",
     "nombre_busqueda": "ibuprofeno cinfa 600",      "seccion_tipo": "Posibles efectos adversos"},
    {"pregunta": "¿El lorazepam puede causar somnolencia y dependencia?",
     "nombre_busqueda": "lorazepam cinfa",           "seccion_tipo": "Posibles efectos adversos"},
    {"pregunta": "¿Cuáles son los efectos secundarios de la fluoxetina?",
     "nombre_busqueda": "fluoxetina normon",         "seccion_tipo": "Posibles efectos adversos"},
    {"pregunta": "¿Qué reacciones adversas puede provocar la azitromicina?",
     "nombre_busqueda": "azitromicina cinfa 500",    "seccion_tipo": "Posibles efectos adversos"},
    {"pregunta": "¿Qué efectos secundarios tiene el paracetamol?",
     "nombre_busqueda": "paracetamol cinfa 1 g",     "seccion_tipo": "Posibles efectos adversos"},
    {"pregunta": "¿El omeprazol puede causar dolor de cabeza?",
     "nombre_busqueda": "omeprazol cinfa 20",        "seccion_tipo": "Posibles efectos adversos"},
    {"pregunta": "¿Qué reacciones adversas produce el tramadol?",
     "nombre_busqueda": "tramadol cinfa 50",         "seccion_tipo": "Posibles efectos adversos"},
    {"pregunta": "¿Cuáles son los efectos adversos del alprazolam?",
     "nombre_busqueda": "alprazolam cinfa",           "seccion_tipo": "Posibles efectos adversos"},
    {"pregunta": "¿Qué efectos secundarios puede producir la metformina?",
     "nombre_busqueda": "metformina normon 850",     "seccion_tipo": "Posibles efectos adversos"},
    {"pregunta": "¿El enalapril puede causar tos seca?",
     "nombre_busqueda": "enalapril cinfa 10",        "seccion_tipo": "Posibles efectos adversos"},
    {"pregunta": "¿Qué efectos adversos tiene la atorvastatina?",
     "nombre_busqueda": "atorvastatina cinfa 10",    "seccion_tipo": "Posibles efectos adversos"},
    {"pregunta": "¿Puede el diazepam producir confusión mental?",
     "nombre_busqueda": "diazepam cinfa 5",          "seccion_tipo": "Posibles efectos adversos"},
    {"pregunta": "¿Qué efectos secundarios tiene la amoxicilina?",
     "nombre_busqueda": "amoxicilina cinfa 1000",    "seccion_tipo": "Posibles efectos adversos"},
    {"pregunta": "¿Qué reacciones adversas produce el ciprofloxacino?",
     "nombre_busqueda": "ciprofloxacino cinfa 500",  "seccion_tipo": "Posibles efectos adversos"},
    {"pregunta": "¿Cuáles son los efectos adversos del amlodipino?",
     "nombre_busqueda": "amlodipino cinfa 5",        "seccion_tipo": "Posibles efectos adversos"},
    {"pregunta": "¿La sertralina puede producir insomnio?",
     "nombre_busqueda": "sertralina cinfa 50",       "seccion_tipo": "Posibles efectos adversos"},
    {"pregunta": "¿Qué efectos secundarios tiene el lisinopril?",
     "nombre_busqueda": "lisinopril cinfa 5",        "seccion_tipo": "Posibles efectos adversos"},
    {"pregunta": "¿Puede el captopril causar mareos?",
     "nombre_busqueda": "captopril cinfa 25",        "seccion_tipo": "Posibles efectos adversos"},
    {"pregunta": "¿Qué reacciones adversas produce el metronidazol?",
     "nombre_busqueda": "metronidazol normon",   "seccion_tipo": "Posibles efectos adversos"},
    {"pregunta": "¿La atorvastatina puede provocar dolor muscular?",
     "nombre_busqueda": "atorvastatina normon 20",   "seccion_tipo": "Posibles efectos adversos"},

    # ── CONTRAINDICACIONES / PRECAUCIONES (20) ────────────
    {"pregunta": "¿Se puede tomar enalapril durante el embarazo?",
     "nombre_busqueda": "enalapril cinfa 10",        "seccion_tipo": "Qué necesita saber"},
    {"pregunta": "¿El tramadol tiene interacciones con antidepresivos?",
     "nombre_busqueda": "tramadol cinfa 50",         "seccion_tipo": "Qué necesita saber"},
    {"pregunta": "¿El alprazolam está contraindicado en pacientes con miastenia gravis?",
     "nombre_busqueda": "alprazolam cinfa",      "seccion_tipo": "Qué necesita saber"},
    {"pregunta": "¿Con qué medicamentos interactúa la atorvastatina?",
     "nombre_busqueda": "atorvastatina cinfa 10",    "seccion_tipo": "Qué necesita saber"},
    {"pregunta": "¿Puede tomarse ibuprofeno si se tiene insuficiencia renal?",
     "nombre_busqueda": "ibuprofeno cinfa 600",      "seccion_tipo": "Qué necesita saber"},
    {"pregunta": "¿El diazepam está contraindicado en pacientes con apnea del sueño?",
     "nombre_busqueda": "diazepam cinfa 5",          "seccion_tipo": "Qué necesita saber"},
    {"pregunta": "¿Puede tomarse amoxicilina si se es alérgico a la penicilina?",
     "nombre_busqueda": "amoxicilina cinfa 1000",    "seccion_tipo": "Qué necesita saber"},
    {"pregunta": "¿La fluoxetina interactúa con el litio?",
     "nombre_busqueda": "fluoxetina normon 20",      "seccion_tipo": "Qué necesita saber"},
    {"pregunta": "¿Está contraindicado el omeprazol en niños menores de un año?",
     "nombre_busqueda": "omeprazol cinfa 20",        "seccion_tipo": "Qué necesita saber"},
    {"pregunta": "¿Puede tomarse ciprofloxacino durante la lactancia?",
     "nombre_busqueda": "ciprofloxacino cinfa 500",  "seccion_tipo": "Qué necesita saber"},
    {"pregunta": "¿La metformina está contraindicada en insuficiencia hepática?",
     "nombre_busqueda": "metformina normon 850",     "seccion_tipo": "Qué necesita saber"},
    {"pregunta": "¿El amlodipino tiene interacciones con la simvastatina?",
     "nombre_busqueda": "amlodipino cinfa 5",        "seccion_tipo": "Qué necesita saber"},
    {"pregunta": "¿Puede tomarse lorazepam si se consume alcohol?",
     "nombre_busqueda": "lorazepam cinfa",           "seccion_tipo": "Qué necesita saber"},
    {"pregunta": "¿La sertralina está contraindicada con el tramadol?",
     "nombre_busqueda": "sertralina cinfa 50",       "seccion_tipo": "Qué necesita saber"},
    {"pregunta": "¿El lisinopril puede usarse durante el embarazo?",
     "nombre_busqueda": "lisinopril cinfa 5",        "seccion_tipo": "Qué necesita saber"},

    # ── POSOLOGÍA (20) ────────────────────────────────────
    {"pregunta": "¿Cuál es la dosis de amoxicilina recomendada para adultos?",
     "nombre_busqueda": "amoxicilina cinfa 1000",    "seccion_tipo": "Cómo tomar"},
    {"pregunta": "¿Cómo se debe tomar la metformina respecto a las comidas?",
     "nombre_busqueda": "metformina normon 850",     "seccion_tipo": "Cómo tomar"},
    {"pregunta": "¿Cuántas veces al día se administra el ciprofloxacino?",
     "nombre_busqueda": "ciprofloxacino cinfa 500",  "seccion_tipo": "Cómo tomar"},
    {"pregunta": "¿Cuál es la dosis inicial recomendada de sertralina para la depresión?",
     "nombre_busqueda": "sertralina cinfa 50",       "seccion_tipo": "Cómo tomar"},
    {"pregunta": "¿Cuál es la dosis máxima diaria de ibuprofeno para adultos?",
     "nombre_busqueda": "ibuprofeno cinfa 600",      "seccion_tipo": "Cómo tomar"},
    {"pregunta": "¿Cómo se debe tomar el omeprazol, antes o después de comer?",
     "nombre_busqueda": "omeprazol cinfa 20",        "seccion_tipo": "Cómo tomar"},
    {"pregunta": "¿Cuál es la dosis habitual de lorazepam para la ansiedad?",
     "nombre_busqueda": "lorazepam cinfa",           "seccion_tipo": "Cómo tomar"},
    {"pregunta": "¿Cómo se administra el tramadol en dolor intenso?",
     "nombre_busqueda": "tramadol cinfa 50",         "seccion_tipo": "Cómo tomar"},
    {"pregunta": "¿Cuál es la pauta de dosificación del enalapril en hipertensión?",
     "nombre_busqueda": "enalapril cinfa 10",        "seccion_tipo": "Cómo tomar"},
    {"pregunta": "¿Cómo se toma el alprazolam y con qué frecuencia?",
     "nombre_busqueda": "alprazolam cinfa",      "seccion_tipo": "Cómo tomar"},
    {"pregunta": "¿Cuánto tiempo debe tomarse la azitromicina?",
     "nombre_busqueda": "azitromicina cinfa 500",    "seccion_tipo": "Cómo tomar"},
    {"pregunta": "¿Cuál es la dosis de paracetamol recomendada para adultos?",
     "nombre_busqueda": "paracetamol cinfa 1 g",     "seccion_tipo": "Cómo tomar"},
    {"pregunta": "¿Cómo debe ajustarse la dosis de metformina en pacientes de edad avanzada?",
     "nombre_busqueda": "metformina normon 850",     "seccion_tipo": "Cómo tomar"},
    {"pregunta": "¿Cuándo se debe tomar la atorvastatina, por la mañana o por la noche?",
     "nombre_busqueda": "atorvastatina cinfa 10",    "seccion_tipo": "Cómo tomar"},
    {"pregunta": "¿Cuál es la dosis de lisinopril en insuficiencia cardíaca?",
     "nombre_busqueda": "lisinopril cinfa 5",        "seccion_tipo": "Cómo tomar"},

    # ── INDICACIONES (15) ─────────────────────────────────
    {"pregunta": "¿Para qué enfermedad está indicado el omeprazol?",
     "nombre_busqueda": "omeprazol cinfa 20",        "seccion_tipo": "para qué se utiliza"},
    {"pregunta": "¿Para qué patologías cardiovasculares se usa el lisinopril?",
     "nombre_busqueda": "lisinopril cinfa 5",        "seccion_tipo": "para qué se utiliza"},
    {"pregunta": "¿Para qué está indicado el amlodipino?",
     "nombre_busqueda": "amlodipino cinfa 5",        "seccion_tipo": "para qué se utiliza"},
    {"pregunta": "¿Para qué infecciones se usa la azitromicina?",
     "nombre_busqueda": "azitromicina cinfa 500",    "seccion_tipo": "para qué se utiliza"},
    {"pregunta": "¿Para qué trastornos psiquiátricos se indica la fluoxetina?",
     "nombre_busqueda": "fluoxetina normon 20",      "seccion_tipo": "para qué se utiliza"},
    {"pregunta": "¿Para qué se usa el tramadol?",
     "nombre_busqueda": "tramadol cinfa 50",         "seccion_tipo": "para qué se utiliza"},
    {"pregunta": "¿Para qué enfermedades se indica la metformina?",
     "nombre_busqueda": "metformina normon 850",     "seccion_tipo": "para qué se utiliza"},
    {"pregunta": "¿Para qué está indicado el lorazepam?",
     "nombre_busqueda": "lorazepam cinfa",           "seccion_tipo": "para qué se utiliza"},
    {"pregunta": "¿Para qué infecciones se utiliza el ciprofloxacino?",
     "nombre_busqueda": "ciprofloxacino cinfa 500",  "seccion_tipo": "para qué se utiliza"},
    {"pregunta": "¿Para qué se usa la sertralina?",
     "nombre_busqueda": "sertralina cinfa 50",       "seccion_tipo": "para qué se utiliza"},
    {"pregunta": "¿Para qué está indicado el enalapril?",
     "nombre_busqueda": "enalapril cinfa 10",        "seccion_tipo": "para qué se utiliza"},
    {"pregunta": "¿Para qué se utiliza el alprazolam?",
     "nombre_busqueda": "alprazolam cinfa",      "seccion_tipo": "para qué se utiliza"},
    {"pregunta": "¿Para qué se usa la atorvastatina?",
     "nombre_busqueda": "atorvastatina cinfa 10",    "seccion_tipo": "para qué se utiliza"},
    {"pregunta": "¿Para qué infecciones está indicada la amoxicilina?",
     "nombre_busqueda": "amoxicilina cinfa 1000",    "seccion_tipo": "para qué se utiliza"},
    {"pregunta": "¿Para qué está indicado el diazepam?",
     "nombre_busqueda": "diazepam cinfa 5",          "seccion_tipo": "para qué se utiliza"},

    # ── CONSERVACIÓN (10) ─────────────────────────────────
    {"pregunta": "¿Cómo se debe conservar el metronidazol?",
     "nombre_busqueda": "metronidazol normon 250",   "seccion_tipo": "Conservación"},
    {"pregunta": "¿Cuáles son las condiciones de almacenamiento del captopril?",
     "nombre_busqueda": "captopril cinfa 25",        "seccion_tipo": "Conservación"},
    {"pregunta": "¿A qué temperatura debe conservarse el ibuprofeno?",
     "nombre_busqueda": "ibuprofeno cinfa 600",      "seccion_tipo": "Conservación"},
    {"pregunta": "¿Cómo debe almacenarse el omeprazol?",
     "nombre_busqueda": "omeprazol cinfa 20",        "seccion_tipo": "Conservación"},
    {"pregunta": "¿Cuál es el periodo de validez del paracetamol tras apertura?",
     "nombre_busqueda": "paracetamol cinfa 1 g",     "seccion_tipo": "Conservación"},
    {"pregunta": "¿Cómo se debe conservar la amoxicilina?",
     "nombre_busqueda": "amoxicilina cinfa 1000",    "seccion_tipo": "Conservación"},
    {"pregunta": "¿A qué temperatura debe almacenarse el lorazepam?",
     "nombre_busqueda": "lorazepam cinfa",           "seccion_tipo": "Conservación"},
    {"pregunta": "¿Cómo deben conservarse los comprimidos de metformina?",
     "nombre_busqueda": "metformina normon 850",     "seccion_tipo": "Conservación"},
    {"pregunta": "¿Cuáles son las condiciones de conservación del enalapril?",
     "nombre_busqueda": "enalapril cinfa 10",        "seccion_tipo": "Conservación"},
    {"pregunta": "¿Cómo se conserva la azitromicina?",
     "nombre_busqueda": "azitromicina cinfa 500",    "seccion_tipo": "Conservación"},

    # ── COMPOSICIÓN / EXCIPIENTES (15) ────────────────────
    {"pregunta": "¿Qué contiene el diazepam además del principio activo?",
     "nombre_busqueda": "diazepam cinfa 5",          "seccion_tipo": "Contenido del envase"},
    {"pregunta": "¿Cuáles son los excipientes del paracetamol?",
     "nombre_busqueda": "paracetamol abamed 1 g",    "seccion_tipo": "Contenido del envase"},
    {"pregunta": "¿Qué componentes contiene el alprazolam?",
     "nombre_busqueda": "alprazolam cinfa",      "seccion_tipo": "Contenido del envase"},
    {"pregunta": "¿Qué excipientes contiene el omeprazol?",
     "nombre_busqueda": "omeprazol cinfa 20",        "seccion_tipo": "Contenido del envase"},
    {"pregunta": "¿Cuál es la composición completa del ibuprofeno 400 mg?",
     "nombre_busqueda": "ibuprofeno normon 400",     "seccion_tipo": "Contenido del envase"},
    {"pregunta": "¿Qué excipientes lleva la amoxicilina?",
     "nombre_busqueda": "amoxicilina cinfa 1000",    "seccion_tipo": "Contenido del envase"},
    {"pregunta": "¿Cuál es la composición del lorazepam?",
     "nombre_busqueda": "lorazepam cinfa",           "seccion_tipo": "Contenido del envase"},
    {"pregunta": "¿Qué contiene la fluoxetina además del principio activo?",
     "nombre_busqueda": "fluoxetina normon 20",      "seccion_tipo": "Contenido del envase"},
    {"pregunta": "¿Cuáles son los excipientes del enalapril?",
     "nombre_busqueda": "enalapril cinfa 10",        "seccion_tipo": "Contenido del envase"},
    {"pregunta": "¿Qué componentes tiene la sertralina?",
     "nombre_busqueda": "sertralina cinfa 50",       "seccion_tipo": "Contenido del envase"},
    {"pregunta": "¿Qué excipientes contiene la atorvastatina?",
     "nombre_busqueda": "atorvastatina cinfa 10",    "seccion_tipo": "Contenido del envase"},
    {"pregunta": "¿Cuál es la composición del metronidazol comprimidos?",
     "nombre_busqueda": "metronidazol normon",   "seccion_tipo": "Contenido del envase"},
    {"pregunta": "¿Qué contiene el amlodipino además del principio activo?",
     "nombre_busqueda": "amlodipino cinfa 5",        "seccion_tipo": "Contenido del envase"},
    {"pregunta": "¿Cuáles son los excipientes del ciprofloxacino?",
     "nombre_busqueda": "ciprofloxacino cinfa 500",  "seccion_tipo": "Contenido del envase"},
    {"pregunta": "¿Qué componentes tiene la metformina?",
     "nombre_busqueda": "metformina normon 850",     "seccion_tipo": "Contenido del envase"},

    # ── CONDUCCIÓN (10) ───────────────────────────────────
    # Respuesta derivable del metadato conduccion en la cabecera del contexto
    # y del texto de la sección "Qué necesita saber" (conducción y uso de máquinas)
    {"pregunta": "¿Afecta a la conducción el lorazepam?",
     "nombre_busqueda": "lorazepam cinfa",           "seccion_tipo": "Qué necesita saber"},
    {"pregunta": "¿Puedo conducir tomando diazepam?",
     "nombre_busqueda": "diazepam cinfa 5",          "seccion_tipo": "Qué necesita saber"},
    {"pregunta": "¿El tramadol afecta a la capacidad de conducir?",
     "nombre_busqueda": "tramadol cinfa 50",         "seccion_tipo": "Qué necesita saber"},
    {"pregunta": "¿Puede afectar el alprazolam a la conducción de vehículos?",
     "nombre_busqueda": "alprazolam cinfa",          "seccion_tipo": "Qué necesita saber"},
    {"pregunta": "¿La fluoxetina influye en la capacidad de conducir?",
     "nombre_busqueda": "fluoxetina normon 20",      "seccion_tipo": "Qué necesita saber"},
    {"pregunta": "¿Afecta el ciprofloxacino a la conducción?",
     "nombre_busqueda": "ciprofloxacino cinfa 500",  "seccion_tipo": "Qué necesita saber"},
    {"pregunta": "¿La metformina afecta a la conducción de vehículos?",
     "nombre_busqueda": "metformina normon 850",     "seccion_tipo": "Qué necesita saber"},
    {"pregunta": "¿Puedo conducir mientras tomo sertralina?",
     "nombre_busqueda": "sertralina cinfa 50",       "seccion_tipo": "Qué necesita saber"},
    {"pregunta": "¿El amlodipino afecta a la capacidad de conducir?",
     "nombre_busqueda": "amlodipino cinfa 5",        "seccion_tipo": "Qué necesita saber"},
    {"pregunta": "¿Puedo conducir si estoy tomando enalapril?",
     "nombre_busqueda": "enalapril cinfa 10",        "seccion_tipo": "Qué necesita saber"},

]


# ─────────────────────────────────────────────────────────
# RESOLUCIÓN VÍA API CIMA
# ─────────────────────────────────────────────────────────

def buscar_medicamento(nombre_busqueda):
    """Busca un medicamento por nombre en la API de CIMA y devuelve el primero
    que tenga prospecto segmentado disponible."""
    url = f"{BASE_URL}/medicamentos?nombre={requests.utils.quote(nombre_busqueda)}&pagina=1"
    try:
        res = requests.get(url, headers=HEADERS, timeout=15)
        if res.status_code != 200:
            return None
        data = res.json()
        for med in data.get("resultados", []):
            for doc in med.get("docs", []):
                if doc.get("tipo") == 2 and doc.get("secc"):
                    return med
    except Exception:
        return None
    return None


def obtener_secciones(nregistro):
    """Obtiene las secciones del prospecto segmentado para un nregistro."""
    url = f"{BASE_URL}/docSegmentado/contenido/2?nregistro={nregistro}"
    try:
        res = requests.get(url, headers=HEADERS, timeout=15)
        if res.status_code != 200:
            return []
        return res.json()
    except Exception:
        return []


def encontrar_seccion(secciones, seccion_tipo):
    """Busca la sección cuyo título contenga el keyword seccion_tipo (case-insensitive)."""
    keyword = seccion_tipo.lower()
    for sec in secciones:
        titulo = sec.get("titulo", "")
        if keyword in titulo.lower():
            return titulo
    return None


# ─────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────

def main():
    os.makedirs("data/results", exist_ok=True)

    resueltos = []
    fallidos  = []

    total = len(PREGUNTAS_BASE)
    for i, entrada in enumerate(PREGUNTAS_BASE, 1):
        pregunta        = entrada["pregunta"]
        nombre_busqueda = entrada["nombre_busqueda"]
        seccion_tipo    = entrada["seccion_tipo"]

        print(f"[{i:3d}/{total}] {nombre_busqueda} ...", end=" ", flush=True)

        # 1. Buscar medicamento
        med = buscar_medicamento(nombre_busqueda)
        if not med:
            print("ERROR: medicamento no encontrado")
            fallidos.append({**entrada, "error": "medicamento no encontrado"})
            time.sleep(PAUSA)
            continue

        nregistro     = med["nregistro"]
        nombre_comercial = med["nombre"]

        # 2. Obtener secciones del prospecto
        time.sleep(PAUSA)
        secciones = obtener_secciones(nregistro)
        if not secciones:
            print(f"ERROR: sin secciones (nreg={nregistro})")
            fallidos.append({**entrada, "error": "sin secciones", "nregistro": nregistro})
            time.sleep(PAUSA)
            continue

        # 3. Localizar la sección correcta
        seccion_titulo = encontrar_seccion(secciones, seccion_tipo)
        if not seccion_titulo:
            print(f"WARN: sección '{seccion_tipo}' no encontrada (nreg={nregistro})")
            fallidos.append({**entrada, "error": f"sección no encontrada",
                             "nregistro": nregistro, "secciones_disponibles":
                             [s.get("titulo") for s in secciones]})
            time.sleep(PAUSA)
            continue

        resueltos.append({
            "pregunta":         pregunta,
            "nregistro":        nregistro,
            "nombre_esperado":  nombre_comercial,
            "seccion_esperada": seccion_titulo,
            "seccion_tipo":     seccion_tipo,
        })
        print(f"OK  nreg={nregistro}  seccion='{seccion_titulo[:50]}'")
        time.sleep(PAUSA)

    # ── Escribir TEST_SET como código Python ──────────────
    categorias = {}
    for caso in resueltos:
        cat = caso["seccion_tipo"]
        categorias.setdefault(cat, []).append(caso)

    lineas = ["TEST_SET = ["]
    for cat, casos in categorias.items():
        lineas.append(f"    # {'─'*60}")
        lineas.append(f"    # {cat.upper()} ({len(casos)})")
        lineas.append(f"    # {'─'*60}")
        for caso in casos:
            lineas.append("    {")
            lineas.append(f'        "pregunta":         {json.dumps(caso["pregunta"], ensure_ascii=False)},')
            lineas.append(f'        "nregistro":        "{caso["nregistro"]}",')
            lineas.append(f'        "nombre_esperado":  {json.dumps(caso["nombre_esperado"], ensure_ascii=False)},')
            lineas.append(f'        "seccion_esperada": {json.dumps(caso["seccion_esperada"], ensure_ascii=False)},')
            lineas.append(f'        "seccion_tipo":     {json.dumps(caso["seccion_tipo"], ensure_ascii=False)},')
            lineas.append("    },")
    lineas.append("]")

    with open(OUTPUT_OK, "w", encoding="utf-8") as f:
        f.write("\n".join(lineas))

    if fallidos:
        with open(OUTPUT_ERR, "w", encoding="utf-8") as f:
            json.dump(fallidos, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*60}")
    print(f"Resueltos : {len(resueltos)}/{total}")
    print(f"Fallidos  : {len(fallidos)}/{total}")
    print(f"Salida OK : {OUTPUT_OK}")
    if fallidos:
        print(f"Fallidos  : {OUTPUT_ERR}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
