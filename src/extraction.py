import requests
import json
import time
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

BASE_URL = "https://cima.aemps.es/cima/rest"
HEADERS = {'Accept': 'application/json'}

ARCHIVO_SALIDA = "data/raw/dataset_raw.json"
GUARDADO_CADA = 100       # Guardar progreso cada N medicamentos nuevos
MAX_WORKERS = 8           # Peticiones concurrentes (respetuoso con la API)
PAUSA_ENTRE_PAGINAS = 0.2 # Segundos entre páginas del listado


# ─────────────────────────────────────────────────────────
# FUNCIONES AUXILIARES
# ─────────────────────────────────────────────────────────

def peticion_con_reintentos(url, max_reintentos=3, headers=None):
    """Petición HTTP con reintentos y backoff exponencial."""
    for intento in range(max_reintentos):
        try:
            res = requests.get(url, headers=headers, timeout=20)
            if res.status_code == 200:
                return res
            if res.status_code == 429:
                espera = 2 ** (intento + 1)
                print(f"  [WAIT] Rate limited. Esperando {espera}s...")
                time.sleep(espera)
                continue
            return None
        except requests.exceptions.RequestException:
            if intento < max_reintentos - 1:
                time.sleep(1 * (intento + 1))
            continue
    return None


def cargar_progreso():
    """Carga dataset existente para reanudar la extracción."""
    if os.path.exists(ARCHIVO_SALIDA):
        try:
            with open(ARCHIVO_SALIDA, 'r', encoding='utf-8') as f:
                dataset = json.load(f)
            registros = {med['nregistro'] for med in dataset}
            print(f"Progreso anterior: {len(dataset)} medicamentos cargados.")
            return dataset, registros
        except (json.JSONDecodeError, KeyError):
            print("Archivo corrupto. Empezando desde cero.")
    return [], set()


def guardar_dataset(dataset):
    """Guarda el dataset en disco."""
    os.makedirs(os.path.dirname(ARCHIVO_SALIDA), exist_ok=True)
    with open(ARCHIVO_SALIDA, 'w', encoding='utf-8') as f:
        json.dump(dataset, f, ensure_ascii=False, indent=4)


def tiene_prospecto_segmentado(med):
    """Pre-filtro: comprueba si tiene prospecto segmentado (tipo 2, secc=true)."""
    for doc in med.get('docs', []):
        if doc.get('tipo') == 2 and doc.get('secc'):
            return True
    return False


def extraer_rama_atc(med_listado):
    """Extrae la letra de rama ATC del campo nombre o nregistro."""
    # Se calculará después con los detalles completos
    return ""


# ─────────────────────────────────────────────────────────
# PROCESAMIENTO CONCURRENTE DE MEDICAMENTOS
# ─────────────────────────────────────────────────────────

def procesar_medicamento(nreg):
    """Obtiene detalles + secciones de un medicamento. Retorna dict o None."""
    # 1. Detalles completos
    res_det = peticion_con_reintentos(f"{BASE_URL}/medicamento?nregistro={nreg}")
    if not res_det:
        return None
    detalles = res_det.json()

    # 2. Código ATC
    atcs = detalles.get('atcs', [])
    atc_completo = atcs[0].get('codigo', '') if atcs else ''
    atc_rama = atc_completo[0] if atc_completo else '?'

    # 3. Secciones del prospecto segmentado
    url_sec = f"{BASE_URL}/docSegmentado/contenido/2?nregistro={nreg}"
    res_sec = peticion_con_reintentos(url_sec, headers=HEADERS)
    if not res_sec:
        return None

    try:
        secciones = res_sec.json()
    except json.JSONDecodeError:
        return None

    if not isinstance(secciones, list) or len(secciones) == 0:
        return None

    return {
        "nregistro": nreg,
        "nombre": detalles.get('nombre'),
        "atc_rama": atc_rama,
        "atc_completo": atc_completo,
        "metadatos_api": {
            "receta": detalles.get('receta'),
            "conduccion": detalles.get('conduc'),
            "principios_activos": detalles.get('principiosActivos', []),
            "excipientes": detalles.get('excipientes', [])
        },
        "secciones": secciones
    }


# ─────────────────────────────────────────────────────────
# FUNCIÓN PRINCIPAL
# ─────────────────────────────────────────────────────────

def extraer_todos_los_prospectos():
    dataset_final, registros_ya = cargar_progreso()
    total_extraidos = len(dataset_final)
    nuevos_sin_guardar = 0

    # 1. Descubrir total de medicamentos con la primera petición
    print("\nConsultando total de medicamentos en CIMA...")
    res_inicial = peticion_con_reintentos(f"{BASE_URL}/medicamentos?pagina=1")
    if not res_inicial:
        print("[ERROR] No se pudo conectar con la API de CIMA.")
        return

    data_inicial = res_inicial.json()
    total_filas = data_inicial.get('totalFilas', 0)
    tamanio_pagina = data_inicial.get('tamanioPagina', 200)
    total_paginas = (total_filas + tamanio_pagina - 1) // tamanio_pagina

    print(f"Total en CIMA: {total_filas} medicamentos en {total_paginas} paginas")
    print(f"Ya extraidos: {total_extraidos}")
    print(f"Workers concurrentes: {MAX_WORKERS}\n")

    # 2. Recorrer todas las páginas
    for pagina in range(1, total_paginas + 1):
        # Obtener página del listado
        if pagina == 1:
            data = data_inicial  # Ya la tenemos
        else:
            res = peticion_con_reintentos(f"{BASE_URL}/medicamentos?pagina={pagina}")
            if not res:
                print(f"  [ERROR] Error en pagina {pagina}. Saltando...")
                continue
            data = res.json()

        meds_en_pagina = data.get('resultados', [])
        if not meds_en_pagina:
            continue

        # Pre-filtrar: solo candidatos con prospecto segmentado y no ya descargados
        candidatos = []
        for med in meds_en_pagina:
            nreg = med.get('nregistro')
            if nreg and nreg not in registros_ya and tiene_prospecto_segmentado(med):
                candidatos.append(nreg)

        if not candidatos:
            print(f"  Pag {pagina}/{total_paginas} -- sin candidatos nuevos. "
                  f"(Total: {total_extraidos})")
            continue

        # Procesar candidatos en paralelo
        resultados_pagina = 0
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futuros = {
                executor.submit(procesar_medicamento, nreg): nreg
                for nreg in candidatos
            }
            for futuro in as_completed(futuros):
                resultado = futuro.result()
                if resultado:
                    nreg = resultado['nregistro']
                    dataset_final.append(resultado)
                    registros_ya.add(nreg)
                    total_extraidos += 1
                    nuevos_sin_guardar += 1
                    resultados_pagina += 1

                    # Guardado parcial periódico
                    if nuevos_sin_guardar >= GUARDADO_CADA:
                        guardar_dataset(dataset_final)
                        print(f"  Guardado: {total_extraidos} medicamentos.")
                        nuevos_sin_guardar = 0

        porcentaje = (total_extraidos / total_filas) * 100 if total_filas else 0
        print(f"  Pag {pagina}/{total_paginas} -- "
              f"+{resultados_pagina} nuevos | "
              f"Total: {total_extraidos} ({porcentaje:.1f}%)")

        # Pausa entre páginas para no saturar la API
        time.sleep(PAUSA_ENTRE_PAGINAS)

    # 3. Guardado final
    guardar_dataset(dataset_final)

    print(f"\n{'='*60}")
    print(f"Extraccion completada")
    print(f"Total: {len(dataset_final)} medicamentos en {ARCHIVO_SALIDA}")
    print(f"{'='*60}")

    # Resumen por rama ATC
    resumen = {}
    for med in dataset_final:
        rama = med.get('atc_rama', '?')
        resumen[rama] = resumen.get(rama, 0) + 1
    print("\nDistribucion por rama ATC:")
    for letra in sorted(resumen.keys()):
        print(f"  {letra}: {resumen[letra]}")


if __name__ == "__main__":
    try:
        extraer_todos_los_prospectos()
    except KeyboardInterrupt:
        print("\n\nExtraccion interrumpida por el usuario.")
        print("El progreso parcial ya fue guardado automáticamente.")
        print("Vuelve a ejecutar para reanudar.")
