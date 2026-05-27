"""
preprocess.py — Limpieza de HTML y chunking de prospectos farmaceuticos.

Entrada:  data/raw/dataset_raw.json   (crudo de CIMA)
Salida:   data/processed/dataset_processed.json (limpio + chunks)
"""

import json
import re
import os
import html
from bs4 import BeautifulSoup
from tqdm import tqdm
from config import DATA_RAW, DATA_CLEAN, CHUNK_SIZE, CHUNK_OVERLAP, MIN_SECTION_LENGTH


def limpiar_html(raw_html):
    """Convierte HTML crudo de un prospecto CIMA a texto plano limpio."""
    if not raw_html:
        return ""
    texto = html.unescape(raw_html)
    soup = BeautifulSoup(texto, 'html.parser')
    for tag in soup(["style", "script", "img"]):
        tag.decompose()
    texto_limpio = soup.get_text(separator=' ')
    texto_limpio = texto_limpio.replace('\xa0', ' ')
    texto_limpio = re.sub(r'\s+', ' ', texto_limpio).strip()
    return texto_limpio


def dividir_en_chunks(texto, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP):
    """Divide texto en chunks con solapamiento, cortando en puntos naturales."""
    if len(texto) <= chunk_size:
        return [texto]

    chunks = []
    inicio = 0
    while inicio < len(texto):
        fin = inicio + chunk_size
        if fin < len(texto):
            punto_corte = texto.rfind('. ', inicio, fin)
            if punto_corte == -1 or punto_corte <= inicio:
                punto_corte = texto.rfind(' ', inicio, fin)
            if punto_corte > inicio:
                fin = punto_corte + 1
        chunk = texto[inicio:fin].strip()
        if chunk:
            chunks.append(chunk)

        # Asegurar que inicio SIEMPRE avanza
        nuevo_inicio = fin - chunk_overlap
        if nuevo_inicio <= inicio:
            nuevo_inicio = fin
        inicio = nuevo_inicio
    return chunks


def procesar_medicamento(med):
    """Procesa un medicamento: limpia HTML y genera chunks."""
    secciones_out = []
    n_sec = 0
    n_desc = 0
    n_ch = 0

    for seccion in med.get('secciones', []):
        texto_limpio = limpiar_html(seccion.get('contenido', ''))
        if len(texto_limpio) < MIN_SECTION_LENGTH:
            n_desc += 1
            continue
        n_sec += 1
        chunks = dividir_en_chunks(texto_limpio)
        n_ch += len(chunks)
        secciones_out.append({
            "titulo": seccion.get('titulo', ''),
            "contenido_limpio": texto_limpio,
            "chunks": chunks,
            "num_chunks": len(chunks)
        })

    return {
        "nregistro": med.get('nregistro'),
        "nombre": med.get('nombre'),
        "atc_rama": med.get('atc_rama'),
        "atc_completo": med.get('atc_completo'),
        "metadatos_api": med.get('metadatos_api', {}),
        "secciones": secciones_out
    }, n_sec, n_desc, n_ch


def preprocesar():
    """
    Pipeline: carga dataset crudo, procesa cada medicamento y lo escribe
    inmediatamente al archivo de salida (sin acumular todo en memoria).
    """
    print("Cargando dataset desde: %s" % DATA_RAW)

    with open(DATA_RAW, 'r', encoding='utf-8') as f:
        dataset = json.load(f)

    total_meds = len(dataset)
    print("Total medicamentos: %d" % total_meds)

    os.makedirs(os.path.dirname(DATA_CLEAN), exist_ok=True)

    total_sec = 0
    total_ch = 0
    total_desc = 0

    # Escribir por streaming: un medicamento a la vez
    with open(DATA_CLEAN, 'w', encoding='utf-8') as f_out:
        f_out.write('[\n')

        for idx, med in enumerate(tqdm(dataset, desc="Preprocesando", unit="med")):
            med_proc, ns, nd, nc = procesar_medicamento(med)
            total_sec += ns
            total_desc += nd
            total_ch += nc

            if idx > 0:
                f_out.write(',\n')
            json.dump(med_proc, f_out, ensure_ascii=False)

        f_out.write('\n]')

    # Liberar dataset crudo
    del dataset

    tam = os.path.getsize(DATA_CLEAN) / 1e6
    print("\n" + "=" * 50)
    print("COMPLETADO")
    print("=" * 50)
    print("  Medicamentos:      %d" % total_meds)
    print("  Secciones validas: %d" % total_sec)
    print("  Descartadas:       %d" % total_desc)
    print("  Chunks generados:  %d" % total_ch)
    print("  Chunk/Overlap:     %d / %d" % (CHUNK_SIZE, CHUNK_OVERLAP))
    print("  Tamano salida:     %.0f MB" % tam)
    print("  Guardado en: " + DATA_CLEAN)


if __name__ == "__main__":
    preprocesar()
