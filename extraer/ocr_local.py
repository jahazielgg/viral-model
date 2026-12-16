"""Completa el OCR de los videos en caché sin consultar la red."""
from lote import A, completar

if __name__ == "__main__":
    for archivo in sorted(A.CACHE.glob("*/rasgos.json")):
        if completar(archivo.parent, "", solo_local=True, repetir_ocr=True):
            print(archivo.parent.name, flush=True)
