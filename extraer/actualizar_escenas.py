"""Procesa las nuevas hojas hasta que el lote deja de crecer durante 15 minutos."""
import time
from escenas import procesar_hojas

if __name__ == '__main__':
    ultimo = time.monotonic()
    while time.monotonic()-ultimo < 900:
        if procesar_hojas():
            ultimo = time.monotonic()
        time.sleep(12)
