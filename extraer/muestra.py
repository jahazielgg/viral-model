"""Intercala videos pendientes de distintos tramos sin interferir con el lote principal."""
import hashlib
import random
import time
from pathlib import Path

import lote

if __name__ == '__main__':
    original = lote.A.CACHE
    lote.A.CACHE = lote.SALIDA/'temporal_muestra'
    urls = (original.parents[1]/'urls.txt').read_text().splitlines()
    rng = random.Random(417)
    tramos = [urls[i:i+25] for i in range(75,len(urls),25)]
    for t in tramos:
        rng.shuffle(t)
    for ronda in range(max(map(len,tramos))):
        for tramo in reversed(tramos):
            if ronda>=len(tramo):
                continue
            url = tramo[ronda]
            dest = original/hashlib.sha1(url.encode()).hexdigest()[:10]
            if dest.exists():
                continue
            try:
                c,_ = lote.procesar(url,'small',complementos=False)
                if not dest.exists():
                    c.rename(dest)
                    print('listo',dest.name,flush=True)
            except Exception as error:
                print('fallo',dest.name,str(error)[:180],flush=True)
            time.sleep(2)
