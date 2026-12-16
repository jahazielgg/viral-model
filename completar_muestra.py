"""Adelanta las descargas pendientes desde el final de la cola aleatoria."""
import hashlib
import random
from rapido import A, ROOT, OUT, obtener

if __name__ == '__main__':
    urls=(ROOT/'urls.txt').read_text().splitlines()
    random.Random(531).shuffle(urls)
    for url in reversed(urls):
        key=hashlib.sha1(url.encode()).hexdigest()[:10]
        if (A.CACHE/key).exists():
            continue
        if (OUT/'descarga_senales'/key).exists():
            break
        try:
            obtener(url,key)
            print('listo',key,flush=True)
        except Exception as error:
            print('omitido',key,str(error)[:180],flush=True)
