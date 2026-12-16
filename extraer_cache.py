"""Procesa solo MP4 completos en caché y omite los contenedores de audio sin imagen."""
import json
import random
from rapido import A, CACHE, ROOT, variables
import hashlib

if __name__ == '__main__':
    CACHE.mkdir(exist_ok=True)
    urls = (ROOT/'urls.txt').read_text().splitlines()
    random.Random(531).shuffle(urls)
    for url in reversed(urls):
        key = hashlib.sha1(url.encode()).hexdigest()[:10]
        f = A.CACHE/key/'video.mp4'
        out = CACHE/(key+'.json')
        if out.exists() or not f.exists():
            continue
        try:
            x = variables(f)
        except Exception as exc:
            print('sin datos',key,str(exc)[:100],flush=True)
            continue
        tmp = out.with_suffix('.part')
        tmp.write_text(json.dumps(x))
        tmp.replace(out)
        print(key,flush=True)
