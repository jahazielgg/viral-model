"""Muestreo visual uniforme para comparar MP4 sin depender de la transcripción."""
import json
import time

import cv2
import numpy as np
from PIL import Image

from extraer.escenas import objetos, ocrmac
from rapido import A, OUT


def extraer_lectura(path):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n<2:
        raise ValueError('Video sin cuadros')
    indices = [min(n-1,int(s*fps)) for s in (.15,.65,1.15,1.65)]
    indices.extend(int((n-1)*t) for t in (.25,.5,.75,.94))
    frames = []
    try:
        for i in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES,i)
            ok,frame = cap.read()
            if not ok:
                raise ValueError('Fallo de lectura de cuadro')
            frames.append(cv2.cvtColor(cv2.resize(frame,(270,480)),cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    def describir(frames):
        hoja = Image.fromarray(np.vstack([np.hstack(frames[:2]),np.hstack(frames[2:])]))
        ocr = ocrmac.OCR(hoja,language_preference=['es-ES','en-US']).recognize()
        palabras = list(dict.fromkeys(t for t,conf,_ in ocr if conf>=.5))
        return dict(texto=palabras,cuadros=[objetos(Image.fromarray(f)) for f in frames])
    return dict(inicio=describir(frames[:4]),video=describir(frames[4:]))


if __name__ == '__main__':
    dest = OUT/'lecturas'
    dest.mkdir(exist_ok=True)
    ultimo = time.monotonic()
    fallos = set()
    while time.monotonic()-ultimo < 420:
        pendientes = sorted(A.CACHE.glob('*/video.mp4'))
        for p in pendientes:
            out = dest/(p.parent.name+'.json')
            if out.exists() or p in fallos:
                continue
            try:
                datos = extraer_lectura(p)
                out.write_text(json.dumps(datos,ensure_ascii=False))
                print('listo',p.parent.name,flush=True)
            except Exception as e:
                print('error',p.parent.name,str(e)[:180],flush=True)
                fallos.add(p)
            ultimo = time.monotonic()
        time.sleep(10)
