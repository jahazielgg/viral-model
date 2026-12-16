"""Describe hojas locales en orden con Apple Vision, sin leer metadatos sociales."""
import json
from pathlib import Path

import Vision
from PIL import Image
from ocrmac import ocrmac
from ocrmac.ocrmac import pil2buf


def objetos(im):
    req = Vision.VNClassifyImageRequest.alloc().init()
    handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(pil2buf(im), None)
    ok, err = handler.performRequests_error_([req], None)
    if not ok:
        raise RuntimeError(str(err))
    return [str(x.identifier()) for x in req.results()[:5] if x.confidence() >= .15]


def leer(path, cols, rows):
    im = Image.open(path).convert('RGB')
    w,h = im.width//cols,im.height//rows
    cuadros = []
    for y in range(rows):
        for x in range(cols):
            frame = im.crop((x*w,y*h,(x+1)*w,(y+1)*h))
            if max(frame.getextrema()[0]) > 5:
                cuadros.append(objetos(frame))
    texto = ocrmac.OCR(im, language_preference=['es-ES','en-US']).recognize()
    return {'cuadros':cuadros,'texto':list(dict.fromkeys(t for t,c,_ in texto if c >= .5))}


def procesar_hojas():
    n = 0
    root = Path(__file__).resolve().parents[1]
    dest = root/'salida'/'escenas'
    dest.mkdir(parents=True,exist_ok=True)
    for hoja in sorted((root/'extraer'/'.cache').glob('*/hoja.jpg')):
        salida = dest/(hoja.parent.name+'.json')
        if salida.exists() or not (hoja.parent/'hook.jpg').exists():
            continue
        datos = {'inicio':leer(hoja.parent/'hook.jpg',3,2),'video':leer(hoja,6,5)}
        salida.write_text(json.dumps(datos,ensure_ascii=False))
        n += 1
        print(hoja.parent.name,flush=True)
    return n


if __name__ == '__main__':
    procesar_hojas()
