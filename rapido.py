"""Rasgos de señal sin transcripción. Descarga pública con caché compartida y publicación atómica."""
import hashlib
import json
import random
import subprocess
import time
from pathlib import Path

import numpy as np

from extraer import analizar as A
from modelo import ROOT, OUT

CACHE = OUT/'senales'


def flujo(path, opciones):
    return subprocess.check_output([A.FFMPEG,'-v','error','-threads','2','-i',str(path),*opciones,'pipe:1'])


def variables(path):
    dur = A.duracion(path)
    raw = flujo(path,['-an','-vf',"fps=6,scale=54:96:flags=fast_bilinear",'-pix_fmt','rgb24','-f','rawvideo'])
    f = np.frombuffer(raw,np.uint8).reshape(-1,96,54,3).astype('float32')/255
    if len(f)<3:
        raise ValueError('Sin cuadros suficientes')
    x = dict(duracion_s=dur)
    for zona,frames in [('inicio',f[:12]),('cuerpo',f),('final',f[-12:])]:
        gris = frames.mean(axis=3)
        mov = np.abs(np.diff(gris,axis=0)).mean(axis=(1,2))
        luz = gris.mean(axis=(1,2))
        bordes = np.abs(np.diff(gris,axis=2))
        a = dict(brillo=luz.mean(),contraste=gris.std(axis=(1,2)).mean(),
            color=np.ptp(frames,axis=3).mean(),movimiento=mov.mean(),
            variacion_movimiento=mov.std(),pico=np.quantile(mov,.95),
            cortes=np.mean(mov>.18),inmovil=np.mean(mov<.012),
            detalle=bordes.mean(),variacion_luz=luz.std(),
            centro=bordes[:,32:64,12:42].mean(),zona_superior=bordes[:,:24].mean(),
            zona_inferior=bordes[:,72:].mean(),rojo=frames[:,:,:,0].mean()-frames[:,:,:,2].mean())
        x.update({zona+'_'+k:v for k,v in a.items()})
    x['diferencia_extremos'] = np.abs(f[0]-f[-1]).mean()
    x['cambio_ritmo'] = x['inicio_movimiento']-x['cuerpo_movimiento']
    audio = flujo(path,['-vn','-ar','8000','-ac','1','-f','s16le']) if A.run([A.FFPROBE,'-v','error','-select_streams','a','-show_entries','stream=index','-of','csv=p=0',str(path)]).stdout.strip() else b''
    pcm = np.frombuffer(audio,np.int16).astype('float32')/32768
    pcm = pcm[:len(pcm)//320*320].reshape(-1,320)
    if not len(pcm):
        pcm = np.zeros((1,320))
    for zona,onda in [('gancho',pcm[:50]),('global',pcm)]:
        db = 10*np.log10((onda**2).mean(axis=1)+1e-9)
        espectro = np.abs(np.fft.rfft(onda,axis=1)).mean(axis=0)
        espectro /= espectro.sum()+1e-9
        a = dict(volumen=db.mean(),dinamica=db.std(),silencio=np.mean(db<-42),
                 graves=espectro[:10].sum(),medios=espectro[10:80].sum(),
                 entropia=-np.sum(espectro*np.log(espectro+1e-10)),
                 variacion=np.abs(np.diff(db)).mean() if len(db)>1 else 0)
        x.update({zona+'_'+k:v for k,v in a.items()})
    return {k:float(v) for k,v in x.items()}


def obtener(url,key):
    c = A.CACHE/key
    if (c/'video.mp4').exists():
        return c/'video.mp4'
    if c.exists() or (OUT/'temporal_muestra'/key).exists():
        return None
    tmp = OUT/'descarga_senales'/key
    tmp.mkdir(exist_ok=True,parents=True)
    try:
        path,meta = A.descargar(url,tmp)
    finally:
        time.sleep(2)
    (tmp/'origen.json').write_text(json.dumps(meta))
    if not c.exists():
        tmp.rename(c)
        return c/'video.mp4'
    return path


if __name__ == '__main__':
    CACHE.mkdir(exist_ok=True)
    urls = (ROOT/'urls.txt').read_text().splitlines()
    random.Random(531).shuffle(urls)
    for url in urls:
        key = hashlib.sha1(url.encode()).hexdigest()[:10]
        out = CACHE/(key+'.json')
        if out.exists():
            continue
        try:
            path = obtener(url,key)
            if path:
                x = variables(path)
                out.write_text(json.dumps(x))
                print('datos',key,flush=True)
        except Exception as exc:
            print('omitido',key,str(exc)[:180],flush=True)
