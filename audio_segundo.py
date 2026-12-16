"""RMS sobre ventanas fijas de 8.000 muestras mono, ajenas a los paquetes del contenedor."""
import json
import subprocess
import numpy as np
from rapido import flujo, OUT
from secuencias import rutas


def volumen(path):
    pcm=np.frombuffer(flujo(path,['-vn','-ar','8000','-ac','1','-f','s16le']),np.int16)
    return [float(10*np.log10(np.mean((pcm[i:i+8000].astype(float)/32768)**2)+1e-9)) for i in range(0,len(pcm),8000)]


def asignar(rows,db):
    for r in rows:
        r['db']=db[r['t']] if r['t']<len(db) else -90.


def obtener(path):
    dest=OUT/'db_audio'/(path.parent.name+'.json')
    dest.parent.mkdir(exist_ok=True)
    if dest.exists():
        return json.loads(dest.read_text())
    db=volumen(path)
    tmp=dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(db))
    tmp.replace(dest)
    return db


if __name__=='__main__':
    for video in rutas():
        try:
            print(video.parent.name,len(obtener(video)),flush=True)
        except subprocess.CalledProcessError:
            print('audio ausente',video.parent.name,flush=True)
