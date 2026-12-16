"""Mediciones temporales y semánticas a partir de contenido local, sin estadísticas."""
import json
import re
import time
from functools import lru_cache
from itertools import groupby
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from modelo import ROOT, OUT

CONCEPTOS = {
    'problema': ['Me cuesta organizarme y pierdo mucho tiempo. Este error te cuesta dinero.',
                 'Struggling with this problem? This mistake wastes time or money.'],
    'promesa': ['Te enseño cómo conseguir este resultado en pocos pasos y ahorrar tiempo.',
                'Here is a simple way to do this faster. Learn how to get this result.'],
    'instruccion': ['Paso uno. Abre los ajustes, selecciona esta opción y escribe lo siguiente.',
                    'First open the app, click here, then choose this option and type this.'],
    'resultado': ['Este es el resultado final. Mira la diferencia entre el antes y el después.',
                  'Here is what I got. These are the results, before and after.'],
    'recurso': ['Descarga la plantilla, guía o lista de herramientas. Úsala cuando la necesites.',
                'Download the template, checklist or useful resources for later.'],
    'sorpresa': ['Descubrí algo inesperado que casi nadie conoce. Este truco me sorprendió.',
                 'I just discovered a hidden feature. I did not expect this to happen.'],
    'debate': ['No estoy de acuerdo. ¿Tú qué opinas? ¿Cuál elegirías?',
               'I disagree. What do you think? Which one would you pick?'],
    'personal': ['Esta es mi historia. Así me sentí cuando me pasó esto.',
                 'Here is my story and how I felt when this happened to me.'],
    'llamada': ['Guarda este video, compártelo con un amigo y escribe en los comentarios.',
                'Save this video, send it to a friend or comment below.']
}


def limpiar(texto):
    texto=re.sub(r'@[\w.]+|https?://\S+',' ',texto.lower())
    return ' '.join(re.findall(r'[^\W_]{2,}',texto,flags=re.UNICODE))


def normalizar(x):
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-9)


class Significado:
    def __init__(self):
        opciones=ort.SessionOptions()
        opciones.intra_op_num_threads=2
        opciones.inter_op_num_threads=1
        self.modelo=ort.InferenceSession(str(OUT/'minilm/model.onnx'),opciones,providers=['CPUExecutionProvider'])
        self.tok=Tokenizer.from_file(str(OUT/'minilm/tokenizer.json'))
        self.tok.enable_truncation(max_length=96)
        self.tok.enable_padding(pad_id=1,pad_token='<pad>')
        protos=self.codificar([t for par in CONCEPTOS.values() for t in par])
        self.protos=normalizar(protos.reshape(len(CONCEPTOS),2,-1).mean(1))

    def codificar(self,textos):
        valores=[]
        for i in range(0,len(textos),8):
            batch=self.tok.encode_batch(textos[i:i+8])
            ids=np.array([v.ids for v in batch],dtype=np.int64)
            mask=np.array([v.attention_mask for v in batch],dtype=np.int64)
            vec=self.modelo.run(None,dict(input_ids=ids,attention_mask=mask,token_type_ids=np.zeros_like(ids)))[0]
            valores.append((vec*mask[:,:,None]).sum(1)/mask.sum(1)[:,None])
        return normalizar(np.vstack(valores))

    def interpretar(self,registros):
        # Los textos repetidos en un bloque de tres segundos se leen una sola vez.
        bloques=[]
        for i in range(0,len(registros),3):
            parte=registros[i:i+3]
            voz=' '.join(r.get('voz','') for r in parte)
            lineas=list(dict.fromkeys(limpiar(linea) for r in parte for linea in r['texto']))
            texto=limpiar(voz+' '+' '.join(lineas))
            bloques.append(texto if len(texto.split())>=2 else '')
        unicos=list(dict.fromkeys(t for t in bloques if t))
        if unicos:
            vectores=self.codificar(unicos)
            cache=dict(zip(unicos,vectores))
        else:
            cache={}
        matriz=np.array([cache.get(t,np.zeros(384)) for t in bloques])
        sim=matriz@self.protos.T
        # La fuerza es similitud coseno, nunca una probabilidad de reacción.
        for i,r in enumerate(registros):
            fila=sim[i//3]
            r['concepto']=list(CONCEPTOS)[int(fila.argmax())] if fila.max()>=.30 else ''
            r['afinidad']=round(float(fila.max()),3)
        validos=np.array([bool(t) for t in bloques])
        x={'texto_interpretable':validos.mean()}
        for j,k in enumerate(CONCEPTOS):
            x['sem_'+k]=np.max(sim[:,j])
        x['promesa_inicio']=sim[0,:2].max()
        x['instruccion_inicio']=sim[0,2]
        x['llamada_cierre']=sim[-1,-1]
        x['resultado_cierre']=sim[-1,3]
        x['utilidad_sostenida']=np.mean(sim[:,2:5].max(axis=1)>.35)
        util=np.flatnonzero(sim[:,2:5].max(axis=1)>.35)
        x['espera_utilidad']=util[0]/len(sim) if len(util) else 1.
        x['promesa_y_resultado']=max(0,sim[0,1])*max(0,sim[:,3].max())
        cambios=(matriz[:-1]*matriz[1:]).sum(1)[validos[:-1]&validos[1:]]
        x['cambio_semantico']=float(1-cambios.mean()) if len(cambios) else 0
        x['continuidad_inicio_fin']=matriz[0]@matriz[-1] if len(sim)>1 else 0
        return x


def evolucion(rows):
    if not rows or [r['t'] for r in rows]!=sorted(set(r['t'] for r in rows)):
        raise ValueError('Secuencia inválida')
    db=np.array([r['db'] for r in rows])
    mov=np.array([r['cambio'] for r in rows])
    luz=np.array([r['luz'] for r in rows])
    n=len(rows)
    inter=int(max(1,n//3))
    pantalla=np.array([bool(set(r['objetos'])&{'computer','consumer_electronics','screen','screenshot','document','laptop'}) for r in rows])
    cara=np.array([bool(set(r['objetos'])&{'people','adult','face','person'}) for r in rows])
    texto=[set(limpiar(' '.join(r['texto'])).split()) for r in rows]
    palabras=np.array([len(t) for t in texto])
    nuevo=np.array([len(t-set().union(*texto[max(i-3,0):i])) for i,t in enumerate(texto)])
    pausa=db<max(-55,np.percentile(db,85)-20)
    giro=mov>.145
    salto=np.abs(np.diff(db,prepend=db[0]))>6
    def racha(mask):
        return max([len(list(v)) for k,v in groupby(mask) if k] or [0])/n
    def primera(mask):
        return np.argmax(mask)/n if mask.any() else 1.
    x=dict(
        **{'ritmo_s'+str(i):mov[i] if i<n else 0 for i in (1,2,3)},
        espera_texto=primera(palabras>1), espera_pantalla=primera(pantalla),
        espera_cambio=primera(giro), tiempo_pico_visual=np.argmax(mov)/n,
        palabras_nuevas_inicio=nuevo[:3].sum(), renovacion_texto=nuevo.mean(),
        texto_denso=np.mean(palabras>=9), persistencia_texto=racha(palabras>=2),
        texto_sin_cambio=racha((nuevo==0)&(palabras>0)), ritmo_lectura_p90=np.quantile(nuevo,.9),
        silencio_inicial=pausa[:3].mean(),pausa_maxima=racha(pausa),
        quietud_maxima=racha(mov<.04),sin_estimulo=racha((mov<.04)&pausa&(nuevo==0)),
        contraste_volumen=db[:inter].mean()-db[-inter:].mean(),
        contraste_movimiento=mov[-inter:].mean()-mov[:inter].mean(),
        ritmo_medio=mov[inter:2*inter].mean() if n>inter else 0.,
        contraste_luz=luz[-inter:].mean()-luz[:inter].mean(),
        entrada_pantalla=np.mean(pantalla[inter:]) if n>inter else 0.,
        persona_a_demo=float(cara[:3].any() and pantalla[3:].any()),
        cambio_objetos=np.mean(pantalla[1:]!=pantalla[:-1]) if n>1 else 0.,
        sincronizacion_av=np.mean(salto&giro),cortes_con_texto=np.mean(giro&(nuevo>=2)),
        pausas_con_texto=np.mean(pausa&(nuevo>=2)),cierre_estatico=mov[-3:].mean(),
        reiteracion_texto=len(texto[0]&texto[-1])/max(1,len(texto[0]|texto[-1])))
    return x


def alinear(rows,ficha):
    por_t={r['t']:r for r in rows}
    for segmento in ficha['transcripcion']['segmentos']:
        for ini,fin,palabra in segmento['palabras']:
            r=por_t.get(int(ini))
            if r is not None:
                r['voz']=(r.get('voz','')+' '+palabra).strip()


def generar(rows,modelo,ficha=None):
    if ficha:
        alinear(rows,ficha)
    x=evolucion(rows)
    x.update(modelo.interpretar(rows))
    if ficha:
        conteo=np.array([len(r.get('voz','').split()) for r in rows])
        x.update(habla_inicio=conteo[:3].sum(),habla_segundo=conteo.mean(),
                 habla_variacion=conteo.std(),habla_cierre=conteo[-3:].sum())
    return {k:float(v) for k,v in x.items()}


if __name__=='__main__':
    modelo=Significado()
    corte=set(json.loads((OUT/'voz_corte.json').read_text()))
    for carpeta in ['contenido','contenido_voz','lineas']:
        (OUT/carpeta).mkdir(exist_ok=True)
    ultimo=time.monotonic()
    while True:
        for archivo in sorted((OUT/'serie').glob('*.json')):
            key=archivo.stem
            dest=OUT/'contenido'/archivo.name
            if dest.exists():
                continue
            rows=json.loads(archivo.read_text())
            from audio_segundo import asignar,obtener
            asignar(rows,obtener(ROOT/'extraer/.cache'/key/'video.mp4'))
            x=generar(rows,modelo)
            if key in corte:
                ficha=json.loads((ROOT/'extraer/.cache'/key/'ficha.json').read_text())
                voz=generar(rows,modelo,ficha)
                (OUT/'contenido_voz'/archivo.name).write_text(json.dumps(voz))
            (OUT/'lineas'/archivo.name).write_text(json.dumps(rows,ensure_ascii=False))
            dest.write_text(json.dumps(x))
            print(key,len(rows),flush=True)
            ultimo=time.monotonic()
        if len(list((OUT/'contenido').glob('*.json')))>=206 or time.monotonic()-ultimo>1200:
            break
        time.sleep(5)
