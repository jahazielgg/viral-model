"""Referencias adicionales. Mantiene una sola captura de los cinco contadores por video."""
import hashlib,json,time
from modelo import ROOT, OUT
from extraer import analizar as A
from rapido import variables
from lectura import extraer_lectura

def carpeta(url):
    return ROOT/'extraer'/'.cache'/hashlib.sha1(url.encode()).hexdigest()[:10]

if __name__=='__main__':
    for v in json.loads((OUT/'ampliacion'/'referencias.json').read_text()):
        url=v['url']
        c=carpeta(url)
        c.mkdir(exist_ok=True,parents=True)
        try:
            meta=c/'origen.json'
            if not meta.exists():
                try:
                    _,m=A.descargar(url,c)
                    meta.write_text(json.dumps(m))
                finally:
                    time.sleep(2)
            m=json.loads(meta.read_text())
            if not all(v.get(k)!=None for k in ('views','likes','shares','comments','saves')):
                v.update({k:m.get(col) for k,col in zip(['views','likes','shares','comments','saves'],['view_count','like_count','repost_count','comment_count','save_count'])})
                v['origen']='TikTok'
            else:
                v['origen']='Pulso'
            if any(v.get(k) is None for k in ('views','likes','shares','comments','saves')):
                raise ValueError('faltan etiquetas')
            for folder,fn in [('lecturas',extraer_lectura),('senales',variables)]:
                dest=OUT/folder/(c.name+'.json')
                if not dest.exists():
                    dest.write_text(json.dumps(fn(c/'video.mp4')))
            (OUT/'ampliacion'/(c.name+'.json')).write_text(json.dumps(v))
            print('listo',c.name,v['views'],flush=True)
        except Exception as e:
            print('omitido',c.name,str(e)[:150],flush=True)
