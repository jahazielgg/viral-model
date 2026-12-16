"""Pulso como fuente principal. Complementa solo filas ausentes con metadatos públicos completos."""
import hashlib
import json

from modelo import OUT,ROOT


def indice_local():
    with (OUT/'pulso.jsonl').open() as f:
        indice = {v['id']:{**v,'origen':'Pulso'} for v in map(json.loads,f)}
    campos = dict(views='view_count',likes='like_count',shares='repost_count',
                  comments='comment_count',saves='save_count')
    for url in (ROOT/'urls.txt').read_text().splitlines():
        vid = url.split('/')[-1]
        if vid in indice:
            continue
        key = hashlib.sha1(url.encode()).hexdigest()[:10]
        path = ROOT/'extraer'/'.cache'/key/'origen.json'
        if not path.exists():
            continue
        m = json.loads(path.read_text())
        if not m.get('uploader') or not all(m.get(k) is not None for k in campos.values()):
            continue
        if vid not in m.get('webpage_url',''):
            continue
        fecha = m.get('upload_date','')
        indice[vid] = dict(id=vid,creator=m['uploader'],origen='TikTok público',
                           published_at=f'{fecha[:4]}-{fecha[4:6]}-{fecha[6:8]}',
                           **{k:m[v] for k,v in campos.items()})
    return indice
