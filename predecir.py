"""Pronostica borradores por contenido con el mismo extractor de la prueba."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from entrenar import OUT, inferir
from rapido import variables
from variables import extraer


def calcular(path, tipo):
    if tipo in ('temporal','temporal_voz'):
        from lectura import extraer_lectura
        from variables import combinar
        from temporal import Significado,generar
        from tempfile import TemporaryDirectory
        import subprocess
        x = combinar(variables(path),extraer_lectura(path))
        with TemporaryDirectory(dir=OUT) as tmp:
            carpeta=Path(tmp)
            video=carpeta/'video.mp4'
            video.symlink_to(path.resolve())
            subprocess.run([OUT/'serie_bin',carpeta,video],check=True,capture_output=True)
            registro=carpeta/(carpeta.name+'.json')
            if not registro.exists():
                raise ValueError(f'No se pudo leer la secuencia de {path.name}')
            serie=json.loads(registro.read_text())
            from audio_segundo import asignar,volumen
            asignar(serie,volumen(path))
            ficha=None
            if tipo=='temporal_voz':
                from extraer.lote import transcribir
                tr,_=transcribir(path,'small')
                hablado=sum(fin-ini for s in tr['segmentos'] for ini,fin,_ in s['palabras'])
                if hablado/x['duracion_s']<.15 or tr['idioma_prob']<.6:
                    tr['segmentos']=[]
                ficha={'transcripcion':tr}
            x.update(generar(serie,Significado(),ficha))
        return x
    if tipo == 'visual':
        from lectura import extraer_lectura
        from variables import combinar
        return combinar(variables(path),extraer_lectura(path))
    if tipo == 'senal':
        return variables(path)
    from extraer.lote import procesar
    from extraer.escenas import leer
    # Identificación por contenido. Evita reutilizar una edición anterior del mismo nombre.
    with path.open('rb') as f:
        huella = hashlib.file_digest(f,'sha256').hexdigest()
    copia = OUT/'borradores'/(huella+'.mp4')
    copia.parent.mkdir(exist_ok=True)
    if not copia.exists():
        copia.symlink_to(path.resolve())
    elif not copia.samefile(path):
        raise ValueError('Conflicto de ruta en borrador')
    c,_ = procesar(str(copia),'small',complementos=False)
    return extraer(c,dict(inicio=leer(c/'hook.jpg',3,2),video=leer(c/'hoja.jpg',6,5)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('archivos',type=Path,nargs='+')
    ap.add_argument('--modelo',type=Path,default=OUT/'totales')
    ap.add_argument('--guardar',type=Path,default=OUT/'pronosticos.csv')
    a = ap.parse_args()
    meta = json.loads((a.modelo/'modelo.json').read_text())
    filas = []
    for p in a.archivos:
        if not p.is_file():
            ap.error(f'Archivo inexistente {p}')
        x = calcular(p,meta['tipo'])
        estimados = inferir(meta,a.modelo,x)
        print(p.name)
        for k,r in estimados.items():
            m = meta['modelos'][k]
            s = m.get('reserva',m['scores']['calibrado'])
            nota = 'sin diferenciación' if r['constante'] else ('exploratorio' if s['inferior']<=0 else 'ranking exploratorio')
            print(f"  {k:13} índice {r['ranking']:.3f}   total {r['total']:>10,}   rango {r['rango'][0]:,}–{r['rango'][1]:,}   {nota}")
            filas.append([p.name,k,r['total'],*r['rango'],r['ranking'],nota,json.dumps(r['factores'])])
    with a.guardar.open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['archivo','objetivo','estimado','p10_historico','p90_historico','indice_ranking','estado','shap_local_log'])
        w.writerows(filas)


if __name__ == '__main__':
    main()
