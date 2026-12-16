from secuencias import rutas, OUT
import json,subprocess
videos=rutas()
for inicio in range(len(videos)-1,0,-5):
    lote=[p for p in videos[max(0,inicio-4):inicio+1] if not (OUT/'serie'/(p.parent.name+'.json')).exists()]
    if lote:
        subprocess.run([OUT/'serie_bin',OUT/'serie',*lote[::-1]],check=True)
