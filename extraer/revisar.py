"""Revisa que cada video tenga todos los insumos antes de entrar al modelo (la misma vara para todos).

Uso:  python extraer/revisar.py [urls.txt]

Imprime la cobertura por insumo y escribe salida/revision.json con lo que le falta a cada video.
Un video entra a la evaluación solo si tiene todo lo obligatorio.
"""
import hashlib, json, sys, time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
CACHE = AQUI / ".cache"
SALIDA = AQUI.parent / "salida"
EDAD_MIN_DIAS = 14  # antes de eso las vistas siguen subiendo y no son comparables

OBLIGATORIOS = {
    "video": lambda c, r, f: (c / "video.mp4").exists(),
    "hojas": lambda c, r, f: (c / "hook.jpg").exists() and (c / "hoja.jpg").exists(),
    "voz decidida": lambda c, r, f: "voz" in r,
    "texto en pantalla": lambda c, r, f: isinstance(r.get("texto_pantalla_3s"), str) and (c / "ocr.json").exists(),
    "audio": lambda c, r, f: r.get("audio") is not None,
    "edicion": lambda c, r, f: "planos" in r and "movimiento_3s" in r,
    "fecha de publicacion": lambda c, r, f: bool(f.get("meta", {}).get("timestamp") or f.get("meta", {}).get("upload_date")),
    "vistas": lambda c, r, f: bool(f.get("meta", {}).get("view_count")),
    f"edad >= {EDAD_MIN_DIAS} dias": lambda c, r, f: edad_dias(f) is not None and edad_dias(f) >= EDAD_MIN_DIAS,
}
OPCIONALES = {
    "seguidores": lambda c, r, f: bool(f.get("meta", {}).get("channel_follower_count")),
    "musica identificada": lambda c, r, f: bool(r.get("musica")),
    "cara medible": lambda c, r, f: r.get("cara_3s") is not None,
}


def edad_dias(f):
    m = f.get("meta", {})
    ts = m.get("timestamp")
    if not ts and m.get("upload_date"):
        ts = time.mktime(time.strptime(m["upload_date"], "%Y%m%d"))
    return (time.time() - ts) / 86400 if ts else None


def main():
    urls = Path(sys.argv[1] if len(sys.argv) > 1 else AQUI.parent / "urls.txt")
    fuentes = [l.strip() for l in urls.read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
    filas, conteo = [], {k: 0 for k in {**OBLIGATORIOS, **OPCIONALES}}
    for fuente in fuentes:
        c = CACHE / hashlib.sha1(fuente.encode()).hexdigest()[:10]
        r = json.loads((c / "rasgos.json").read_text(encoding="utf-8")) if (c / "rasgos.json").exists() else {}
        f = json.loads((c / "ficha.json").read_text(encoding="utf-8")) if (c / "ficha.json").exists() else {}
        falta = [k for k, ok in OBLIGATORIOS.items() if not ok(c, r, f)]
        for k, ok in {**OBLIGATORIOS, **OPCIONALES}.items():
            conteo[k] += bool(ok(c, r, f))
        filas.append({"fuente": fuente, "carpeta": c.name, "completo": not falta, "falta": falta,
                      "edad_dias": round(edad_dias(f), 1) if edad_dias(f) is not None else None})
    n = len(fuentes)
    print(f"{sum(x['completo'] for x in filas)} de {n} videos tienen todo lo obligatorio\n")
    for k, v in conteo.items():
        print(f"  {k:24s} {v:4d}/{n}  {'(opcional)' if k in OPCIONALES else ''}")
    SALIDA.mkdir(exist_ok=True)
    (SALIDA / "revision.json").write_text(json.dumps(filas, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
