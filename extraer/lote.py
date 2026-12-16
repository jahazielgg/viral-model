"""Desarma muchos videos de una vez para entrenar y probar el modelo de vistas.

Uso:  python extraer/lote.py urls.txt [--modelo small]

Reutiliza extraer/analizar.py (copiado de pulso-platform/agente) (descarga, cortes, hojas de fotogramas, transcripción) y le suma
rasgos de imagen y de audio como datos. Por video deja en extraer/.cache/<id>/:
  video.mp4, hook.jpg, hoja.jpg, portada.jpg   como analizar.py
  ficha.json                                    como analizar.py (incluye métricas públicas en meta)
  rasgos.json                                   imagen y audio como números
Al final escribe salida/lote.jsonl (una línea por video) y lote.zip con lo necesario
para el análisis (fichas, rasgos y hojas; sin los .mp4).

Se puede cortar y volver a correr: salta los videos que ya tienen rasgos.json.
No evade logins ni protecciones: si un video no se puede descargar, lo anota y sigue.
"""
import argparse, hashlib, json, sys, time, zipfile
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import analizar as A  # noqa: E402

SALIDA = AQUI.parent / "salida"
_whisper = None


def transcribir(vid, modelo):
    """Igual que analizar.transcribir, pero carga Whisper una sola vez para todo el lote."""
    global _whisper
    import subprocess
    from faster_whisper import WhisperModel
    pcm = subprocess.run([A.FFMPEG, "-v", "error", "-i", str(vid), "-f", "s16le", "-ac", "1", "-ar", "16000", "-"], capture_output=True).stdout
    audio = np.frombuffer(pcm, np.int16).astype(np.float32) / 32768
    _whisper = _whisper or WhisperModel(modelo, device="cpu", compute_type="int8", cpu_threads=3)
    segs, info = _whisper.transcribe(audio, word_timestamps=True, vad_filter=True)
    segmentos = [{"ini": round(s.start, 2), "fin": round(s.end, 2), "texto": s.text.strip(),
                  "palabras": [[round(w.start, 2), round(w.end, 2), w.word.strip()] for w in (s.words or [])]} for s in segs]
    return {"idioma": info.language, "idioma_prob": round(float(info.language_probability), 2), "segmentos": segmentos}, audio


def rasgos_imagen(vid):
    """Movimiento, cara y texto en pantalla, sobre todo en los primeros 3 s (6 muestras por segundo)."""
    import cv2
    cap = cv2.VideoCapture(str(vid))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    ruta = Path(getattr(getattr(cv2, "data", None), "haarcascades", "")) / "haarcascade_frontalface_default.xml"
    caras = cv2.CascadeClassifier(str(ruta))
    hay_caras = not caras.empty()
    paso, i, previo = max(1, round(fps / 6)), 0, None
    mov, cara3, texto3, brillo3, muestras3 = [], 0, 0, [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i % paso == 0:
            t = i / fps
            g = cv2.cvtColor(cv2.resize(f, (180, 320)), cv2.COLOR_BGR2GRAY)
            if previo is not None:
                mov.append(float(np.mean(cv2.absdiff(previo, g))))
            previo = g
            if t < 3:
                muestras3 += 1
                brillo3.append(float(g.mean()))
                texto3 += float(cv2.Canny(g, 100, 200).mean()) > 18  # mucho borde fino: texto sobrepuesto
                if hay_caras:
                    cara3 += len(caras.detectMultiScale(g, 1.2, 5)) > 0
        i += 1
    m3 = max(muestras3, 1)
    return {
        "movimiento_medio": round(float(np.mean(mov)), 2) if mov else 0.0,
        "movimiento_3s": round(float(np.mean(mov[:18])), 2) if mov else 0.0,
        "cara_3s": round(cara3 / m3, 2) if hay_caras else None,
        "densidad_texto_3s": round(texto3 / m3, 2),
        "brillo_3s": round(float(np.mean(brillo3)), 1) if brillo3 else None,
    }


def rasgos_audio(audio):
    """Audio como datos: cuándo suena algo, silencios, volumen del gancho, variación, tempo y tonalidad."""
    import librosa
    if not len(audio):
        return {"audio": False}
    sr = 16000
    db = librosa.amplitude_to_db(librosa.feature.rms(y=audio, hop_length=640)[0], ref=np.max)  # 25 por segundo
    suena = np.where(db > -35)[0]
    tempo = float(np.atleast_1d(librosa.beat.beat_track(y=audio, sr=sr)[0])[0])
    return {
        "audio": True,
        "primer_sonido_s": round(float(suena[0]) / 25, 2) if len(suena) else None,
        "audio_silencio_pct": round(float((db < -35).mean()) * 100, 1),
        "volumen_2s_db": round(float(db[:50].mean()), 1),
        "variacion_volumen_db": round(float(db.std()), 1),
        "tempo_bpm": round(tempo, 1),
        "planitud_espectral": round(float(librosa.feature.spectral_flatness(y=audio, hop_length=640)[0].mean()), 4),
    }


MOMENTOS_OCR = [0, 0.5, 1, 1.5, 2, 3, 4, 5]  # el gancho en detalle; luego uno cada 2 s


def leer_pantalla(vid):
    """Texto sobrepuesto con tiempos (OCR de Apple Vision, local en macOS)."""
    import cv2
    from ocrmac import ocrmac
    from PIL import Image
    cap = cv2.VideoCapture(str(vid))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
    tiempos = MOMENTOS_OCR + [t for t in np.arange(7, dur, 2)]
    lecturas, previo = [], None
    for t in tiempos:
        if t >= dur:
            break
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, f = cap.read()
        if not ok:
            continue
        img = Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        res = ocrmac.OCR(img, language_preference=["es-ES", "en-US"]).recognize()
        texto = " ".join(r[0] for r in res if r[1] >= 0.5).strip()
        if texto and texto != previo:  # solo cuando cambia lo escrito
            lecturas.append({"t": round(float(t), 2), "texto": texto})
        previo = texto or previo
    return lecturas


def completar(out, fuente, *, solo_local=False, repetir_ocr=False):
    """Agrega a un video ya procesado lo que versiones anteriores no sacaban (OCR y música)."""
    rasgos = json.loads((out / "rasgos.json").read_text(encoding="utf-8"))
    hecho = False
    if sys.platform == "darwin" and (repetir_ocr or not (out / "ocr.json").exists()) and (out / "video.mp4").exists():
        if isinstance(rasgos.get("texto_pantalla_3s"), (float, int)):
            rasgos["densidad_texto_3s"] = rasgos.pop("texto_pantalla_3s")
        ocr = leer_pantalla(out / "video.mp4")
        (out / "ocr.json").write_text(json.dumps(ocr, ensure_ascii=False, indent=1), encoding="utf-8")
        inicio = " ".join(l["texto"] for l in ocr if l["t"] < 3)
        rasgos.update({"texto_pantalla_3s": inicio, "palabras_pantalla_3s": len(inicio.split()),
                       "palabras_pantalla_total": len(" ".join(l["texto"] for l in ocr).split()),
                       "cambios_texto_pantalla": len(ocr)})
        hecho = True
    if hecho:
        (out / "rasgos.json").write_text(json.dumps(rasgos, ensure_ascii=False, indent=1), encoding="utf-8")
    ficha = json.loads((out / "ficha.json").read_text(encoding="utf-8"))
    meta = ficha.get("meta", {})
    if not solo_local and "track" not in meta and "timestamp" not in meta and not Path(fuente).is_file():
        import yt_dlp
        with yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True, "skip_download": True}) as y:
            info = y.extract_info(fuente, download=False)
        for k in ("track", "artist", "album", "timestamp", "channel_follower_count"):
            if info.get(k) is not None:
                meta[k] = info[k]
        meta["track"] = meta.get("track") or ""  # marca que ya se consultó
        ficha["meta"] = meta
        (out / "ficha.json").write_text(json.dumps(ficha, ensure_ascii=False, indent=1), encoding="utf-8")
        hecho = True
    if hecho:
        rasgos["musica"] = meta.get("track") or None
        rasgos["artista_musica"] = meta.get("artist") or None
        (out / "rasgos.json").write_text(json.dumps(rasgos, ensure_ascii=False, indent=1), encoding="utf-8")
    return hecho


def procesar(fuente, modelo, *, complementos=True):
    out = A.CACHE / hashlib.sha1(fuente.encode()).hexdigest()[:10]
    if (out / "rasgos.json").exists():
        return out, ("completado" if complementos and completar(out, fuente) else "ya estaba")
    out.mkdir(parents=True, exist_ok=True)
    if Path(fuente).is_file():
        vid = out / "video.mp4"
        vid.write_bytes(Path(fuente).read_bytes())
        meta = {"archivo": fuente}
    else:
        vid, meta = A.descargar(fuente, out)
    dur = A.duracion(vid)
    cs = A.cortes(vid)
    tr, audio = transcribir(vid, modelo)
    palabras = [w for s in tr["segmentos"] for w in s["palabras"]]
    habla = sum(w[1] - w[0] for w in palabras)
    voz = bool(dur and habla / dur >= 0.15 and tr["idioma_prob"] >= 0.6)
    if not voz:  # sin voz, Whisper inventa frases: se descarta como en analizar.py
        tr["descartada"] = " ".join(s["texto"] for s in tr["segmentos"])
        tr["segmentos"], palabras, habla = [], [], 0
    ficha = {
        "fuente": fuente, "meta": meta, "senales_viralidad": A.senales(meta), "duracion_s": round(dur, 2), "voz": voz,
        "cortes_s": cs, "planos": len(cs) + 1, "seg_por_plano": round(dur / (len(cs) + 1), 2),
        "palabras_por_min": round(len(palabras) / dur * 60) if dur else None,
        "primera_palabra_s": palabras[0][0] if palabras else None,
        "silencio_pct": round(100 * (1 - habla / dur)) if dur else None,
        "texto_3s": " ".join(w[2] for w in palabras if w[0] < 3),
        **A.hojas(vid, out, dur),
        "transcripcion": tr,
    }
    (out / "ficha.json").write_text(json.dumps(ficha, ensure_ascii=False, indent=1), encoding="utf-8")
    rasgos = {"fuente": fuente, "duracion_s": round(dur, 2), "planos": len(cs) + 1,
              "cortes_3s": sum(c < 3 for c in cs), "primer_corte_s": cs[0] if cs else None,
              "seg_por_plano": ficha["seg_por_plano"], "voz": voz, "palabras_por_min": ficha["palabras_por_min"],
              "primera_palabra_s": ficha["primera_palabra_s"], "idioma": tr["idioma"],
              **rasgos_imagen(vid), **rasgos_audio(audio)}
    (out / "rasgos.json").write_text(json.dumps(rasgos, ensure_ascii=False, indent=1), encoding="utf-8")
    if complementos:
        completar(out, fuente)
    return out, "listo"


def empaquetar(carpetas):
    SALIDA.mkdir(exist_ok=True)
    with open(SALIDA / "lote.jsonl", "w", encoding="utf-8") as jl, zipfile.ZipFile(SALIDA / "lote.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for c in carpetas:
            if not (c / "rasgos.json").exists():
                continue
            jl.write(json.dumps({"carpeta": c.name, **json.loads((c / "rasgos.json").read_text(encoding="utf-8"))}, ensure_ascii=False) + "\n")
            for n in ("ficha.json", "rasgos.json", "ocr.json", "hook.jpg", "hoja.jpg", "portada.jpg"):
                if (c / n).exists():
                    z.write(c / n, f"{c.name}/{n}")
        z.write(SALIDA / "lote.jsonl", "lote.jsonl")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("urls", help="archivo con un enlace (o ruta a .mp4) por línea")
    ap.add_argument("--modelo", default="small", help="faster-whisper: base, small, medium")
    ap.add_argument("--pausa", type=float, default=2.0, help="segundos entre descargas")
    a = ap.parse_args()
    fuentes = [l.strip() for l in open(a.urls, encoding="utf-8") if l.strip() and not l.startswith("#")]
    carpetas, fallos = [], []
    for n, f in enumerate(fuentes, 1):
        try:
            c, estado = procesar(f, a.modelo)
            carpetas.append(c)
            print(f"[{n}/{len(fuentes)}] {estado} {f}", flush=True)
            if estado in ("listo", "completado") and not Path(f).is_file():
                time.sleep(a.pausa)
        except Exception as e:  # un video malo no detiene el lote
            fallos.append({"fuente": f, "error": str(e)[:300]})
            print(f"[{n}/{len(fuentes)}] falló {f}: {str(e)[:120]}", flush=True)
    empaquetar(carpetas)
    SALIDA.mkdir(exist_ok=True)
    (SALIDA / "fallos.json").write_text(json.dumps(fallos, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n{len(carpetas)} videos listos, {len(fallos)} fallaron. Sube {SALIDA / 'lote.zip'}")


if __name__ == "__main__":
    main()
