"""Desarma un video corto (TikTok, Reels, X, YouTube Shorts) para que Pulso lo analice.

Uso: python extraer/analizar.py <url | ruta.mp4> [--modelo small]

Salida en extraer/.cache/<id>/:
  video.mp4            el video
  hook.jpg             hoja de 6 fotogramas de los primeros 3 s (el gancho)
  hoja.jpg             hoja de hasta 30 fotogramas del video completo
  portada.jpg          fotograma a 0.5 s (portada del carrusel en el hub)
  ficha.json           metadatos, cortes, ritmo y transcripción con tiempos por palabra
Imprime la ruta de ficha.json. No evade logins ni protecciones: si la red exige sesión, falla y lo dice.
"""
import argparse, hashlib, json, re, shutil, subprocess, sys
from pathlib import Path

CACHE = Path(__file__).resolve().parent / ".cache"
FFMPEG = shutil.which("ffmpeg") or "ffmpeg"
FFPROBE = shutil.which("ffprobe") or "ffprobe"


def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")


def descargar(url, out):
    import yt_dlp
    opts = {"outtmpl": str(out / "video.%(ext)s"), "format": "mp4/bestvideo*+bestaudio/best",
            "merge_output_format": "mp4", "quiet": True, "no_warnings": True, "noplaylist": True}
    with yt_dlp.YoutubeDL(opts) as y:
        info = y.extract_info(url, download=True)
    vid = next(out.glob("video.*"))
    if vid.suffix != ".mp4":
        vid = vid.rename(out / "video.mp4")
    keys = ["title", "description", "uploader", "uploader_id", "channel", "extractor_key", "duration",
            "view_count", "like_count", "comment_count", "repost_count", "save_count", "upload_date", "webpage_url",
            "channel_follower_count", "track", "artist", "album", "timestamp"]
    meta = {k: info.get(k) for k in keys if info.get(k) is not None}
    meta["hashtags"] = re.findall(r"#\w+", (info.get("description") or "") + " " + (info.get("title") or ""))
    return vid, meta


def senales(meta):
    """Ratios de viralidad relativos (no un score): vistas vs seguidores del autor y engagement por vista."""
    v, f = meta.get("view_count"), meta.get("channel_follower_count")
    inter = sum(meta.get(k) or 0 for k in ("like_count", "comment_count", "repost_count"))
    out = {}
    if v and f:
        out["vistas_por_seguidor"] = round(v / f, 2)
    if v:
        out["engagement_pct"] = round(100 * inter / v, 1)
        out["compartidos_por_mil"] = round(1000 * (meta.get("repost_count") or 0) / v, 1)
    if f and not v and meta.get("like_count"):
        out["likes_por_seguidor"] = round(meta["like_count"] / f, 3)
    return out


def duracion(vid):
    r = run([FFPROBE, "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(vid)])
    return float(r.stdout.strip() or 0)


def cortes(vid, umbral=0.25):
    """Tiempos (s) de cambio de plano según el detector de escena de ffmpeg."""
    r = run([FFMPEG, "-hide_banner", "-i", str(vid), "-vf", f"select='gt(scene,{umbral})',showinfo", "-an", "-f", "null", "-"])
    return [round(float(t), 2) for t in re.findall(r"pts_time:([\d.]+)", r.stderr)]


def hojas(vid, out, dur):
    hook = run([FFMPEG, "-y", "-v", "error", "-t", "3", "-i", str(vid), "-vf", "fps=2,scale=320:-1,tile=3x2", "-frames:v", "1", str(out / "hook.jpg")])
    n = 30
    fps = min(1.0, n / max(dur, 1))
    full = run([FFMPEG, "-y", "-v", "error", "-i", str(vid), "-vf", f"fps={fps:.4f},scale=200:-1,tile=6x5", "-frames:v", "1", str(out / "hoja.jpg")])
    run([FFMPEG, "-y", "-v", "error", "-ss", "0.5", "-i", str(vid), "-vf", "scale=360:-1", "-frames:v", "1", "-q:v", "4", str(out / "portada.jpg")])
    return {"portada": str(out / "portada.jpg"), "hook": str(out / "hook.jpg") if hook.returncode == 0 else None,
            "hoja": str(out / "hoja.jpg") if full.returncode == 0 else None,
            "hoja_segundos_por_cuadro": round(1 / fps, 2)}


def transcribir(vid, modelo):
    import numpy as np
    from faster_whisper import WhisperModel
    # Audio vía ffmpeg (16 kHz mono) en vez de PyAV: evita incompatibilidades de versión de av
    pcm = subprocess.run([FFMPEG, "-v", "error", "-i", str(vid), "-f", "s16le", "-ac", "1", "-ar", "16000", "-"], capture_output=True).stdout
    audio = np.frombuffer(pcm, np.int16).astype(np.float32) / 32768
    m = WhisperModel(modelo, device="cpu", compute_type="int8")
    segs, info = m.transcribe(audio, word_timestamps=True, vad_filter=True)
    segmentos = []
    for s in segs:
        segmentos.append({"ini": round(s.start, 2), "fin": round(s.end, 2), "texto": s.text.strip(),
                          "palabras": [[round(w.start, 2), round(w.end, 2), w.word.strip()] for w in (s.words or [])]})
    return {"idioma": info.language, "idioma_prob": round(float(info.language_probability), 2), "segmentos": segmentos}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fuente")
    ap.add_argument("--modelo", default="small", help="tamaño de faster-whisper: base, small, medium")
    a = ap.parse_args()

    out = CACHE / hashlib.sha1(a.fuente.encode()).hexdigest()[:10]
    out.mkdir(parents=True, exist_ok=True)
    if Path(a.fuente).is_file():
        vid = out / "video.mp4"
        shutil.copy(a.fuente, vid)
        meta = {"archivo": a.fuente}
    else:
        try:
            vid, meta = descargar(a.fuente, out)
        except Exception as e:
            sys.exit(f"No se pudo descargar ({e}). Si la red pide login, guarda el video y pásame el archivo.")

    dur = duracion(vid)
    cs = cortes(vid)
    tr = transcribir(vid, a.modelo)
    palabras = [w for s in tr["segmentos"] for w in s["palabras"]]
    habla = sum(w[1] - w[0] for w in palabras)
    # Sin voz (solo música/texto en pantalla): whisper alucina frases; se descarta la transcripción
    voz = bool(dur and habla / dur >= 0.15 and tr["idioma_prob"] >= 0.6)
    if not voz:
        tr["descartada"] = " ".join(s["texto"] for s in tr["segmentos"])
        tr["segmentos"], palabras, habla = [], [], 0
    ficha = {
        "fuente": a.fuente, "meta": meta, "senales_viralidad": senales(meta), "duracion_s": round(dur, 2), "voz": voz,
        "cortes_s": cs, "planos": len(cs) + 1, "seg_por_plano": round(dur / (len(cs) + 1), 2),
        "palabras_por_min": round(len(palabras) / dur * 60) if dur else None,
        "primera_palabra_s": palabras[0][0] if palabras else None,
        "silencio_pct": round(100 * (1 - habla / dur)) if dur else None,
        "texto_3s": " ".join(w[2] for w in palabras if w[0] < 3),
        **hojas(vid, out, dur),
        "transcripcion": tr,
    }
    (out / "ficha.json").write_text(json.dumps(ficha, ensure_ascii=False, indent=1), encoding="utf-8")
    print(out / "ficha.json")


if __name__ == "__main__":
    main()
