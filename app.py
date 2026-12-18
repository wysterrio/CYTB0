import ipaddress
import os
import shutil
import socket
import subprocess
import tempfile
from email.message import Message
from pathlib import Path
from urllib.parse import unquote, urljoin, urlparse

import requests
from flask import Flask, jsonify, request, send_file, send_from_directory
from werkzeug.utils import secure_filename
from audio_analysis import ANALYSIS_LIMIT_SECONDS, SAMPLE_RATE, analyze_waveform

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024  # 500 MB

MAX_REMOTE_BYTES = 500 * 1024 * 1024
MAX_REDIRECTS = 5
ALLOWED_EXTENSIONS = {
    ".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v",
    ".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac"
}
YOUTUBE_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be", "www.youtu.be"}
MIME_EXTENSIONS = {
    "audio/mpeg": ".mp3",
    "audio/mp4": ".m4a",
    "audio/x-m4a": ".m4a",
    "audio/aac": ".aac",
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/ogg": ".ogg",
    "audio/flac": ".flac",
    "video/mp4": ".mp4",
    "video/quicktime": ".mov",
    "video/webm": ".webm",
    "video/x-matroska": ".mkv",
    "video/x-msvideo": ".avi",
}


class DownloadError(Exception):
    pass


def validate_remote_url(url: str) -> str:
    """Allow public HTTP(S) URLs only; reject local/private destinations."""
    try:
        parsed = urlparse(url.strip())
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise DownloadError("Вставьте прямую HTTP- или HTTPS-ссылку на медиафайл.")
        if parsed.username or parsed.password:
            raise DownloadError("Ссылки с логином или паролем не поддерживаются.")

        host = parsed.hostname.rstrip(".").lower()
        if host in YOUTUBE_HOSTS or any(host.endswith("." + item) for item in YOUTUBE_HOSTS):
            raise DownloadError(
                "Ссылка на страницу YouTube не является прямой ссылкой на файл. "
                "Этот режим принимает прямые ссылки на медиафайлы."
            )
        if host in {"localhost"} or host.endswith((".local", ".localhost", ".internal")):
            raise DownloadError("Локальные адреса не поддерживаются.")

        port = parsed.port
        if port is not None and port not in (80, 443):
            raise DownloadError("Поддерживаются только стандартные HTTP/HTTPS-порты.")

        # Resolve the hostname and reject any non-public result.
        try:
            records = socket.getaddrinfo(host, port or (443 if parsed.scheme == "https" else 80), type=socket.SOCK_STREAM)
        except socket.gaierror:
            raise DownloadError("Не удалось найти сервер по этой ссылке.")
        if not records:
            raise DownloadError("Не удалось найти сервер по этой ссылке.")
        for record in records:
            address = ipaddress.ip_address(record[4][0].split("%", 1)[0])
            if not address.is_global:
                raise DownloadError("Ссылка должна вести на публичный интернет-адрес.")
        return parsed.geturl()
    except ValueError:
        raise DownloadError("Проверьте формат ссылки.")


def download_remote_file(raw_url: str, destination: Path):
    url = raw_url.strip()
    session = requests.Session()
    session.trust_env = False
    response = None
    try:
        for redirect_count in range(MAX_REDIRECTS + 1):
            url = validate_remote_url(url)
            response = session.get(
                url,
                stream=True,
                allow_redirects=False,
                timeout=(15, 60),
                headers={"User-Agent": "CYTB-Media-Converter/1.0"},
            )
            if response.is_redirect or response.is_permanent_redirect:
                location = response.headers.get("Location")
                response.close()
                response = None
                if not location or redirect_count >= MAX_REDIRECTS:
                    raise DownloadError("Слишком много перенаправлений или некорректный ответ сервера.")
                url = urljoin(url, location)
                continue
            if response.status_code != 200:
                raise DownloadError(f"Сервер источника вернул ошибку HTTP {response.status_code}.")

            content_type = response.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
            if content_type in {"text/html", "application/xhtml+xml", "application/json"}:
                raise DownloadError("По ссылке открывается веб-страница, а не медиафайл.")

            disposition = response.headers.get("Content-Disposition", "")
            message = Message()
            if disposition:
                message["content-disposition"] = disposition
            remote_name = unquote(message.get_filename() or Path(urlparse(url).path).name or "media")
            suffix = Path(remote_name).suffix.lower()
            if suffix not in ALLOWED_EXTENSIONS:
                suffix = MIME_EXTENSIONS.get(content_type, "")
            if suffix not in ALLOWED_EXTENSIONS:
                raise DownloadError("Не удалось определить поддерживаемый формат файла. Нужна прямая ссылка на MP4, MOV, MKV, MP3, WAV, M4A и другие поддерживаемые форматы.")

            length = response.headers.get("Content-Length")
            if length:
                try:
                    if int(length) > MAX_REMOTE_BYTES:
                        raise DownloadError("Файл по ссылке превышает лимит 500 MB.")
                except ValueError:
                    pass

            output_path = destination / ("source" + suffix)
            total = 0
            with output_path.open("wb") as output:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if not chunk:
                        continue
                    total += len(chunk)
                    if total > MAX_REMOTE_BYTES:
                        raise DownloadError("Файл по ссылке превышает лимит 500 MB.")
                    output.write(chunk)
            if total == 0:
                raise DownloadError("Источник вернул пустой файл.")
            return output_path, remote_name

        raise DownloadError("Не удалось перейти по ссылке.")
    except requests.Timeout:
        raise DownloadError("Источник слишком долго отвечает.")
    except requests.RequestException:
        raise DownloadError("Не удалось скачать файл по этой ссылке.")
    finally:
        if response is not None:
            response.close()
        session.close()


def analyze_audio(source: Path, workdir: Path):
    """Decode a bounded analysis copy and run multi-window BPM/key analysis."""
    wav_path = workdir / "analysis.wav"
    try:
        extract = subprocess.run(
            [
                "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                "-i", str(source), "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE),
                "-t", str(ANALYSIS_LIMIT_SECONDS), "-sample_fmt", "s16", str(wav_path),
            ],
            capture_output=True, text=True, timeout=300,
        )
        if extract.returncode != 0 or not wav_path.exists() or wav_path.stat().st_size == 0:
            return {}

        import librosa

        y, sr = librosa.load(wav_path, sr=SAMPLE_RATE, mono=True)
        if y.size < sr * 8:
            return {}
        return analyze_waveform(y, sr)
    except Exception:
        app.logger.exception("Audio analysis failed")
        return {}
    finally:
        wav_path.unlink(missing_ok=True)


def make_mp3_response(source: Path, workdir: Path, original_name: str):
    output = workdir / "converted.mp3"
    command = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
        "-y", "-i", str(source), "-vn",
        "-codec:a", "libmp3lame", "-b:a", "320k",
        "-map_metadata", "0", str(output)
    ]
    result = subprocess.run(command, capture_output=True, text=True, timeout=1800)
    if result.returncode != 0 or not output.exists() or output.stat().st_size == 0:
        detail = result.stderr[-1000:] if result.stderr else "FFmpeg не смог обработать файл."
        raise RuntimeError(detail)

    analysis = analyze_audio(source, workdir)
    clean_name = secure_filename(Path(original_name).stem) or "audio"
    response = send_file(
        output,
        mimetype="audio/mpeg",
        as_attachment=True,
        download_name=f"{clean_name}.mp3",
        conditional=True,
    )
    response.headers["X-CYTB-BPM"] = str(analysis.get("bpm") or "")
    response.headers["X-CYTB-BPM-Confidence"] = str(analysis.get("bpm_confidence") or "")
    response.headers["X-CYTB-BPM-Stability"] = str(analysis.get("bpm_stability") or "")
    bpm_alternative = analysis.get("bpm_alternative") or {}
    response.headers["X-CYTB-BPM-Alternative"] = (
        f'{bpm_alternative.get("value")}|{bpm_alternative.get("label")}'
        if bpm_alternative else ""
    )
    response.headers["X-CYTB-Key"] = str(analysis.get("key") or "")
    response.headers["X-CYTB-Key-Camelot"] = str(analysis.get("key_camelot") or "")
    response.headers["X-CYTB-Key-Confidence"] = str(analysis.get("key_confidence") or "")
    response.headers["X-CYTB-Key-Alternative"] = str(analysis.get("key_alternative") or "")
    response.headers["X-CYTB-Analysis-Minutes"] = str(analysis.get("analysis_minutes") or "")
    response.call_on_close(lambda: shutil.rmtree(workdir, ignore_errors=True))
    return response


@app.get("/")
def index():
    return send_from_directory(Path(__file__).resolve().parent, "index.html")


@app.post("/convert")
def convert():
    uploaded = request.files.get("file")
    if not uploaded or not uploaded.filename:
        return jsonify(error="Выберите видео- или аудиофайл."), 400

    suffix = Path(uploaded.filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        return jsonify(error="Этот тип файла не поддерживается."), 400

    workdir = Path(tempfile.mkdtemp(prefix="cytb_job_"))
    source = workdir / f"source{suffix}"
    response_ready = False
    try:
        uploaded.save(source)
        response = make_mp3_response(source, workdir, uploaded.filename)
        response_ready = True
        return response
    except subprocess.TimeoutExpired:
        return jsonify(error="Превышено время обработки файла."), 408
    except RuntimeError as error:
        return jsonify(error=str(error)), 422
    except Exception:
        app.logger.exception("Upload conversion failed")
        return jsonify(error="Внутренняя ошибка обработки."), 500
    finally:
        # Successful responses register cleanup after the response is sent.
        if not response_ready:
            shutil.rmtree(workdir, ignore_errors=True)


@app.post("/convert-url")
def convert_url():
    raw_url = (request.form.get("url") or "").strip()
    if not raw_url:
        return jsonify(error="Вставьте ссылку на медиафайл."), 400

    workdir = Path(tempfile.mkdtemp(prefix="cytb_url_job_"))
    try:
        source, original_name = download_remote_file(raw_url, workdir)
        response = make_mp3_response(source, workdir, original_name)
        return response
    except DownloadError as error:
        shutil.rmtree(workdir, ignore_errors=True)
        return jsonify(error=str(error)), 400
    except subprocess.TimeoutExpired:
        shutil.rmtree(workdir, ignore_errors=True)
        return jsonify(error="Превышено время обработки файла."), 408
    except RuntimeError as error:
        shutil.rmtree(workdir, ignore_errors=True)
        return jsonify(error=str(error)), 422
    except Exception:
        shutil.rmtree(workdir, ignore_errors=True)
        app.logger.exception("URL conversion failed")
        return jsonify(error="Не удалось обработать ссылку."), 500


@app.errorhandler(413)
def too_large(_error):
    return jsonify(error="Файл превышает лимит 500 MB."), 413


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "5000")))
