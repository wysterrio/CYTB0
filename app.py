import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from flask import Flask, request, send_file, jsonify, send_from_directory

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024  # 500 MB

ALLOWED_EXTENSIONS = {
    ".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v",
    ".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac"
}


@app.get("/")
def index():
    # index.html is in the repository root, next to app.py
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
    output = workdir / "converted.mp3"
    cleanup_after_response = False

    try:
        uploaded.save(source)

        command = [
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
            "-y", "-i", str(source), "-vn",
            "-codec:a", "libmp3lame", "-b:a", "320k",
            "-map_metadata", "0", str(output)
        ]
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=1800
        )

        if result.returncode != 0 or not output.exists() or output.stat().st_size == 0:
            detail = result.stderr[-1000:] if result.stderr else "FFmpeg не смог обработать файл."
            return jsonify(error=detail), 422

        download_name = f"{Path(uploaded.filename).stem}.mp3"
        response = send_file(
            output,
            mimetype="audio/mpeg",
            as_attachment=True,
            download_name=download_name,
            conditional=True
        )
        response.call_on_close(lambda: shutil.rmtree(workdir, ignore_errors=True))
        cleanup_after_response = True
        return response

    except subprocess.TimeoutExpired:
        return jsonify(error="Превышено время обработки файла."), 408
    except Exception:
        app.logger.exception("Conversion failed")
        return jsonify(error="Внутренняя ошибка обработки."), 500
    finally:
        # Keep successful output until the response has been sent.
        # On all error paths, remove the temporary job directory immediately.
        if not cleanup_after_response:
            shutil.rmtree(workdir, ignore_errors=True)


@app.errorhandler(413)
def too_large(_error):
    return jsonify(error="Файл превышает лимит 500 MB."), 413


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "5000")))
