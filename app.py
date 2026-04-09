from __future__ import annotations

import csv
import json
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Optional

from flask import Flask, Response, jsonify, redirect, render_template, request, send_from_directory, url_for
from werkzeug.utils import secure_filename

from main import run_pipeline


BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
DATA_DIR = BASE_DIR / "data"
IMAGES_DIR = DATA_DIR / "images"

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024

_WORLD_MAP_CACHE: bytes | None = None

# Sparse grid for global temperature demo (lat, lon pairs)
_GLOBAL_GRID = [
    (la, lo)
    for la in (-45, -20, 0, 20, 45)
    for lo in (-165, -120, -75, -30, 15, 60, 105, 150)
]


def _http_get_json(url: str, timeout: float = 12.0) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "AuroraCommand/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _fetch_open_meteo_temp(lat: float, lon: float) -> dict[str, Any] | None:
    url = (
        "https://api.open-meteo.com/v1/forecast?"
        f"latitude={lat}&longitude={lon}&current=temperature_2m"
    )
    try:
        data = _http_get_json(url, timeout=10.0)
        t = data.get("current", {}).get("temperature_2m")
        if isinstance(t, (int, float)):
            return {"lat": lat, "lon": lon, "temp": float(t)}
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
        pass
    return None


def read_json(path: Path, default: Optional[Any] = None):
    if not path.exists():
        return default if default is not None else {}
    return json.loads(path.read_text(encoding="utf-8"))


def read_text(path: Path, default: str = "") -> str:
    if not path.exists():
        return default
    return path.read_text(encoding="utf-8")


def read_csv_preview(path: Path, max_rows: int = 5) -> list[dict]:
    if not path.exists():
        return []
    rows = path.read_text(encoding="utf-8").strip().splitlines()
    if not rows:
        return []
    headers = rows[0].split(",")
    preview = []
    for line in rows[1 : 1 + max_rows]:
        values = line.split(",")
        preview.append(dict(zip(headers, values)))
    return preview


def read_weather_rows(path: Path) -> list[dict[str, Any]]:
    """Read weather.csv as dict rows; tolerant to minor format issues."""
    if not path.exists():
        return []
    try:
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            rows: list[dict[str, Any]] = []
            for row in reader:
                if not row:
                    continue
                cleaned = {k.strip(): (v.strip() if isinstance(v, str) else v) for k, v in row.items() if k}
                if cleaned:
                    rows.append(cleaned)
            return rows
    except OSError:
        return []


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return None
        try:
            return float(s)
        except ValueError:
            return None
    return None


def load_dashboard_context() -> dict:
    report = read_json(RESULTS_DIR / "analysis_report.json", {})
    if not report:
        report = {
            "layer2": {"vision_independent": {}, "weather_independent": {}},
            "layer3_fusion": {},
            "alignment": {},
        }
    decision_text = read_text(RESULTS_DIR / "decision.txt", "暂无分析结果，请先运行 main.py")
    weather_rows = read_csv_preview(DATA_DIR / "weather.csv")
    manifest = read_json(DATA_DIR / "images_manifest.json", [])
    fusion = report.get("layer3_fusion") or {}
    score = fusion.get("combined_risk_score") if fusion.get("fusion_performed") else "--"
    level = fusion.get("combined_level_cn") if fusion.get("fusion_performed") else "未融合"
    return {
        "report": report,
        "decision_text": decision_text,
        "weather_rows": weather_rows,
        "manifest": manifest,
        "score": score,
        "risk_level_cn": level,
        "active_page": "dashboard",
    }


def load_form_defaults() -> dict:
    weather_text = read_text(
        DATA_DIR / "weather.csv",
        "timestamp,region_id,rainfall_mm,temperature_c,humidity_pct,wind_speed_kmh,pressure_hpa\n",
    ).strip()
    manifest_text = read_text(DATA_DIR / "images_manifest.json", "[]").strip()
    return {
        "weather_text": weather_text,
        "manifest_text": manifest_text,
    }


def write_uploaded_images(files) -> None:
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    for pattern in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
        for existing in IMAGES_DIR.glob(pattern):
            existing.unlink()

    for file_storage in files:
        if not file_storage or not file_storage.filename:
            continue
        filename = secure_filename(file_storage.filename)
        if not filename:
            continue
        file_storage.save(IMAGES_DIR / filename)


def write_inputs(weather_text: str, manifest_text: str) -> None:
    weather_text = weather_text.strip()
    manifest_text = manifest_text.strip()
    if not weather_text:
        raise ValueError("请填写气象 CSV 内容。")
    weather_lines = [line.strip() for line in weather_text.splitlines() if line.strip()]
    if len(weather_lines) < 2:
        raise ValueError("气象数据至少需要表头与一行记录。")

    if not manifest_text:
        manifest_text = "[]"

    try:
        manifest_json = json.loads(manifest_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"图像清单 JSON 格式错误: {exc}") from exc
    if not isinstance(manifest_json, list):
        raise ValueError("图像清单必须是 JSON 数组。")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "weather.csv").write_text("\n".join(weather_lines) + "\n", encoding="utf-8")
    (DATA_DIR / "images_manifest.json").write_text(
        json.dumps(manifest_json, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


@app.route("/")
def index():
    return render_template("index.html", **load_dashboard_context())


@app.route("/input")
def input_page():
    defaults = load_form_defaults()
    return render_template(
        "input.html",
        active_page="input",
        error=request.args.get("error", ""),
        success=request.args.get("success", ""),
        **defaults,
    )


@app.route("/api")
def api_page():
    return render_template("api_page.html", active_page="api")


@app.route("/analyze", methods=["POST"])
def analyze():
    weather_text = request.form.get("weather_text", "")
    manifest_text = request.form.get("manifest_text", "")

    try:
        write_inputs(weather_text, manifest_text)
        write_uploaded_images(request.files.getlist("image_files"))
        run_pipeline(BASE_DIR)
    except ValueError as exc:
        return redirect(url_for("input_page", error=str(exc)))

    return redirect(url_for("index"))


_WORLD_MAP_URLS = (
    "https://echarts.apache.org/examples/data/asset/geo/world.json",
    "https://cdn.jsdelivr.net/npm/echarts@5.4.3/map/json/world.json",
)


@app.route("/api/world_map")
def world_map_proxy():
    """Same-origin proxy — CDN paths change; try multiple sources."""
    global _WORLD_MAP_CACHE
    if _WORLD_MAP_CACHE is None:
        last_err: Exception | None = None
        for url in _WORLD_MAP_URLS:
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "AuroraCommand/1.0"})
                with urllib.request.urlopen(req, timeout=30.0) as resp:
                    _WORLD_MAP_CACHE = resp.read()
                break
            except (urllib.error.URLError, OSError, TimeoutError) as exc:
                last_err = exc
                continue
        if _WORLD_MAP_CACHE is None:
            raise RuntimeError(f"world map fetch failed: {last_err!r}")
    return Response(_WORLD_MAP_CACHE, mimetype="application/json")


@app.route("/api/global_temperature_grid")
def global_temperature_grid():
    """Server-side fetch to Open-Meteo — avoids browser CORS / ad-block / regional blocks."""
    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=14) as pool:
        futures = [pool.submit(_fetch_open_meteo_temp, la, lo) for la, lo in _GLOBAL_GRID]
        for fut in as_completed(futures):
            row = fut.result()
            if row:
                results.append(row)
    return jsonify(
        {
            "points": results,
            "count": len(results),
            "source": "open-meteo.com",
        }
    )


@app.route("/api/results")
def api_results():
    return jsonify(
        {
            "analysis_report": read_json(RESULTS_DIR / "analysis_report.json", {}),
            "decision_text": read_text(RESULTS_DIR / "decision.txt", ""),
        }
    )


@app.route("/api/rain_heatmap")
def api_rain_heatmap():
    """Heatmap data: x=time, y=region, value=rainfall_mm."""
    rows = read_weather_rows(DATA_DIR / "weather.csv")
    points: list[dict[str, Any]] = []
    x_labels: list[str] = []
    y_labels: list[str] = []
    x_index: dict[str, int] = {}
    y_index: dict[str, int] = {}
    vmax = 0.0

    for row in rows:
        t = (row.get("timestamp") or row.get("time") or "").strip()
        region = (row.get("region_id") or row.get("region") or "").strip()
        rain = _safe_float(row.get("rainfall_mm") or row.get("rain_mm") or row.get("rain"))
        if not t or not region or rain is None:
            continue

        if t not in x_index:
            x_index[t] = len(x_labels)
            x_labels.append(t)
        if region not in y_index:
            y_index[region] = len(y_labels)
            y_labels.append(region)

        vmax = max(vmax, rain)
        points.append({"x": x_index[t], "y": y_index[region], "v": rain, "t": t, "region": region})

    points.sort(key=lambda p: (p["x"], p["y"]))
    return jsonify(
        {
            "x_labels": x_labels,
            "y_labels": y_labels,
            "points": points,
            "value_field": "rainfall_mm",
            "value_unit": "mm",
            "max": vmax,
            "count": len(points),
        }
    )


@app.route("/results/<path:filename>")
def serve_results(filename: str):
    return send_from_directory(RESULTS_DIR, filename)


if __name__ == "__main__":
    app.run(debug=True)
