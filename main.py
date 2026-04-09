from __future__ import annotations
#gaidongyixia1
import json
import logging
from pathlib import Path
from typing import Any, Optional

from modules.data_collection import DataCollector
from modules.decision_engine import DecisionEngine
from modules.fusion_decision import FusionDecisionEngine
from modules.spatiotemporal_alignment import AlignmentReport, evaluate_alignment, fusion_weather_subset
from modules.vision_analysis import VisionAnalyzer
from modules.weather_analysis import WeatherAnalyzer
from modules.visualization import Visualizer


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    )


def ensure_project_structure(base_dir: Path) -> dict:
    data_dir = base_dir / "data"
    images_dir = data_dir / "images"
    results_dir = base_dir / "results"
    models_dir = base_dir / "models"
    for p in (data_dir, images_dir, results_dir, models_dir):
        p.mkdir(parents=True, exist_ok=True)
    return {
        "weather": data_dir / "weather.csv",
        "manifest": data_dir / "images_manifest.json",
        "images": images_dir,
        "results": results_dir,
        "models": models_dir / "flood_cnn.pt",
    }


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_text(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")


def _alignment_precheck(bundle) -> AlignmentReport | None:
    reasons: list[str] = []
    if bundle.manifest_errors:
        reasons.append("图像清单存在字段错误: " + "；".join(bundle.manifest_errors))
    if bundle.missing_image_files:
        reasons.append("以下图像文件未找到: " + ", ".join(bundle.missing_image_files))
    if reasons:
        return AlignmentReport(
            False,
            {"has_images": bool(bundle.manifest_records), "has_weather": True},
            reasons,
        )
    return None


def run_pipeline(base_dir: Optional[Path] = None) -> dict[str, Any]:
    configure_logging()
    logger = logging.getLogger("main")
    base_dir = base_dir or Path(__file__).resolve().parent
    paths = ensure_project_structure(base_dir)

    collector = DataCollector()
    vision = VisionAnalyzer(model_path=paths["models"])
    weather_an = WeatherAnalyzer()
    fusion_engine = FusionDecisionEngine(alpha=0.5, beta=0.5)
    decision_engine = DecisionEngine()
    visualizer = Visualizer()

    logger.info("Layer 1: loading inputs")
    bundle = collector.collect(paths["weather"], paths["manifest"], paths["images"])

    logger.info("Layer 2: independent analyses")
    vision_ind = vision.analyze_paths(bundle.image_paths)
    weather_ind = weather_an.analyze(bundle.weather_df)

    logger.info("Alignment check")
    pre = _alignment_precheck(bundle)
    if pre is not None:
        alignment_report = pre
    else:
        alignment_report = evaluate_alignment(bundle.weather_df, bundle.manifest_records)

    weather_fusion = weather_ind
    if alignment_report.can_fuse:
        sub_df = fusion_weather_subset(bundle.weather_df, alignment_report)
        if sub_df.empty:
            alignment_report = AlignmentReport(
                False,
                alignment_report.checks,
                alignment_report.reasons
                + ["匹配到的气象子集为空，无法作为融合输入。"],
            )
        else:
            weather_fusion = weather_an.analyze(sub_df)

    logger.info("Layer 3: fusion decision")
    fusion_payload = fusion_engine.build(
        alignment_report,
        vision_ind,
        weather_fusion,
        vision_ind,
        weather_ind,
    )

    report: dict[str, Any] = {
        "layer1_input": {
            "weather_csv": str(paths["weather"]),
            "manifest_json": str(paths["manifest"]),
            "images_dir": str(paths["images"]),
            "weather_rows": int(len(bundle.weather_df)),
            "manifest_entries": len(bundle.manifest_records),
            "resolved_images": [p.name for p in bundle.image_paths],
        },
        "alignment": {
            "can_fuse": alignment_report.can_fuse,
            "checks": alignment_report.checks,
            "reasons": alignment_report.reasons,
            "matched_pairs": alignment_report.matched_pairs,
        },
        "layer2": {
            "vision_independent": vision_ind,
            "weather_independent": weather_ind,
            "weather_for_fusion_slice": weather_fusion if alignment_report.can_fuse else None,
        },
        "layer3_fusion": fusion_payload,
    }

    logger.info("Layer 4: decision text + chart")
    decision_text = decision_engine.build_report_text(report)
    write_text(paths["results"] / "decision.txt", decision_text)
    write_json(paths["results"] / "analysis_report.json", report)
    visualizer.plot_dashboard(report, paths["results"] / "heatmap.png")

    logger.info("Done. Results in %s", paths["results"])
    return {"analysis_report": report, "decision_text": decision_text}


def main() -> None:
    run_pipeline()


if __name__ == "__main__":
    main()
