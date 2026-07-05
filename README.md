# AuroraCommand

基于计算机视觉与气象数据的多源融合洪涝风险评估系统。项目将现场图像分析与区域气象监测相结合，通过时空对齐与融合决策引擎输出综合风险评分与处置建议，并提供 Web 仪表盘进行可视化展示。

## 功能特性

- **多源数据采集**：支持气象 CSV、图像清单 JSON 与现场图片批量导入
- **独立分析层**：视觉 CNN 模型识别积水/洪涝迹象；气象模块分析降雨、温湿度、风速等指标
- **时空对齐**：校验图像与气象记录在时间与空间维度上是否可融合
- **融合决策**：按权重（默认 α=0.5, β=0.5）综合视觉与气象风险，生成中文等级与评分
- **Web 仪表盘**：Flask 前端展示分析结果、降雨热力图、全球温度网格等
- **REST API**：对外暴露分析结果、热力图与世界地图等数据接口

## 系统架构

```
┌─────────────────────────────────────────────────────────────────┐
│                        Web 层 (app.py)                          │
│  仪表盘 · 数据录入 · API 文档 · 静态结果文件                      │
└────────────────────────────┬────────────────────────────────────┘
                             │ run_pipeline()
┌────────────────────────────▼────────────────────────────────────┐
│                     分析流水线 (main.py)                         │
│                                                                 │
│  Layer 1  数据采集      DataCollector                           │
│  Layer 2  独立分析      VisionAnalyzer + WeatherAnalyzer         │
│           时空对齐      spatiotemporal_alignment                 │
│  Layer 3  融合决策      FusionDecisionEngine                     │
│  Layer 4  报告输出      DecisionEngine + Visualizer              │
└─────────────────────────────────────────────────────────────────┘
```

### 四层流水线说明

| 层级 | 模块 | 职责 |
|------|------|------|
| Layer 1 | `DataCollector` | 读取 `weather.csv`、图像清单与图片目录，校验文件完整性 |
| Layer 2 | `VisionAnalyzer` / `WeatherAnalyzer` | 分别对图像与气象数据进行独立风险评估 |
| 对齐 | `spatiotemporal_alignment` | 判断视觉与气象数据能否在时空上匹配并融合 |
| Layer 3 | `FusionDecisionEngine` | 融合双源分析结果，输出 `combined_risk_score` 与 `combined_level_cn` |
| Layer 4 | `DecisionEngine` / `Visualizer` | 生成中文决策文本与热力图 PNG |

## 项目结构

```
.
├── app.py                  # Flask Web 应用入口
├── main.py                 # 命令行分析流水线入口
├── requirements.txt        # Python 依赖
├── modules/                # 核心业务模块（需自行补充或从完整版本获取）
│   ├── data_collection.py
│   ├── vision_analysis.py
│   ├── weather_analysis.py
│   ├── spatiotemporal_alignment.py
│   ├── fusion_decision.py
│   ├── decision_engine.py
│   └── visualization.py
├── templates/              # Flask HTML 模板
│   ├── index.html          # 仪表盘
│   ├── input.html          # 数据录入
│   └── api_page.html       # API 说明页
├── data/                   # 输入数据（运行时生成）
│   ├── weather.csv
│   ├── images_manifest.json
│   └── images/             # 上传的现场图片
├── models/
│   └── flood_cnn.pt        # 洪涝识别 CNN 权重
└── results/                # 分析输出（运行时生成）
    ├── analysis_report.json
    ├── decision.txt
    └── heatmap.png
```

> **说明**：当前仓库包含 `app.py`、`main.py` 与 `requirements.txt` 等入口文件。`modules/`、`templates/` 及模型权重需按上述结构补齐后方可完整运行。

## 环境要求

- Python 3.10+
- 建议使用虚拟环境

## 安装

```bash
# 克隆仓库
git clone https://github.com/Kilganon725/X.git
cd X

# 创建并激活虚拟环境
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 安装依赖
pip install -r requirements.txt
```

### 依赖一览

| 包 | 用途 |
|----|------|
| `torch` / `torchvision` | 视觉 CNN 推理 |
| `pandas` / `numpy` | 气象数据处理 |
| `scikit-learn` / `xgboost` | 气象风险建模 |
| `matplotlib` / `Pillow` | 图表与图像处理 |
| `flask` | Web 服务 |

## 使用方法

### 命令行分析

将输入文件放入 `data/` 目录后，直接运行：

```bash
python main.py
```

流水线会自动创建 `data/`、`results/`、`models/` 等目录，并在 `results/` 下写入：

- `analysis_report.json` — 完整结构化分析报告
- `decision.txt` — 中文决策摘要
- `heatmap.png` — 风险热力图

### Web 服务

```bash
python app.py
```

默认以 Debug 模式启动，访问 http://127.0.0.1:5000

| 路径 | 说明 |
|------|------|
| `/` | 仪表盘：展示融合评分、决策文本、气象预览与图像清单 |
| `/input` | 数据录入：编辑 CSV / JSON，上传图片并触发分析 |
| `/api` | API 文档页 |
| `/analyze` | POST — 提交表单并运行 `run_pipeline()` |
| `/results/<filename>` | 静态访问 `results/` 下的输出文件 |

## 输入数据格式

### 气象 CSV (`data/weather.csv`)

```csv
timestamp,region_id,rainfall_mm,temperature_c,humidity_pct,wind_speed_kmh,pressure_hpa
2026-07-05T08:00:00,R001,12.5,28.3,85,15.2,1008.5
2026-07-05T09:00:00,R001,18.0,27.1,90,22.0,1006.0
```

| 字段 | 说明 |
|------|------|
| `timestamp` | 观测时间（ISO 8601 或兼容格式） |
| `region_id` | 区域标识，需与图像清单中的区域对应 |
| `rainfall_mm` | 降雨量（毫米） |
| `temperature_c` | 气温（摄氏度） |
| `humidity_pct` | 相对湿度（%） |
| `wind_speed_kmh` | 风速（km/h） |
| `pressure_hpa` | 气压（hPa） |

### 图像清单 (`data/images_manifest.json`)

JSON 数组，每条记录描述一张待分析图片及其时空元数据（具体字段由 `DataCollector` 解析，需与 `modules/data_collection.py` 保持一致）。示例：

```json
[
  {
    "filename": "site_a_0800.jpg",
    "region_id": "R001",
    "timestamp": "2026-07-05T08:00:00",
    "latitude": 31.23,
    "longitude": 121.47
  }
]
```

对应图片文件需放置在 `data/images/` 目录下。支持 `.jpg`、`.jpeg`、`.png`、`.bmp` 格式。

## REST API

### `GET /api/results`

返回最新分析结果。

```json
{
  "analysis_report": { "...": "..." },
  "decision_text": "..."
}
```

### `GET /api/rain_heatmap`

基于 `weather.csv` 生成降雨热力图数据（x=时间，y=区域，v=降雨量）。

```json
{
  "x_labels": ["2026-07-05T08:00:00", "..."],
  "y_labels": ["R001", "..."],
  "points": [{"x": 0, "y": 0, "v": 12.5, "t": "...", "region": "R001"}],
  "value_field": "rainfall_mm",
  "value_unit": "mm",
  "max": 18.0,
  "count": 2
}
```

### `GET /api/global_temperature_grid`

服务端代理 [Open-Meteo](https://open-meteo.com/) 接口，返回全球稀疏网格的当前 2m 气温，避免浏览器 CORS 限制。

```json
{
  "points": [{"lat": 31.23, "lon": 121.47, "temp": 28.5}],
  "count": 40,
  "source": "open-meteo.com"
}
```

### `GET /api/world_map`

同源代理 ECharts 世界地图 GeoJSON，供前端地图组件使用。

## 输出报告结构

`results/analysis_report.json` 主要字段：

```json
{
  "layer1_input": {
    "weather_rows": 10,
    "manifest_entries": 3,
    "resolved_images": ["site_a.jpg"]
  },
  "alignment": {
    "can_fuse": true,
    "checks": {},
    "reasons": [],
    "matched_pairs": []
  },
  "layer2": {
    "vision_independent": {},
    "weather_independent": {}
  },
  "layer3_fusion": {
    "fusion_performed": true,
    "combined_risk_score": 0.72,
    "combined_level_cn": "较高"
  }
}
```

## 配置说明

| 配置项 | 位置 | 默认值 |
|--------|------|--------|
| 融合权重 α / β | `main.py` → `FusionDecisionEngine` | 0.5 / 0.5 |
| 上传大小限制 | `app.py` → `MAX_CONTENT_LENGTH` | 16 MB |
| CNN 模型路径 | `main.py` → `ensure_project_structure` | `models/flood_cnn.pt` |
| Flask Debug | `app.py` → `app.run(debug=True)` | 开启 |

## 开发与调试

```bash
# 仅运行分析流水线（不启动 Web）
python main.py

# 启动 Web 并触发表单分析
python app.py
# 浏览器访问 /input 提交数据
```

日志格式：

```
2026-07-05 12:00:00 - INFO - main - Layer 1: loading inputs
2026-07-05 12:00:01 - INFO - main - Layer 2: independent analyses
...
```

## 常见问题

**Q: 运行时报 `ModuleNotFoundError: No module named 'modules'`**

A: 请按「项目结构」一节补齐 `modules/` 目录下的业务模块。

**Q: 仪表盘显示「暂无分析结果」**

A: 先通过 `python main.py` 或 Web 表单 `/analyze` 运行一次完整流水线。

**Q: 融合未执行（`can_fuse: false`）**

A: 检查图像清单字段是否完整、图片文件是否存在，以及 `region_id` / `timestamp` 是否与气象 CSV 匹配。

**Q: PyTorch 安装失败**

A: 请根据 CUDA 版本从 [pytorch.org](https://pytorch.org/) 选择对应安装命令，再安装其余依赖。

## 许可证

本项目为测试与学习用途，具体许可证待定。

## 相关链接

- 仓库：https://github.com/Kilganon725/X
- Open-Meteo API：https://open-meteo.com/
