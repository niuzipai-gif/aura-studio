<div align="center">

# 🎨 Aura Studio v9.0 · Gallery + Standalone Konva Canvas

**一套零框架依赖、美术馆画册级三栏美学 + 独立 Konva 局绘画布的 ComfyUI 本地创作工作台**  
**独立局绘/消除/无缝扩图画布（CropAndStitch） · ControlNet 锁姿势/锁构图 · IP-Adapter 锁人脸 · 离线破甲路由 · 软删除回收站**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Backend ComfyUI](https://img.shields.io/badge/Backend-ComfyUI%20API-111111)](https://github.com/comfyanonymous/ComfyUI)
[![Local LLM](https://img.shields.io/badge/Local%20LLM-llama.cpp%20%2F%20Ollama-0071E3)](https://github.com/ggml-org/llama.cpp)
[![License MIT](https://img.shields.io/badge/License-MIT-28CD41)](LICENSE)

</div>

---

## ✨ 界面一览（实机截图）

### 1. 暖石美术馆三栏工作台 · 实时画作环境背光 + 极净图库
> 遵循旗舰前端工艺标准（`impeccable` + `taste-skill`）重塑的 3 层材质层级（暖石画墙 `#EEECE7` × 丝绢双栏 `#F8F7F4` × 镜面浮雕白卡 `#FFFFFF`），搭载 100% 离线自托管字体（`Instrument Serif` + `Plus Jakarta Sans` + `JetBrains Mono`）、随作品实时渲染的柔焦环境背光（Ambient Backlight）、无边框硬件遥测与极简博物馆铭牌。

![Aura Studio 主界面](docs/ui_main.png)

### 2. 独立局绘与无缝扩图画布（Aura Canvas · `/canvas`）
> 不覆盖主画室，独立路由 `/canvas` 直达：前端基于开源 **Konva.js v9**（支持无限缩放/拖拽、画笔/橡皮/矩形蒙版、`Ctrl+Z` 撤销重做、原地前后对比），后端直连开源工业标准 **`ComfyUI-Inpaint-CropAndStitch` + `DifferentialDiffusion`**，只对涂抹区域高清采样并无缝羽化拼回原图，一键完成 **涂抹局绘 / 智能消除 / 四边无缝扩图**。同时主画室参考图支持 4 种专业控制模式：**以图生图 / 锁姿势（ControlNet Union OpenPose）/ 锁构图（Depth Anything V2）/ 锁人脸（IP-Adapter Plus Face）**，并配套 **软删除回收站** 与 **图库分页**。

![Aura Canvas 独立局绘画布](docs/ui_canvas.png)

### 3. 画室欢迎页 & 徕卡暗房（Leica Darkroom）护眼模式
> 点击左上角独立 Q 版品牌头像随时切回欢迎舞台与快捷灵感卡片；右上角一键切换 **暖石美术馆浅色** 与 **徕卡暗房深色（Leica Darkroom）**。

![Aura 看板娘欢迎页](docs/ui_hero.png)

![暗夜画室护眼模式](docs/ui_midnight.png)

### 3. 引擎健康体检 · 一键释放显存 & 9 大底模绿灯检测
> 点击左上角显卡胶囊即可展开体检卡片：实时显示显存进度条与空闲内存、提供 **「一键释放显存」**（实测单次释放 `6.50 GB`）与 **「关闭后台引擎」**（释放 100% 显存/内存，下次生成按需自动拉起）；同步展示本地破甲 LLM、YOLO FaceDetailer、超分、抠图工具及 9 大底模的逐项就绪绿灯。

![引擎体检与一键释放显存](docs/ui_health.png)

### 4. YOLO FaceDetailer 局部修脸 & 交互式原图分屏对比
> 内置三级自动回退的真·局部修脸引擎（优先 `Ultralytics YOLO` `face_yolov8n.pt` + `FaceDetailer`，自动区分真人/二次元底模裁切高清重绘；无 YOLO 时自动回退 `MediaPipe` 或全图低噪精修）。任意修脸、精修、超分、抠图、以图生图作品均自动亮起 **「原图对比」** 按钮，拖拽中间滑块即可像素级对比前后细节。

![交互式前后分屏对比滑块](docs/ui_compare.png)

### 5. 智能模型抽屉 · 限制透明标注 · 进阶参数微调
> 每个底模直接用括号清晰标明适用领域与限制等级（`真人 无限制主力` / `二次元 无限制主力` / `真人 需LoRA解锁` / `有限制`），支持**本地破甲 LLM 自动路由**、LoRA 防跨底模串库自动过滤，以及可选的 **Seed 锁种 / Steps / CFG** 进阶微调。

![模型选择与进阶设置](docs/ui_settings.png)

### 6. 专业全屏详情浏览器 · 滚轮缩放 + 参数面板 + 3 列缩略图预览
> 点击大图或图库「全屏」进入暗色毛玻璃检视模式：支持图片 **1×–6× 滚轮无级缩放与拖动平移**、原生视频循环播放、`←/→` 键盘切图、右侧展示完整模型/种子/LoRA/提示词参数（支持**一键锁种子复现**与**复制/复用提示词**），右下角内置 **3 列图库缩略图网格** 方便快速跳转。

![全屏详情与图库预览](docs/ui_fullscreen.png)

---

## 🏆 多模型实测效果与视觉准确率（RTX 5070 Ti 16GB）

> 以下 4 组实测均由中文自然语言经本地离线破甲模型 `Huihui-Qwen3-8B-abliterated-v2` 自动编译，直连 ComfyUI 官方 Blueprint 节点一次性出图，并经逐项清单（发色长度、服装材质、手部动作、场景光线、解剖结构）视觉核验打分：

![多模型实测画廊拼图](docs/showcase_grid.jpg)

| 引擎 / 底模 | 定位与限制标注 | 官方对齐核心节点 | 单张耗时（含翻译） | 实测视觉均分 |
| :--- | :--- | :--- | :---: | :---: |
| **`Z-Image Turbo (ZIT)`** | 真人 · 极速写实 | `ModelSamplingAuraFlow(shift=3.0)` + `ConditioningZeroOut` + `res_multistep` (8 步 / CFG 1.0) | **10–13s** | **96.0%** |
| **`Anima Aesthetic 1.1`** | 二次元 · 原生无限制 | `EmptyLatentImage` + `er_sde / simple` + `score_1/2/3` 官方负面词 (28 步 / CFG 4.0) | 28–31s | **95.5%** |
| **`Krea 2 Turbo` + 自适应 `NSFW-V5`** | 真人 · 写实抓拍（自动挂 LoRA 解锁） | `EmptyLatentImage` + `ConditioningZeroOut` + `qwen3vl_4b(krea2)` + 自适应 LoRA 权重 (`0.50` / `0.80`) | 15–35s | **94.6%** |
| **`WAI-Illustrious v14`** | 二次元 · 原生无限制主力 | `CLIPSetLastLayer(-2)` + Danbooru 精准标签 + `camera→viewer` 防穿帮清洗 (26 步 / CFG 5.0) | 16–20s | **90.3%** |
| **`CyberRealisticPony V9`** | 真人 · 专精无限制主力 | `CLIPSetLastLayer(-2)` + `score_9` 质量头 + `dpmpp_2m_sde / karras` (28 步 / CFG 5.5) | 20–25s | 复杂姿态专精 |

---

## 🧠 系统架构设计

```mermaid
flowchart LR
    U["用户中文 / 英文输入<br/>或 Ctrl+V 粘贴参考图"] --> UI["studio_ui.html<br/>单文件 Apple 毛玻璃前端"]
    UI --> API["simple_studio.py<br/>轻量 HTTP 服务 :7888"]
    API --> H["prompt_harness.py<br/>三引擎智能路由与编译"]
    H -->|"本地破甲 (默认)<br/>纯 CPU 零占显存"| LLM["llama-server :8080<br/>Huihui-Qwen3-8B-abliterated-v2"]
    H -->|"负面词反投毒护盾<br/>+ 拒答检测 + camera清洗"| WF["ComfyUI 官方 Blueprint<br/>动态工作流构建器"]
    WF --> Comfy["ComfyUI Engine :8188<br/>RTX 显卡推理"]
    Comfy --> Sync["_sync_comfy_output()<br/>自动同步 + WebP 缩略图"]
    Sync --> Out["本地输出目录 + studio_history.json<br/>自动分类 / 搜索 / 全屏检视"]
```

---

## 🔥 核心特性

- **三模式智能提示词引擎（`prompt_harness.py`）**
  - **本地破甲（默认）**：基于 `llama-server` 纯 CPU（`-ngl 0`）运行 `Huihui-Qwen3-8B-abliterated-v2`（4.68 GB），零显存占用、1.7 秒冷启动、支持 `--reasoning-budget 0` 与 `repeat_penalty=1.15` 防超时复读；自动按目标底模输出 Danbooru 标签或摄影自然语言。
  - **直接出图（`direct`）**：英文/标签 100% 原样透传；输入纯中文且目标为纯英文 CLIP 底模（Pony / Illustrious / RealVisXL）时，自动调用本地破甲模型做 **1:1 忠实直译**，彻底避免 SDXL CLIP 读不懂中文出废图。
  - **云端精修（`minimax`）**：可选走云端 MiniMax API 处理常规场景及 **MiniMax H3 5 段式视频分镜提示词**。
  - **负面词反投毒护盾 + 拒答检测器**：自动剔除任何误写入 `negative` 的审查词，防止画面被反向洗白；并硬锁定 `local` / `direct` 绝不自动路由到有限制模型。
- **全能创作闭环 & 实时遥测（`simple_studio.py` v7.0）**
  - **纯标准库 WebSocket 实时潜空间预览 + 步数进度条**：无需任何第三方库，直连 ComfyUI `/ws` 同步解析二进制 `latent2rgb` 实时生图预览帧与 `采样进度 X / N 步`，看着画面逐步成形；
  - **后台连续任务队列（Generation Queue）**：出图过程中输入框不锁死，继续打字按 `Enter` 自动 `+ 入队` 排队连发（最多 10 条），支持一键清空队列；
  - **专属互动看板娘（Aura 酱）& Kuro Atelier 动画体系**：原创双资产（全身透明立绘 + 独立 Q 版品牌头像），具备 6 种情绪状态机、弹簧微动效、星光粒子庆祝、3 套一键主题与可折叠悬浮球；
  - **星标收藏夹、历史提示词 & PNG 元数据读图复刻**：一键点亮 `★ 收藏` 筛选神图；最近 24 条历史词一键回填；拖入或上传任意 ComfyUI / WebUI PNG 自动提取正负面提示词、Seed、Steps 与 CFG；
  - **真·局部人脸精修（FaceDetailer）& 交互式原图对比**：内置 `Ultralytics YOLO` → `MediaPipe` → 全图低噪三级自动回退，修脸/精修/超分/抠图/以图生图自动开启左右分屏对比滑块；
  - **显存一键释放 & 引擎体检面板**：实时显示 GPU 型号与显存占用，支持 `/api/free_vram` 秒级卸载模型（实测单次释放 6.5 GB+）、`/api/shutdown_engines` 一键关闭后台引擎，以及 9 大底模权重缺失绿灯体检；
  - 批量连出（1/2/4 张）实时逐张可见，支持一键 **停止生成（`/api/cancel`）** 与最多 3 个 LoRA 防冲突链式挂接。
- **极简部署 & 零黑框桌面启动**
  - 纯 Python 标准库 + `Pillow`，前端单 HTML 文件零构建步骤；
  - 内置 [start_silent.py](start_silent.py)，Windows 下配合 `pythonw.exe` 快捷方式可**完全隐藏命令行黑框静默启动**并自动拉起浏览器。

---

## 🚀 5 分钟快速上手

### 1. 克隆项目与安装依赖
```bash
git clone https://github.com/niuzipai-gif/aura-studio.git
cd aura-studio
pip install -r requirements.txt
```

### 2. 配置本机路径
复制配置模板并填写你的 ComfyUI、输出目录及本地 `llama-server` 路径：
```bash
cp config.example.json config.local.json
```
编辑 `config.local.json`（已加入 `.gitignore`，不会误提交个人路径）：
```json
{
  "host": "127.0.0.1",
  "port": 7888,
  "comfy_api": "http://127.0.0.1:8188",
  "out_dir": "./outputs",
  "comfy_py": "C:/ComfyUI_windows_portable/python_embeded/python.exe",
  "comfy_dir": "C:/ComfyUI_windows_portable/ComfyUI",
  "llama_server_exe": "C:/llm/llama-server.exe",
  "local_gguf_path": "C:/llm/Huihui-Qwen3-8B-abliterated-v2.Q4_K_M.gguf"
}
```
> 也支持直接通过环境变量覆盖：`AURA_PORT`、`AURA_COMFY_DIR`、`AURA_OUT_DIR`、`AURA_LLM_GGUF`、`AURA_LLAMA_EXE`。

### 3. 推荐模型清单（全部免费开放权重）

| 用途 | 推荐仓库（Hugging Face） | 放置目录（相对 `ComfyUI/models/`） |
| :--- | :--- | :--- |
| **本地破甲翻译 LLM** | `mradermacher/Huihui-Qwen3-8B-abliterated-v2-GGUF` (`Q4_K_M`) | 自定义 `llm/` 目录 |
| **极速写实主力** | `Comfy-Org/z_image_turbo` (`int8_convrot` + `qwen_3_4b_fp8` + `ae.safetensors`) | `diffusion_models/`、`text_encoders/`、`vae/` |
| **写实抓拍主力** | `krea/Krea-2-Turbo` + `f23gg/Krea-2-NSFW-V5` LoRA | `diffusion_models/`、`loras/krea2/` |
| **二次元美学主力** | `circlestone-labs/Anima` (`anima-aesthetic-v1.1` + `qwen_3_06b_base`) | `diffusion_models/`、`text_encoders/` |
| **二次元无限制主力** | `Ine007/waiNSFWIllustrious_v140` | `checkpoints/` |
| **真人无限制主力** | `cyberdelia/CyberRealisticPony` (`V9.0a_FP16`) | `checkpoints/` |
| **透明抠图 / 2× 超分 / 局部修脸** | `Comfy-Org/BiRefNet-v2` + `RealESRGAN_x4plus.pth` + `Bingsu/adetailer` (`face_yolov8n.pt`) | `background_removal/`、`upscale_models/`、`ultralytics/bbox/` |

### 4. 启动画布
```bash
# 命令行启动
python simple_studio.py

# 或 Windows 无黑框静默启动（推荐绑到桌面快捷方式）
pythonw start_silent.py
```
浏览器自动打开 `http://127.0.0.1:7888` 即可开始创作！

---

## 📁 目录结构

```text
aura-studio/
├── simple_studio.py        # 后端 HTTP 服务、ComfyUI 官方 Blueprint 工作流与图库缩略图缓存
├── prompt_harness.py       # 三引擎提示词路由、破甲翻译、反投毒护盾与 H3 视频分镜编译
├── studio_ui.html          # 单文件 Kuro Atelier × Apple 毛玻璃前端（含看板娘、3 套主题、对比滑块、全屏详情）
├── assets/                 # 原创看板娘透明立绘（aura_mascot.png）与独立 Q 版头像（aura_chibi_avatar.png）
├── start_silent.py         # Windows 无黑框静默启动器
├── config.example.json     # 路径配置模板（复制为 config.local.json 使用）
├── requirements.txt        # 仅依赖 Pillow
├── swarmui_anime_girl.ico  # 桌面快捷方式图标
└── docs/                   # README 实机截图与多模型对比图
```

---

## 📄 开源协议

本项目基于 [MIT License](LICENSE) 开源，仅供个人本地创作与技术研究使用。
