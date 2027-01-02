<div align="center">

# 🎨 Aura Studio v10.0 · Local Nano Banana & Gallery Atelier

**本地无限制多模态 AI 创作工作台：Qwen-Image 2.1 Omni v0.2（8步极速 / 24步精绘） + 双图一键换角色 + 独立 Konva 局绘画布**  
**原生中英文精准理解 · 多轮指令改图 · 非阻塞悬浮进度卡 · 离线 Whisper 语音输入 · 1024 原生 YOLO 修脸 · 软删除回收站**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Backend ComfyUI](https://img.shields.io/badge/Backend-ComfyUI%20API-111111)](https://github.com/comfyanonymous/ComfyUI)
[![Qwen-Image 2.1 Omni](https://img.shields.io/badge/Engine-Qwen--Image%202.1%20Omni%20v0.2-8B2635)](https://huggingface.co/chatrlabs/chatrlabs-omni-lora-v0.2)
[![License MIT](https://img.shields.io/badge/License-MIT-28CD41)](LICENSE)

</div>

---

## 🚀 v10.0 核心跃升：本地 Nano Banana / GPT-Image 级架构

- **Qwen-Image 2.1 + Uncensored Omni v0.2 + 8-Step Turbo（默认主力引擎）**
  - 原生内置 **Qwen3-VL-8B** 多模态视觉语言编码器，**零外部 LLM 二次翻译失真**，直接理解复杂中文动作、多主体左右空间绑定、中文海报排版与物理互动，RTX 5070 Ti 实测 **6 秒出图**。
  - 左栏一键切换双画质档位：**极速 8 步（~6s，Turbo LoRA）** vs **精绘 24 步（~22s，Standard Omni v0.2 自动 CFG=4.5）**，兼顾极速试错与徕卡微距肤质大片。
  - 改图与换角色阶段自动按 `<image1>` 真实纵横比动态对齐 `ModelSamplingFlux` 分辨率，彻底消除比例漂移。
- **原生双图一键换角色（Character Swap）**
  - 浏览任意作品点击底部 **「换角色」**，从右侧图库点选或直接拖入 `<image2>` 角色参考图；支持 **换整个人 / 只换脸 / 穿原图衣** 三种替换范围，以及 **沿用底图 / 统一真人（Cosplay 融合）/ 统一二次元** 三档画风统一，支持 `⇄ 互换` 与完成后自动展示 **左修改前 / 右修改后** 并排对比。
- **非阻塞并发体验 + 100% 离线语音 + 1024 原生修脸**
  - **右上角轻悬浮进度卡**：渲染中彻底告别全屏毛玻璃遮挡，可随时点击左栏 **「生成新图 (Alt+N)」** 回到空白画布准备下一张并自动排入队列。
  - **离线 Whisper 语音输入（`Alt+V`）**：本地离线转写，说完按 `Enter` 直接出图。
  - **1024 原生 SDXL YOLO FaceDetailer**：修复传统 512 裁切马赛克，使用 `guide_size=1024` + 独立特写人像词 + `dpmpp_2m / karras` 实现清晰零伪影修脸。

---

## v13.0：换角色改用现成的 H3 换角色模型

换角色默认使用 [MiniMax-H3-Image](https://huggingface.co/Comfy-Org/MiniMax-H3-Image) 和 [akatz-ai 的角色替换 LoRA](https://huggingface.co/akatz-ai/MiniMax-H3-Image-Character-Swap-LoRA)，按作者的 6 步工作流出图；读图得到的发型、瞳色和眨眼仍会补进提示词。没有下载这些文件，或要求里触发了无限制 LoRA 时，自动退回下面的 Qwen 流程。

| 文件 | 目录 | 大小 |
| --- | --- | --- |
| `minimax_h3_image_pruned_w4a8.safetensors`（或 `int8_convrot`） | `diffusion_models/` | 12.5 GB |
| `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` | `text_encoders/` | 15.7 GB |
| `minimax_h3_image_vae_fp16.safetensors` | `vae/` | 1.2 GB |
| `h3_image_character_swap_v1.safetensors` | `loras/` | 0.16 GB |

可以放在 `ComfyUI/models/`，也可以放在 `extra_model_paths.yaml` 指定的目录。模型使用 MiniMax 社区许可证：不适用于欧盟、英国、韩国和美国；年收入超过 100 万美元或对外提供在线服务需另行申请授权。

### v13.1：更顺手的换角色页面

- **神态跟新角色**：表情和气质默认用新角色自己的，也可以选“保留原表情”；有设定图时会另给一张头部特写作参考。
- **最近用过的角色**一点就选；接着换别的角色时默认从最初的原图出发，不会越换越走样。
- 一次可出 1 / 2 / 4 张，先画好的先显示，同组结果在左上角挑；“再来一张”在出图时也能点，会自动排队。
- 绘图引擎只在后台运行，不再打开 ComfyUI 网页；读图助手读完即退出，把内存让给出图。

## v12.2：Qwen 换角色流程（备用）

- **穿原图衣 / 只换脸**：只重画头部再贴回原图，身体、衣服、背景与原图一致，成图保持原图分辨率。
- **换整个人分两步**：先换头，再换衣服，最后把没变的背景贴回原图；动作、表情和眨眼跟随底图。角色图裁不出全身时，仍用一步完成。
- **发型和眼睛单独确认**：辫子和发髻数个数，头部放大后再判断睁眼、闭眼，避免把整图里的误读写进提示词。
- **先认人，再换人**：视觉模型只负责认出要换谁、旁边还有谁；姿势和发型直接看参考图，不再转成文字，减少凭空多出的道具和走样的姿势。
- **自动裁角色参考**：换整个人时裁出设定图里的单个全身，只换脸或保留原衣服时裁脸部，作为第三张参考图。
- **读过的图直接复用**：同一张底图和角色图再次使用时，不用重新启动视觉模型。
- **自检不乱改图**：没有确认缺陷就不生成；有缺陷时只重画那一小块，选区外的像素与原图相同，原图始终保留。
- **每张图可复现**：保存两张参考图的校验值、完整参数和工作流；「再来一张」按所选图片自己的参数重绘，重启后仍可用。

核心逻辑在 `swap_engine.py`，测试命令：`python -m unittest discover -s tests`

---

## 🏆 v10.0 实机 8 场景压测与 8 步 / 24 步画质对比（RTX 5070 Ti 16GB）

### 1. 原生中文复杂指令直出（6.0s / 张 · 零外部翻译）
> 左上：雨夜东京双人左右属性精准绑定（1344×768 · 6.0s）｜右上：二次元凌空电光斩击大动作（832×1216 · 6.0s）  
> 左下：中文商业咖啡海报「晨光咖啡 / 2026 限定手冲」零错字（1024×1024 · 6.1s）｜右下：高清金发肖像参考角色（832×1216 · 6.1s）

![Qwen 2.1 Omni 文生图 4 场景实测](docs/omni_t2i_grid.jpg)

### 2. 原生指令改图、多轮连续编辑 & 双图一键换角色（11–19s / 张）
> 左上：单图指令换装/换香槟/换夜景天台（11.6s）｜右上：基于上轮结果继续多轮加雨伞与夜雨，人物身份零漂移（11.2s）  
> 左下：真人 → 真人双图换角色，精确保留法拉利赛车服、可乐瓶与光线（19.8s）｜右下：二次元 → 真人跨次元换角色（开启「统一真人」自然融合为写实 Cosplay · 19.9s）

![Qwen 2.1 Omni 改图与双图换角色 4 场景实测](docs/omni_edit_swap_grid.jpg)

### 3. 双画质档位同种子直出对比：极速 8 步（6.9s） vs 精绘 24 步（22.9s）
> 相同种子 `20261230`：左为 `Turbo 8-step (CFG=1.0)` 6.9 秒极速出图；右为 `Standard 24-step (CFG=4.5)` 22.9 秒微距肤质与织物纹理精绘。

![8步极速 vs 24步精绘对比](docs/omni_8_vs_24.jpg)

---

## ✨ 界面一览（实机截图）

### 1. 暖石美术馆三栏工作台 · 实时画作环境背光 + 可拖宽极净图库
> 遵循旗舰前端工艺标准（`impeccable` + `taste-skill`）重塑的 3 层材质层级（暖石画墙 `#EEECE7` × 丝绢双栏 `#F8F7F4` × 镜面浮雕白卡 `#FFFFFF`），支持图库左边缘拖拽调宽多列、长按框选批量移入回收站、全局人种/画质档位/自动修脸控制。

![Aura Studio 主界面](docs/ui_main.png)

### 2. 独立局绘与无缝扩图画布（Aura Canvas · `/canvas`）
> 不覆盖主画室，独立路由 `/canvas` 直达：前端基于开源 **Konva.js v9**，后端直连 **`ComfyUI-Inpaint-CropAndStitch` + `DifferentialDiffusion`**，只对涂抹区域高清采样并无缝羽化拼回原图，一键完成 **涂抹局绘 / 智能消除 / 四边无缝扩图**。

![Aura Canvas 独立局绘画布](docs/ui_canvas.png)

### 3. 欢迎画布、徕卡暗房（Leica Darkroom）& 引擎体检
> 一键切换 **暖石美术馆浅色** 与 **徕卡暗房深色**；左栏内置实时显存遥测、**一键释放显存** 与 **10 大底模绿灯体检**。

![Aura 看板娘欢迎页](docs/ui_hero.png)

![暗夜画室护眼模式](docs/ui_midnight.png)

![引擎体检与一键释放显存](docs/ui_health.png)

### 4. 前后对比、全屏检视与多模型实测画廊
> 改图/换角色/修脸/超分完成后自动展示 **左修改前 / 右修改后** 并排或滑块对比；全屏检视支持 1×–6× 滚轮缩放、`F` 键收藏与 3 列缩略图快选。

![交互式前后分屏对比滑块](docs/ui_compare.png)

![全屏详情与图库预览](docs/ui_fullscreen.png)

![多模型实测画廊拼图](docs/showcase_grid.jpg)

---

## 📊 全引擎路线矩阵（10 大底模全就绪）

| 引擎 / 底模 | 定位与限制标注 | 核心节点与默认配方 | 单张耗时 (5070 Ti) |
| :--- | :--- | :--- | :---: |
| **`Qwen 2.1 全能旗舰 (Omni v0.2)`** | 全能 · 无限制主力（文生图/改图/换角色） | `TextEncodeQwenImage21` + `LoraLoaderBypassModelOnly` + `QwenImage21Cache` + `ModelSamplingFlux`（8步 `CFG 1.0` / 24步 `CFG 4.5`） | **6s / 22s** |
| **`Z-Image Turbo (ZIT)`** | 真人 · 极速写实 | `ModelSamplingAuraFlow(shift=3.0)` + `ConditioningZeroOut` + `res_multistep` (8 步 / CFG 1.0) | 10–13s |
| **`Krea 2 Turbo` + `NSFW-V5`** | 真人 · 写实抓拍（LoRA 解锁） | `EmptyLatentImage` + `qwen3vl_4b(krea2)` + 自适应 LoRA 权重 (`0.50` / `0.80`) | 15–25s |
| **`CyberRealisticPony V9`** | 真人 · 破甲无限制主力 | `CLIPSetLastLayer(-2)` + `score_9` + `dpmpp_2m_sde / karras` (28 步 / CFG 6.0) | 18–24s |
| **`WAI-Illustrious v14`** | 二次元 · 破甲无限制主力 | `CLIPSetLastLayer(-2)` + Danbooru 标签 + `dpmpp_2m_sde` (26 步 / CFG 5.5) | 16–20s |
| **`Anima Aesthetic 1.1`** | 二次元 · 原生无限制美学 | `EmptyLatentImage` + `er_sde / simple` (28 步 / CFG 4.0) | 26–30s |
| **`RealVisXL V5.0`** | 真人 · 摄影写实无限制 | SDXL 官方摄影工作流 + 1024 原生 FaceDetailer | 18–22s |

---

## 🧠 系统架构设计

```mermaid
flowchart LR
    U["用户中文 / 语音(Whisper) / 双图参考<br/>或 Ctrl+V 粘贴截图"] --> UI["studio_ui.html & canvas_ui.html<br/>暖石美术馆前端 + Konva 独立局绘画布"]
    UI --> API["simple_studio.py v10.0<br/>轻量 HTTP 服务 :7888 + 非阻塞队列"]
    API -->|"Qwen 2.1 Omni 路线<br/>零外部 LLM 直通"| QVL["Qwen3-VL-8B 多模态编码<br/>文生图 / 单图改图 / 双图换角色"]
    API -->|"破甲擦边 / SDXL 路线"| H["prompt_harness.py<br/>本地破甲 Huihui-Qwen3-8B (纯CPU)"]
    QVL --> Comfy["ComfyUI Engine :8188<br/>RTX 显卡推理 + WebSocket 实时预览"]
    H --> Comfy
    Comfy --> Sync["_sync_comfy_output()<br/>自动分类 + WebP 缩略图 + 回收站"]
```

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
  "local_gguf_path": "C:/llm/Huihui-Qwen3-8B-abliterated-v2.Q4_K_M.gguf",
  "local_vlm_gguf": "C:/llm/Huihui-Qwen3-VL-8B-Instruct-abliterated.Q4_K_M.gguf",
  "local_vlm_mmproj": "C:/llm/Huihui-Qwen3-VL-8B-Instruct-abliterated.mmproj-Q8_0.gguf"
}
```
> 也支持环境变量覆盖：`AURA_PORT`、`AURA_COMFY_DIR`、`AURA_OUT_DIR`、`AURA_LLM_GGUF`、`AURA_LLAMA_EXE`。

### 3. 核心推荐模型清单（全部开放权重）

| 用途 | 推荐仓库（Hugging Face） | 放置目录（相对 `ComfyUI/models/`） |
| :--- | :--- | :--- |
| **⭐ Qwen 2.1 全能旗舰主力** | `Comfy-Org/Qwen-Image_ComfyUI` (`qwen_image_2.1_int8_convrot` + `qwen3vl_8b_w4a8` + `qwen_image_2.1_vae_bf16`) | `diffusion_models/`、`text_encoders/`、`vae/` |
| **⭐ Uncensored Omni v0.2 + 8步 Turbo** | `chatrlabs/chatrlabs-omni-lora-v0.2` (`bf16` + `turbo-v0.2-8step-fp32`) | `loras/qwen/` |
| **本地破甲翻译 LLM** | `mradermacher/Huihui-Qwen3-8B-abliterated-v2-GGUF` (`Q4_K_M`) | 自定义 `llm/` 目录 |
| **真人 / 二次元破甲主力** | `cyberdelia/CyberRealisticPony` (`V9.0a_FP16`) & `Ine007/waiNSFWIllustrious_v140` | `checkpoints/` |
| **透明抠图 / 超分 / 局部修脸** | `Comfy-Org/BiRefNet-v2` + `RealESRGAN_x4plus.pth` + `Bingsu/adetailer` (`face_yolov8n.pt`) | `background_removal/`、`upscale_models/`、`ultralytics/bbox/` |

### 4. 启动画布
```bash
# 命令行启动
python simple_studio.py

# 或 Windows 无黑框静默启动（推荐绑到桌面快捷方式）
pythonw start_silent.py
```
浏览器打开 `http://127.0.0.1:7888` 即可开始创作！

---

## 📁 目录结构

```text
aura-studio/
├── simple_studio.py        # 后端 HTTP 服务 v10.0、Qwen 2.1 Omni 双图换角色、1024 FaceDetailer 与软删除回收站
├── prompt_harness.py       # 三引擎提示词路由、破甲翻译、反投毒护盾与 H3 视频分镜编译
├── swap_engine.py          # 换角色提示词、读图缓存、自检与局部修复合成
├── tests/                  # 单元测试（不需要显卡）
├── studio_ui.html          # 单文件暖石美术馆 / 徕卡暗房前端（含看板娘、双图换角色、离线语音、悬浮进度卡）
├── canvas_ui.html          # 独立 Konva.js v9 涂抹局绘 / 智能消除 / 无缝扩图画布 (/canvas)
├── assets/                 # 看板娘透明立绘、Q 版头像、圆角 Favicon 与离线字体
├── start_silent.py         # Windows 无黑框静默启动器
├── config.example.json     # 路径配置模板（复制为 config.local.json 使用）
├── requirements.txt        # Python 依赖
└── docs/                   # README 实机截图与 v10.0 压测对比图
```

---

## 📄 开源协议

本项目基于 [MIT License](LICENSE) 开源，仅供个人本地创作与技术研究使用。
