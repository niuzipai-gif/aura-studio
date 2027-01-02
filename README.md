<div align="center">

# 🎨 Aura Studio v13.3 · Local Nano Banana & Character Atelier

**本地无限制多模态 AI 创作工作台：MiniMax-H3-Image 6 步换角色 / 只当参考画新图 + 真人抓拍感（反 AI 塑胶味）+ 纯 CPU Qwen3-VL-8B 读图规划与自检修复 + Qwen-Image 2.1 全能旗舰 + 独立 Konva 局绘画布**  
**原生中英文精准理解 · 多轮指令改图 · 非阻塞并发队列 · 离线 Whisper 语音输入 · 1024 原生 YOLO 修脸 · 43 项无显卡单元测试**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Backend ComfyUI](https://img.shields.io/badge/Backend-ComfyUI%20API-111111)](https://github.com/comfyanonymous/ComfyUI)
[![MiniMax-H3-Image](https://img.shields.io/badge/Swap-MiniMax--H3--Image%206--Step-2563EB)](https://huggingface.co/Comfy-Org/MiniMax-H3-Image)
[![Qwen-Image 2.1 Omni](https://img.shields.io/badge/Engine-Qwen--Image%202.1%20Omni%20v0.2-8B2635)](https://huggingface.co/chatrlabs/chatrlabs-omni-lora-v0.2)
[![License MIT](https://img.shields.io/badge/License-MIT-28CD41)](LICENSE)

</div>

---

## ✨ v13.0 – v13.3 核心进化

### 1. 真人抓拍感（Anti-AI-Gloss）+「只当参考」无限制自动分流（v13.2 – v13.3）
- **「真人抓拍感」一键去 AI 塑胶味（v13.3）**：左栏新增一键开关，吸收真实手机/纪实摄影的 **冷暖暗部色温反差 + 自然碎发与暗部细颗粒 + 反影棚精修/反 HDR 磨皮禁令**；静图严格隔离 `720p` / `动态拖影` / `滚动快门` / `压缩块` 等视频劣化词，二次元底模与动漫提示词自动跳过；`h3_video` 5 段式视频分镜同步补入光学呼吸感与 `no gibberish speech` 防乱码音频声明。
- **「只当参考」人物生新图**：图只负责锁定人物身份（支持「整个人」或「只要长相」），按提示词画全新姿势、构图和多人同框；打字自动识别「换场景/换姿势」切 **只当参考**、「把背景/衣服改成…」切 **在图上改**；出图后保留参考人物可连续换场景。
- **H3 基础权重拆分 + 本地无限制自动回退（v13.3）**：「只当参考」仅需 MiniMax-H3-Image 基础三件套（不强求安装 Swap LoRA）；命中成人/无限制描述时不再硬报错，而是自动跳过 H3 无缝回退至 **Qwen 2.1 + Uncensored Omni v0.2** 本地无限制链路。
- **读图提速与体检升级（v13.3）**：角色脸部特写将「睁闭眼 + 神态表情」合并为单次 VLM 识别（每张新角色少一次纯 CPU 视觉编码），实时透出分步读图进度；引擎体检面板新增 **MiniMax-H3-Image 底模 / Swap LoRA 绿灯检测**，并扩充至 **43 项无显卡单元测试**。

### 2. MiniMax-H3-Image 6 步换角色工作流（v13.0 – v13.1）
- **更快更像的默认换角引擎**：换角色默认调用 [MiniMax-H3-Image](https://huggingface.co/Comfy-Org/MiniMax-H3-Image) + [akatz-ai 角色替换 LoRA](https://huggingface.co/akatz-ai/MiniMax-H3-Image-Character-Swap-LoRA)（6 步、`CFG 1.0`），同时将本地读图识别到的发型细节、瞳色与睁闭眼特征精准补入提示词；未下载 H3 权重或触发无限制 LoRA 意图时，自动回退至 **Qwen 2.1 换角色流程**。
- **更顺手的换角色交互**：
  - **神态跟新角色**：表情与气质默认跟随新角色（可选「保留原表情」）；输入角色设定图时自动补裁一张头部特写作第三参考图。
  - **最近用过的角色**一键复选；连续更换不同角色时默认回溯最初底图，防止多次迭代走样。
  - **批量流式出图**：支持一次出 1 / 2 / 4 张，先画完的优先上屏，同组结果在左上角快速切换；出图期间点「再来一张」自动进入排队。
  - **资源自动让路**：绘图引擎纯后台启动（不再弹出 ComfyUI 网页）；本地读图助手读完即退出，立即释放约 8 GB 内存给 H3 / ComfyUI 推理。

### 3. 纯 CPU 视觉规划、读图缓存与两步自检修复（v12.0 – v12.2 · `swap_engine.py`）
核心换角色规划与自检逻辑已完整模块化至 `swap_engine.py`，附带 **38 项纯本地无显卡单元测试**（`python -m unittest discover -s tests`）：
- **零显存读图规划**：本地 `Huihui-Qwen3-VL-8B-abliterated` 以纯 CPU 运行，自动识别主体、配角、道具与人脸框；对辫子/发髻逐个数清，头部放大裁切后再复核睁闭眼，避免整图误判污染提示词。
- **Qwen 2.1 像素级保真备用链路**：
  - **穿原图衣 / 只换脸**：只重画头部并无缝贴回原图，身体、衣物与背景 100% 保留原图像素与分辨率。
  - **换整个人两步法**：先换头、再换衣、最后把未改动背景贴回原图，彻底解决单次提示词顾此失彼。
- **读图缓存 + 谨慎自检 + 完整可复现**：基于 SHA-256 复用已读过的底图/角色图；自检采用「先怀疑、再放大特写复核」，没有确认缺陷绝不乱改图，有缺陷仅局部重绘选区；每张成图均保存参考图校验值、完整参数与工作流，重启后依然一键「再来一张」。

### 4. Qwen-Image 2.1 全能旗舰与工作室体验（v10.0 – v11.2）
- **原生双档出图 + 智能无限制分流**：常规与二次元精绘直走 **原版 Qwen-Image 2.1（26 步，CFG 4.0）** 保证最高解剖与物理准确度；极速预览（8 步，~6s）或检测到无限制意图时自动挂载 **Uncensored Omni v0.2 LoRA**。
- **独立局绘与无缝扩图画布（`/canvas`）**：基于开源 **Konva.js v9** + 后端 **`ComfyUI-Inpaint-CropAndStitch` + `DifferentialDiffusion`**，一键完成涂抹局绘、智能消除与四边无缝扩图。
- **非阻塞创作 + 离线语音 + 1024 修脸**：右上角轻悬浮进度卡支持边画边排新任务（`Alt+N`）、本地离线 Whisper 语音转写（`Alt+V`）、1024 原生 SDXL YOLO FaceDetailer 与软删除回收站。

---

## 🏆 实机压测与界面一览

### 1. 原生中文复杂指令直出（6.0s / 张 · 零外部翻译）
> 左上：雨夜东京双人左右属性精准绑定（1344×768 · 6.0s）｜右上：二次元凌空电光斩击大动作（832×1216 · 6.0s）  
> 左下：中文商业咖啡海报「晨光咖啡 / 2026 限定手冲」零错字（1024×1024 · 6.1s）｜右下：高清金发肖像参考角色（832×1216 · 6.1s）

![Qwen 2.1 Omni 文生图 4 场景实测](docs/omni_t2i_grid.jpg)

### 2. 原生指令改图、多轮连续编辑 & 双图一键换角色
> 左上：单图指令换装/换香槟/换夜景天台（11.6s）｜右上：基于上轮结果多轮加雨伞与夜雨，人物身份零漂移（11.2s）  
> 左下：真人 → 真人双图换角色，精确保留法拉利赛车服、可乐瓶与光线（19.8s）｜右下：二次元 → 真人跨次元换角色（开启「统一真人」自然融合为写实 Cosplay · 19.9s）

![Qwen 2.1 Omni 改图与双图换角色 4 场景实测](docs/omni_edit_swap_grid.jpg)

### 3. 双画质档位同种子直出对比：极速 8 步（6.9s） vs 精绘 24 步（22.9s）
> 相同种子 `20261230`：左为 `Turbo 8-step (CFG=1.0)` 6.9 秒极速出图；右为 `Standard 24-step (CFG=4.5)` 22.9 秒微距肤质与织物纹理精绘。

![8步极速 vs 24步精绘对比](docs/omni_8_vs_24.jpg)

### 4. 暖石美术馆三栏工作台、独立局绘画布 & 徕卡暗房
> 3 层材质层级（暖石画墙 `#EEECE7` × 丝绢双栏 `#F8F7F4` × 镜面浮雕白卡 `#FFFFFF`），支持一键切换 **徕卡暗房深色**、图库左边缘拖拽调宽多列、长按框选批量清理、实时显存遥测与底模绿灯体检。

![Aura Studio 主界面](docs/ui_main.png)

![Aura Canvas 独立局绘画布](docs/ui_canvas.png)

![Aura 看板娘欢迎页](docs/ui_hero.png)

![暗夜画室护眼模式](docs/ui_midnight.png)

![引擎体检与一键释放显存](docs/ui_health.png)

### 5. 前后分屏对比、全屏检视与多模型实测画廊
> 改图 / 换角色 / 修脸 / 超分完成后自动展示 **左修改前 / 右修改后** 对比；全屏检视支持 1×–6× 滚轮缩放、`F` 键收藏与 3 列缩略图快选。

![交互式前后分屏对比滑块](docs/ui_compare.png)

![全屏详情与图库预览](docs/ui_fullscreen.png)

![多模型实测画廊拼图](docs/showcase_grid.jpg)

> 更多换角色工程调优记录可参阅 [换角色学习笔记](docs/换角色学习笔记_20261231.md)。

---

## 📊 全引擎路线矩阵

| 引擎 / 底模 | 定位与限制标注 | 核心节点与默认配方 | 参考速度 (5070 Ti) |
| :--- | :--- | :--- | :---: |
| **`MiniMax-H3-Image`** | **⭐ 换角色 & 只当参考主力（6 步）** | `MiniMaxH3ImageConditioning` + `akatz-ai Character-Swap LoRA`（换角色挂载，只当参考卸载；6 步 / `CFG 1.0` / `euler simple`） | **极速 6 步** |
| **`Qwen 2.1 全能旗舰 (Omni v0.2)`** | 全能 · 文生图 / 改图 / 无限制换角色备用 | `TextEncodeQwenImage21` + 智能按需挂载 `Omni v0.2 LoRA` + `ModelSamplingFlux`（8 步 `CFG 1.0` / 26 步 `CFG 4.0–4.5`） | **6s / 22s** |
| **`Z-Image Turbo (ZIT)`** | 真人 · 极速写实 | `ModelSamplingAuraFlow(shift=3.0)` + `ConditioningZeroOut` + `res_multistep`（8 步 / `CFG 1.0`） | 10–13s |
| **`Krea 2 Turbo` + `NSFW-V5`** | 真人 · 写实抓拍（LoRA 解锁） | `EmptyLatentImage` + `qwen3vl_4b(krea2)` + 自适应 LoRA 权重（`0.50` / `0.80`） | 15–25s |
| **`CyberRealisticPony V9`** | 真人 · 破甲无限制主力 | `CLIPSetLastLayer(-2)` + `score_9` + `dpmpp_2m_sde / karras`（28 步 / `CFG 6.0`） | 18–24s |
| **`WAI-Illustrious v14`** | 二次元 · 破甲无限制主力 | `CLIPSetLastLayer(-2)` + Danbooru 标签 + `dpmpp_2m_sde`（26 步 / `CFG 5.5`） | 16–20s |
| **`Anima Aesthetic 1.1`** | 二次元 · 原生无限制美学 | `EmptyLatentImage` + `er_sde / simple`（28 步 / `CFG 4.0`） | 26–30s |
| **`RealVisXL V5.0`** | 真人 · 摄影写实无限制 | SDXL 官方摄影工作流 + 1024 原生 FaceDetailer | 18–22s |

---

## 🧠 系统架构设计（v13.3）

```mermaid
flowchart LR
    U["用户中文 / 语音(Whisper) / 角色与底图<br/>或 Ctrl+V 粘贴截图"] --> UI["studio_ui.html & canvas_ui.html<br/>暖石美术馆前端 + 真人抓拍开关 + Konva 画布"]
    UI --> API["simple_studio.py v13.3<br/>轻量 HTTP 服务 :7888 + 非阻塞队列"]
    API -->|"换角色 / 只当参考"| SE["swap_engine.py<br/>读图缓存 + 局部贴回 + 两步放大自检"]
    SE -->|"纯 CPU 0 显存读图<br/>读完自动释放内存"| VLM["Huihui-Qwen3-VL-8B-abliterated<br/>本地 llama-server :8080"]
    SE -->|"默认 6 步极速路线"| H3["MiniMax-H3-Image + Swap LoRA<br/>ComfyUI :8188"]
    SE -->|"无 H3 / 触发无限制回退"| QVL["Qwen-Image 2.1 / Omni v0.2<br/>ComfyUI :8188"]
    API -->|"文生图 / 单图改图"| QVL
    API -->|"破甲擦边 / SDXL / H3 视频分镜"| PH["prompt_harness.py<br/>三引擎路由 + 破甲翻译 + 导演分镜"]
    PH --> Comfy["ComfyUI Engine :8188<br/>WebSocket 实时预览 + 600s 繁忙容忍"]
    H3 --> Sync["_sync_comfy_output()<br/>自动分类 + WebP 缩略图 + 参数复现 + 回收站"]
    QVL --> Sync
    Comfy --> Sync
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

### 3. 核心推荐模型清单

#### A. MiniMax-H3-Image 换角色 & 只当参考（v13 推荐）
可放在 `ComfyUI/models/` 或 `extra_model_paths.yaml` 指定的目录，缺任一文件将自动回退至 Qwen 2.1：

| 文件 | 目录 | 大小 | 来源 |
| :--- | :--- | :---: | :--- |
| `minimax_h3_image_pruned_w4a8.safetensors`（或 `int8_convrot`） | `diffusion_models/` | 12.5 GB | `Comfy-Org/MiniMax-H3-Image` |
| `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` | `text_encoders/` | 15.7 GB | `Comfy-Org/MiniMax-H3-Image` |
| `minimax_h3_image_vae_fp16.safetensors` | `vae/` | 1.2 GB | `Comfy-Org/MiniMax-H3-Image` |
| `h3_image_character_swap_v1.safetensors` | `loras/` | 0.16 GB | `akatz-ai/MiniMax-H3-Image-Character-Swap-LoRA` |

> **许可证提示**：MiniMax-H3-Image 遵循 MiniMax 社区许可证，不适用于欧盟、英国、韩国和美国地区；年收入超过 100 万美元或对外提供在线商业服务需另行申请授权。

#### B. Qwen 2.1 全能主力、视觉规划与辅助权重

| 用途 | 推荐仓库（Hugging Face） | 放置目录（相对 `ComfyUI/models/`） |
| :--- | :--- | :--- |
| **⭐ Qwen 2.1 全能旗舰主力** | `Comfy-Org/Qwen-Image_ComfyUI`（`qwen_image_2.1_int8_convrot` + `qwen3vl_8b_w4a8` + `qwen_image_2.1_vae_bf16`） | `diffusion_models/`、`text_encoders/`、`vae/` |
| **⭐ Uncensored Omni v0.2 + 8步 Turbo** | `chatrlabs/chatrlabs-omni-lora-v0.2`（`bf16` + `turbo-v0.2-8step-fp32`） | `loras/qwen/` |
| **纯 CPU 读图视觉大脑 & 破甲翻译** | `Huihui-Qwen3-VL-8B-Instruct-abliterated`（GGUF + mmproj） / `Huihui-Qwen3-8B-abliterated-v2` | 自定义 `llm/` 目录 |
| **真人 / 二次元破甲主力** | `cyberdelia/CyberRealisticPony`（`V9.0a_FP16`） & `Ine007/waiNSFWIllustrious_v140` | `checkpoints/` |
| **透明抠图 / 超分 / 局部修脸** | `Comfy-Org/BiRefNet-v2` + `RealESRGAN_x4plus.pth` + `Bingsu/adetailer`（`face_yolov8n.pt`） | `background_removal/`、`upscale_models/`、`ultralytics/bbox/` |

### 4. 启动画布与运行单元测试
```bash
# 运行核心换角色与提示词引擎单元测试（无需显卡）
python -m unittest discover -s tests -v

# 命令行启动画布
python simple_studio.py

# 或 Windows 无黑框静默启动（推荐绑到桌面快捷方式）
pythonw start_silent.py
```
浏览器打开 `http://127.0.0.1:7888` 即可开始创作！

---

## 📁 目录结构

```text
aura-studio/
├── simple_studio.py        # 后端 HTTP 服务 v13.3、MiniMax-H3 / Qwen 2.1 路由、H3 体检绿灯与软删除回收站
├── swap_engine.py          # 换角色与「只当参考」提示词、SHA-256 读图缓存、单次脸部特写读图与两步放大自检
├── prompt_harness.py       # 三引擎提示词路由、破甲翻译、真人抓拍感反影棚精修与 H3 视频分镜编译
├── tests/
│   └── test_swap_engine.py # 43 项无显卡单元测试（覆盖换角色、只当参考、无限制回退、真人抓拍、H3 体检与像素贴回）
├── studio_ui.html          # 单文件暖石美术馆 / 徕卡暗房前端（含看板娘、换角色/只当参考自动切换、离线语音、悬浮进度卡）
├── canvas_ui.html          # 独立 Konva.js v9 涂抹局绘 / 智能消除 / 无缝扩图画布 (/canvas)
├── assets/                 # 看板娘透明立绘、Q 版头像、圆角 Favicon 与离线字体
├── start_silent.py         # Windows 无黑框静默启动器
├── config.example.json     # 路径配置模板（复制为 config.local.json 使用）
├── requirements.txt        # Python 依赖
└── docs/                   # README 实机截图、压测对比图与换角色调优笔记
```

---

## 📄 开源协议

本项目基于 [MIT License](LICENSE) 开源，仅供个人本地创作与技术研究使用。
