#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Aura Studio / 极简 AI 画布后端（v4）
核心能力：
  - 三引擎提示词中间层：云端 MiniMax-M3.1-Flash / 本机 Qwen3.6-35B-A3B（纯CPU零占显存按需拉起）/ 直连跳过
  - 文生图 + 以图生图（Img2Img，支持三档重绘幅度 denoise）
  - BiRefNet-V2 发丝级真·透明背景 RGBA PNG 抠图（自动与原图合成透明通道）
  - 轻量 history.json 作品元数据档案（记录中文原话、精炼词、模型、画幅、种子）
  - 一键再来一张（复用精炼词省 Token）、连出 1/2/4 张、删除废图
"""
import base64
import hashlib
import importlib.util
import io
import json
import math
import mimetypes
import os
import random
import re
import shutil
import socket
import struct
import subprocess
import threading
import webbrowser
import time
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from PIL import Image

import prompt_harness
import swap_engine

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def _load_runtime_config():
    cfg = {}
    for fn in ("config.json", "config.local.json"):
        p = os.path.join(BASE_DIR, fn)
        if os.path.isfile(p):
            try:
                cfg.update(json.loads(open(p, "r", encoding="utf-8").read()))
            except Exception:
                pass
    return cfg

_CFG = _load_runtime_config()
HOST = os.environ.get("AURA_HOST", _CFG.get("host", "127.0.0.1"))
PORT = int(os.environ.get("AURA_PORT", _CFG.get("port", 7888)))
COMFY_API = os.environ.get("AURA_COMFY_API", _CFG.get("comfy_api", "http://127.0.0.1:8188")).rstrip("/")
OUT_DIR = os.environ.get("AURA_OUT_DIR", _CFG.get("out_dir", os.path.join(BASE_DIR, "outputs")))
COMFY_PY = os.environ.get("AURA_COMFY_PY", _CFG.get("comfy_py", ""))
COMFY_DIR = os.environ.get("AURA_COMFY_DIR", _CFG.get("comfy_dir", os.path.join(BASE_DIR, "ComfyUI")))
REFSTYLE_DIR = os.path.join(COMFY_DIR, "custom_nodes", "ComfyUI-RefStyleLoRA")
LORAS_DIR = os.path.join(COMFY_DIR, "models", "loras")
LLAMA_SERVER_EXE = os.environ.get("AURA_LLAMA_EXE", _CFG.get("llama_server_exe", ""))
LOCAL_VLM_GGUF = os.environ.get("AURA_VLM_GGUF", _CFG.get("local_vlm_gguf", ""))
LOCAL_VLM_MMPROJ = os.environ.get("AURA_VLM_MMPROJ", _CFG.get("local_vlm_mmproj", ""))
LOCAL_GGUF_PATH = os.environ.get("AURA_LLM_GGUF", _CFG.get("local_gguf_path", ""))
if os.path.isfile(LOCAL_VLM_GGUF) and os.path.isfile(LOCAL_VLM_MMPROJ):
    LOCAL_GGUF_PATH = LOCAL_VLM_GGUF
elif not os.path.isfile(LOCAL_GGUF_PATH):
    fallback_gguf = ""
    if os.path.isfile(fallback_gguf):
        LOCAL_GGUF_PATH = fallback_gguf
UI_HTML_PATH = os.path.join(BASE_DIR, "studio_ui.html")
CANVAS_HTML_PATH = os.path.join(BASE_DIR, "canvas_ui.html")
ASSETS_DIR = os.path.join(BASE_DIR, "assets")
HISTORY_PATH = os.path.join(BASE_DIR, "Data", "studio_history.json")
VISION_CACHE_PATH = os.path.join(BASE_DIR, "Data", "vision_cache.json")
TRASH_DIR = os.path.join(BASE_DIR, "Data", "trash")
TRASH_META_PATH = os.path.join(TRASH_DIR, "trash_meta.json")
ASSET_THUMB_DIR = os.path.join(BASE_DIR, "Data", "asset_thumbs")
MY_ASSET_ROOTS = _CFG.get("my_asset_roots") or []

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(ASSETS_DIR, exist_ok=True)
os.makedirs(os.path.dirname(HISTORY_PATH), exist_ok=True)
os.makedirs(ASSET_THUMB_DIR, exist_ok=True)

MODEL_MAP = {
    "qwen_omni": {"name": "Qwen 2.1 全能旗舰（无限制 · 8步）", "steps": 8, "cfg": 1.0},
    "cyberpony": {"name": "CyberRealisticPony V9（真人 无限制主力）", "steps": 28, "cfg": 6.0},
    "wai_il": {"name": "WAI-Illustrious v14（二次元 无限制主力）", "steps": 26, "cfg": 5.5},
    "realvisxl": {"name": "RealVisXL V5.0（真人 摄影无限制）", "steps": 28, "cfg": 5.5},
    "anime25d": {"name": "二次元 2.5D IL（2.5D 无限制）", "steps": 26, "cfg": 5.5},
    "anima": {"name": "Anima Aesthetic 1.1（二次元 无限制）", "steps": 28, "cfg": 4.0},
    "krea2": {"name": "Krea 2 Turbo（真人 需LoRA解锁）", "steps": 8, "cfg": 1.0},
    "zit": {"name": "Z-Image Turbo（真人 极速写实）", "steps": 8, "cfg": 1.0},
    "flux3": {"name": "FLUX 3 Klein（通用 有限制）", "steps": 4, "cfg": 1.0},
    "qwen21": {"name": "Qwen-Image 2.1（原生多模态）", "steps": 20, "cfg": 3.5},
}

SIZE_MAP = {
    "sq": {"label": "方图 1024×1024", "w": 1024, "h": 1024},
    "port": {"label": "竖图 832×1216", "w": 832, "h": 1216},
    "land": {"label": "横图 1216×832", "w": 1216, "h": 832},
    "wide": {"label": "宽屏 1344×768", "w": 1344, "h": 768},
}

# H3 出新图时的画布（约 190 万像素，32 的倍数）
H3_SIZES = {"sq": (1408, 1408), "port": (1152, 1664), "land": (1664, 1152), "wide": (1824, 1024)}

STATE_LOCK = threading.Lock()
HISTORY_LOCK = threading.RLock()
QUEUE_LOCK = threading.Lock()
CANCEL_EVENT = threading.Event()
_COMFY_CLIENT_ID = "aura_studio_v7"
_COMFY_ALIVE_CACHE = {"ts": 0.0, "ok": False}
_GPU_STATS_CACHE = {"ts": 0.0, "data": None}
_OBJ_INFO_CACHE = {"ts": 0.0, "keys": set()}
_LIVE_PREVIEW = {"seq": 0, "ctype": "image/jpeg", "data": b""}
_ASR_LOCK = threading.Lock()
_ASR_MODEL = None
_ASR_MODEL_NAME = ""
JOB_QUEUE = []
STATE = {
    "busy": False,
    "stage": 0,
    "msg": "就绪",
    "last_file": "",
    "elapsed": 0.0,
    "started_at": 0.0,
    "error": "",
    "route_info": None,
    "completed": 0,
    "batch_total": 1,
    "progress_val": 0,
    "progress_max": 0,
    "progress_pct": 0,
    "progress_node": "",
    "preview_seq": 0,
    "check": None,
}
LAST_RUN = None
_LORA_CACHE = {}
_INSPIRE_CACHE = None
_SAFE_THUMB_RE = re.compile(r"^[a-zA-Z0-9_\-]+\.webp$")
_ALLOWED_IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp")
_ALLOWED_VIDEO_EXTS = (".mp4", ".webm", ".mov")
_ALLOWED_MEDIA_EXTS = _ALLOWED_IMAGE_EXTS + _ALLOWED_VIDEO_EXTS


def _safe_join(base_dir, rel_path):
    """安全拼接路径，使用 commonpath 防御 Windows 同前缀目录穿越。"""
    if not base_dir or not rel_path:
        return None
    try:
        base_norm = os.path.normpath(os.path.abspath(base_dir))
        rel_clean = str(rel_path).replace("/", os.sep).lstrip("\\/")
        full = os.path.normpath(os.path.abspath(os.path.join(base_norm, rel_clean)))
        if os.path.commonpath([base_norm, full]) != base_norm:
            return None
        return full
    except Exception:
        return None


def _cleanup_old_temp_inputs(max_age_sec=86400):
    """自动清理 ComfyUI/input 下超过 24 小时的 studio_* 临时输入文件。"""
    inp_dir = os.path.join(COMFY_DIR, "input")
    if not os.path.isdir(inp_dir):
        return
    now = time.time()
    try:
        for fn in os.listdir(inp_dir):
            if not fn.startswith(("studio_ref_", "studio_cut_", "studio_up_", "studio_mask_", "studio_face_", "studio_fix_")):
                continue
            fp = os.path.join(inp_dir, fn)
            if os.path.isfile(fp) and (now - os.path.getmtime(fp)) > max_age_sec:
                try:
                    os.remove(fp)
                except OSError:
                    pass
    except OSError:
        pass

ARCH_TO_MODELS = {
    "krea2": ["krea2"],
    "sdxl": ["cyberpony", "wai_il", "realvisxl", "anime25d"],
    "anima": ["anima"],
    "flux": ["flux3"],
    "zit": ["zit"],
    "qwen": ["qwen_omni", "qwen21"],
    "unknown": ["qwen_omni", "cyberpony", "wai_il", "realvisxl", "anime25d", "anima", "krea2", "zit", "flux3", "qwen21"],
}
ARCH_LABELS = {
    "krea2": "Krea 2",
    "sdxl": "SDXL / IL",
    "anima": "Anima",
    "flux": "FLUX",
    "zit": "Z-Image Turbo",
    "qwen": "Qwen 2.1",
    "video": "视频专用",
    "unknown": "通用",
}


def _read_safetensors_header(path):
    """仅读取 .safetensors 前置 JSON 头（0 显存、毫秒级），用于架构指纹识别。"""
    try:
        with open(path, "rb") as f:
            raw_len = f.read(8)
            if len(raw_len) < 8:
                return {}, []
            hdr_len = struct.unpack("<Q", raw_len)[0]
            if hdr_len <= 0 or hdr_len > 32 * 1024 * 1024:
                return {}, []
            hdr = json.loads(f.read(hdr_len).decode("utf-8", errors="ignore"))
        meta = hdr.get("__metadata__") if isinstance(hdr, dict) else {}
        if not isinstance(meta, dict):
            meta = {}
        keys = [k for k in hdr.keys() if k != "__metadata__"][:120] if isinstance(hdr, dict) else []
        return meta, keys
    except Exception:
        return {}, []


def _classify_lora_text(text):
    t = (text or "").lower()
    if any(k in t for k in ("minimax", "h3_turbo", "ltx", "wan2", "wan_2", "hunyuanvideo")):
        return "video"
    if any(k in t for k in ("krea2", "krea 2", "krea_2")):
        return "krea2"
    if "anima" in t:
        return "anima"
    if any(k in t for k in ("flux3", "flux.1", "flux1", "flux_", "flux-", "kontext")):
        return "flux"
    if any(k in t for k in ("zimage", "z-image", "zit")):
        return "zit"
    if "qwen" in t:
        return "qwen"
    if any(k in t for k in ("sdxl", "illustrious", "noobai", "pony", "xl_base", "sd_xl")):
        return "sdxl"
    return "unknown"


def _detect_lora_arch(full_path, rel_posix):
    # 1) 路径明显为视频模型先隔离
    if _classify_lora_text(rel_posix) == "video":
        return "video"
    # 2) Sidecar 元数据
    base_no_ext = os.path.splitext(full_path)[0]
    for suf in (".rgthree-info.json", ".civitai.info", ".json"):
        sp = base_no_ext + suf if suf != ".rgthree-info.json" else full_path + suf
        if os.path.isfile(sp):
            try:
                sc = json.loads(open(sp, "r", encoding="utf-8", errors="ignore").read())
                bm = sc.get("baseModel") or sc.get("base_model") or ""
                det = _classify_lora_text(str(bm))
                if det != "unknown":
                    return det
            except Exception:
                pass
    # 3) Safetensors 头元数据 + 张量键架构指纹
    meta, tkeys = _read_safetensors_header(full_path)
    meta_blob = " ".join(
        str(meta.get(k) or "")
        for k in ("ss_base_model_version", "modelspec.architecture", "base_model", "ss_sd_model_name", "modelspec.implementation")
    )
    det = _classify_lora_text(meta_blob)
    if det != "unknown":
        return det
    kblob = " ".join(tkeys).lower()
    if any(sig in kblob for sig in ("text_fusion", "attn.gate", "attn_gate", "time_mod_proj")):
        return "krea2"
    if "double_blocks" in kblob and "single_blocks" in kblob:
        return "flux"
    if any(sig in kblob for sig in ("lora_te2_", "conditioner_embedders_1", "label_emb")):
        return "sdxl"
    # 4) 路径与文件名关键词兜底
    return _classify_lora_text(rel_posix)


def scan_local_loras():
    """扫描本机 ComfyUI/models/loras（缓存按 mtime+size 命中，防跨底模串库）。"""
    results = []
    if not os.path.isdir(LORAS_DIR):
        return results
    for root, _dirs, files in os.walk(LORAS_DIR):
        for fn in files:
            if not fn.lower().endswith(".safetensors"):
                continue
            full = os.path.join(root, fn)
            rel = os.path.relpath(full, LORAS_DIR)
            rel_posix = rel.replace("\\", "/")
            try:
                st = os.stat(full)
                sig = (st.st_mtime, st.st_size)
            except OSError:
                continue
            cached = _LORA_CACHE.get(rel_posix)
            if cached and cached.get("_sig") == sig:
                arch = cached["arch"]
            else:
                arch = _detect_lora_arch(full, rel_posix)
                _LORA_CACHE[rel_posix] = {"_sig": sig, "arch": arch}
            if arch == "video":
                continue
            folder = os.path.dirname(rel_posix)
            results.append({
                "rel": rel,  # ComfyUI Windows 下直接使用的相对路径
                "rel_posix": rel_posix,
                "name": os.path.splitext(fn)[0],
                "filename": fn,
                "folder": folder,
                "arch": arch,
                "arch_label": ARCH_LABELS.get(arch, "通用"),
                "compatible_models": ARCH_TO_MODELS.get(arch, ARCH_TO_MODELS["unknown"]),
            })
    results.sort(key=lambda x: (x["arch"], x["folder"], x["name"].lower()))
    return results


def _normalize_lora_base(raw):
    base = os.path.basename(str(raw or "").replace("\\", "/")).strip()
    return re.sub(r"\s*\(\d+\)(?=\.safetensors$)", "", base, flags=re.IGNORECASE).lower()


def load_inspire_catalog():
    """直接复用本机 ComfyUI-RefStyleLoRA 的 72 套画风走廊与 136 位内置角色库。"""
    global _INSPIRE_CACHE
    local_loras = scan_local_loras()
    installed_map = {}
    for item in local_loras:
        installed_map[item["filename"].lower()] = item["rel"]
        installed_map[_normalize_lora_base(item["filename"])] = item["rel"]

    if _INSPIRE_CACHE is None:
        categories, raw_styles, characters = [], [], []
        cat_path = os.path.join(REFSTYLE_DIR, "assets", "style_gallery", "gallery_catalog.json")
        if os.path.isfile(cat_path):
            try:
                data = json.loads(open(cat_path, "r", encoding="utf-8").read())
                categories = list(data.get("categories") or [])
                for c in data.get("cards") or []:
                    raw_styles.append({
                        "id": c.get("id", ""),
                        "title": c.get("title", ""),
                        "category": c.get("category", ""),
                        "summary": c.get("summary", ""),
                        "tags": list(c.get("tags") or [])[:4],
                        "thumb": c.get("thumb", ""),
                        "base_model": c.get("base_model", "krea2"),
                        "aspect_id": c.get("aspect_id", ""),
                        "triggers": list(c.get("triggers") or []),
                        "scene_pose_block": c.get("scene_pose_block") or "",
                        "style_template": c.get("style_template") or "",
                        "loras": list(c.get("loras") or []),
                    })
            except Exception:
                pass

        char_path = os.path.join(REFSTYLE_DIR, "builtin_characters.py")
        if os.path.isfile(char_path):
            try:
                spec = importlib.util.spec_from_file_location("_refstyle_builtin_chars", char_path)
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                for ch in getattr(mod, "BUILTIN_NATIVE_CHARACTERS", []):
                    characters.append({
                        "id": ch.get("id", ""),
                        "name_zh": ch.get("name_zh", ""),
                        "name_en": ch.get("name_en", ""),
                        "franchise_zh": ch.get("franchise_zh", ""),
                        "aliases": list(ch.get("aliases") or []),
                        "identity_anchor": ch.get("identity_anchor", ""),
                        "canonical_outfit": ch.get("canonical_outfit", ""),
                        "hair_eye_lock": ch.get("hair_eye_lock", ""),
                        "fidelity_label": ch.get("fidelity_label", ""),
                    })
            except Exception:
                pass
        franchises = []
        for ch in characters:
            fr = ch["franchise_zh"]
            if fr and fr not in franchises:
                franchises.append(fr)
        _INSPIRE_CACHE = {
            "categories": categories,
            "styles": raw_styles,
            "characters": characters,
            "franchises": franchises,
        }

    # 动态标记每张风格卡在本机已安装的 LoRA
    styles_out = []
    for c in _INSPIRE_CACHE["styles"]:
        matched_loras = []
        for lr in c["loras"]:
            fn = lr.get("filename") or ""
            rel = installed_map.get(fn.lower()) or installed_map.get(_normalize_lora_base(fn))
            if rel:
                matched_loras.append({
                    "name": rel,
                    "display_name": os.path.splitext(os.path.basename(rel))[0],
                    "strength": float(lr.get("strength") or 0.65),
                })
        styles_out.append({
            "id": c["id"],
            "title": c["title"],
            "category": c["category"],
            "summary": c["summary"],
            "tags": c["tags"],
            "thumb": c["thumb"],
            "base_model": c["base_model"],
            "aspect_id": c["aspect_id"],
            "triggers": c["triggers"],
            "scene_pose_block": c["scene_pose_block"],
            "style_template": c["style_template"],
            "installed_loras": matched_loras[:3],
            "total_loras": len(c["loras"]),
        })
    return {
        "ok": True,
        "categories": _INSPIRE_CACHE["categories"],
        "styles": styles_out,
        "characters": _INSPIRE_CACHE["characters"],
        "franchises": _INSPIRE_CACHE["franchises"],
    }


def load_history():
    with HISTORY_LOCK:
        if not os.path.isfile(HISTORY_PATH):
            return {}
        try:
            with open(HISTORY_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}


def _write_history_atomic(data):
    tmp_path = HISTORY_PATH + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, HISTORY_PATH)


def save_history_entry(rel_file, meta):
    if not rel_file:
        return
    with HISTORY_LOCK:
        data = {}
        if os.path.isfile(HISTORY_PATH):
            try:
                with open(HISTORY_PATH, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except Exception:
                data = {}
        data[rel_file] = meta
        # 只保留最近 400 条，防止文件无限膨胀
        if len(data) > 400:
            keys = sorted(data.keys(), key=lambda k: data[k].get("ts", 0))
            for k in keys[:-400]:
                data.pop(k, None)
        _write_history_atomic(data)


def remove_history_entry(rel_file):
    if not rel_file:
        return
    with HISTORY_LOCK:
        if not os.path.isfile(HISTORY_PATH):
            return
        try:
            with open(HISTORY_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            return
        if rel_file in data:
            data.pop(rel_file, None)
            _write_history_atomic(data)


def comfy_request(path, payload=None, timeout=60):
    url = f"{COMFY_API}{path}"
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    else:
        req = urllib.request.Request(url)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


_POLL_FAIL = {}


def poll_history(pid):
    """查一次出图结果。显卡或内存很忙时引擎会一时不回应，这不算失败；连续约 10 分钟没回应才放弃。"""
    try:
        h = comfy_request(f"/api/history/{pid}", timeout=20)
    except (OSError, ValueError) as e:      # URLError、超时、连接被拒都是 OSError
        first = _POLL_FAIL.setdefault(pid, time.time())
        refused = isinstance(getattr(e, "reason", e), ConnectionRefusedError)
        if time.time() - first > (60 if refused else 600):
            _POLL_FAIL.pop(pid, None)
            raise RuntimeError("绘图引擎已经停止，请重试" if refused else "绘图引擎长时间没有回应，请重试") from e
        return {}
    _POLL_FAIL.pop(pid, None)
    return h


def comfy_alive(use_cache=False):
    now = time.time()
    if use_cache and (now - _COMFY_ALIVE_CACHE["ts"]) < 2.0:
        return _COMFY_ALIVE_CACHE["ok"]
    try:
        comfy_request("/api/system_stats", timeout=0.8)
        ok = True
    except Exception:
        ok = False
    _COMFY_ALIVE_CACHE["ts"] = now
    _COMFY_ALIVE_CACHE["ok"] = ok
    return ok


def _reset_progress():
    with STATE_LOCK:
        STATE["progress_val"] = 0
        STATE["progress_max"] = 0
        STATE["progress_pct"] = 0
        STATE["progress_node"] = ""
        STATE["preview_seq"] = 0
        _LIVE_PREVIEW["seq"] = 0
        _LIVE_PREVIEW["data"] = b""


def _shorten_gpu_name(raw_name):
    s = str(raw_name or "").strip()
    if not s:
        return "GPU"
    s = re.sub(r"^cuda:\d+\s*", "", s, flags=re.I)
    s = re.sub(r"\s*:\s*.*$", "", s)
    s = re.sub(r"^NVIDIA\s+GeForce\s+", "", s, flags=re.I)
    s = re.sub(r"^NVIDIA\s+", "", s, flags=re.I)
    return s.strip() or "GPU"


def get_gpu_stats(use_cache=True):
    now = time.time()
    if use_cache and _GPU_STATS_CACHE["data"] is not None and (now - _GPU_STATS_CACHE["ts"]) < 2.5:
        return _GPU_STATS_CACHE["data"]
    try:
        st = comfy_request("/api/system_stats", timeout=1.0)
        devs = st.get("devices") or []
        sys_info = st.get("system") or {}
        if devs:
            d0 = devs[0]
            vt = float(d0.get("vram_total") or 0)
            vf = float(d0.get("vram_free") or 0)
            vu = max(0.0, vt - vf)
            data = {
                "name": _shorten_gpu_name(d0.get("name", "")),
                "raw_name": d0.get("name", ""),
                "vram_total_gb": round(vt / (1024 ** 3), 2),
                "vram_used_gb": round(vu / (1024 ** 3), 2),
                "vram_free_gb": round(vf / (1024 ** 3), 2),
                "vram_pct": round((vu / vt * 100.0), 1) if vt > 0 else 0.0,
                "ram_total_gb": round(float(sys_info.get("ram_total") or 0) / (1024 ** 3), 1),
                "ram_free_gb": round(float(sys_info.get("ram_free") or 0) / (1024 ** 3), 1),
                "comfy_version": sys_info.get("comfyui_version", ""),
            }
            _GPU_STATS_CACHE["ts"] = now
            _GPU_STATS_CACHE["data"] = data
            return data
    except Exception:
        pass
    _GPU_STATS_CACHE["ts"] = now
    _GPU_STATS_CACHE["data"] = None
    return None


def _get_comfy_node_keys(use_cache=True):
    now = time.time()
    if use_cache and _OBJ_INFO_CACHE["keys"] and (now - _OBJ_INFO_CACHE["ts"]) < 15.0:
        return _OBJ_INFO_CACHE["keys"]
    try:
        info = comfy_request("/object_info", timeout=3.0)
        keys = set(info.keys()) if isinstance(info, dict) else set()
        _OBJ_INFO_CACHE["ts"] = now
        _OBJ_INFO_CACHE["keys"] = keys
        return keys
    except Exception:
        return set()


def _detect_face_detailer_mode(node_keys=None):
    keys = node_keys if node_keys is not None else (_get_comfy_node_keys() if comfy_alive(use_cache=True) else set())
    yolo_path = os.path.join(COMFY_DIR, "models", "ultralytics", "bbox", "face_yolov8n.pt")
    if "UltralyticsDetectorProvider" in keys and "FaceDetailer" in keys and os.path.isfile(yolo_path):
        return "ultralytics"
    if "MediaPipeFaceMeshToSEGS" in keys and "DetailerForEach" in keys:
        return "mediapipe"
    return "refine"


def _ws_recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def _comfy_ws_watcher_loop():
    """纯标准库 ComfyUI WebSocket 进度监听线程：实时采集采样步数与节点状态，零第三方依赖。"""
    parsed = urllib.parse.urlparse(COMFY_API)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    while True:
        sock = None
        try:
            sock = socket.create_connection((host, port), timeout=3.0)
            sock.settimeout(12.0)
            ws_key = base64.b64encode(os.urandom(16)).decode("ascii")
            req = (
                f"GET /ws?clientId={_COMFY_CLIENT_ID} HTTP/1.1\r\n"
                f"Host: {host}:{port}\r\n"
                f"Upgrade: websocket\r\n"
                f"Connection: Upgrade\r\n"
                f"Sec-WebSocket-Key: {ws_key}\r\n"
                f"Sec-WebSocket-Version: 13\r\n\r\n"
            )
            sock.sendall(req.encode("ascii"))
            hdr = b""
            while b"\r\n\r\n" not in hdr and len(hdr) < 4096:
                chunk = sock.recv(1024)
                if not chunk:
                    raise ConnectionError("ws handshake closed")
                hdr += chunk
            if b"101 " not in hdr.split(b"\r\n", 1)[0]:
                raise ConnectionError("ws upgrade failed")
            sock.settimeout(30.0)
            while True:
                head = _ws_recv_exact(sock, 2)
                if not head:
                    break
                b0, b1 = head[0], head[1]
                opcode = b0 & 0x0F
                masked = bool(b1 & 0x80)
                length = b1 & 0x7F
                if length == 126:
                    ext = _ws_recv_exact(sock, 2)
                    if not ext:
                        break
                    length = struct.unpack("!H", ext)[0]
                elif length == 127:
                    ext = _ws_recv_exact(sock, 8)
                    if not ext:
                        break
                    length = struct.unpack("!Q", ext)[0]
                mask_key = _ws_recv_exact(sock, 4) if masked else b""
                payload = _ws_recv_exact(sock, length) if length > 0 else b""
                if payload is None:
                    break
                if masked and mask_key:
                    payload = bytes(b ^ mask_key[i % 4] for i, b in enumerate(payload))
                if opcode == 0x8:  # close
                    break
                if opcode == 0x9:  # ping -> pong
                    try:
                        sock.sendall(bytes([0x8A, 0x80, 0, 0, 0, 0]))
                    except Exception:
                        break
                    continue
                if opcode == 0x2:  # binary frame: ComfyUI live latent preview
                    if len(payload) > 8:
                        ev_type, img_type = struct.unpack("!II", payload[:8])
                        if ev_type == 1 and img_type in (1, 2):
                            ctype = "image/jpeg" if img_type == 1 else "image/png"
                            img_bytes = payload[8:]
                            with STATE_LOCK:
                                if STATE["busy"]:
                                    _LIVE_PREVIEW["seq"] += 1
                                    _LIVE_PREVIEW["ctype"] = ctype
                                    _LIVE_PREVIEW["data"] = img_bytes
                                    STATE["preview_seq"] = _LIVE_PREVIEW["seq"]
                    continue
                if opcode != 0x1:  # only parse text JSON frames
                    continue
                try:
                    msg = json.loads(payload.decode("utf-8", errors="ignore"))
                except Exception:
                    continue
                mtype = msg.get("type")
                data = msg.get("data") or {}
                if mtype == "progress":
                    val = int(data.get("value") or 0)
                    mx = int(data.get("max") or 0)
                    pct = int(round(val / mx * 100)) if mx > 0 else 0
                    with STATE_LOCK:
                        if STATE["busy"]:
                            STATE["progress_val"] = val
                            STATE["progress_max"] = mx
                            STATE["progress_pct"] = max(0, min(100, pct))
                elif mtype == "executing":
                    node_id = data.get("node")
                    with STATE_LOCK:
                        if STATE["busy"]:
                            if node_id is None:
                                STATE["progress_pct"] = 100
                            else:
                                STATE["progress_node"] = str(node_id)
        except Exception:
            time.sleep(2.5)
        finally:
            if sock:
                try:
                    sock.close()
                except Exception:
                    pass


def _start_comfy_ws_watcher():
    t = threading.Thread(target=_comfy_ws_watcher_loop, name="ComfyWSWatcher", daemon=True)
    t.start()


_MODEL_REQUIREMENTS = [
    ("qwen_omni", True, [
        "models/diffusion_models/qwen_image_2.1_int8_convrot.safetensors",
        "models/text_encoders/qwen3vl_8b_w4a8.safetensors",
        "models/vae/qwen_image_2.1_vae_bf16.safetensors",
        "models/loras/qwen/chatrlabs-omni-lora-v0.2-bf16.safetensors",
        "models/loras/qwen/chatrlabs-omni-turbo-v0.2-8step-fp32.safetensors",
    ], ""),
    ("cyberpony", True, ["models/checkpoints/CyberRealisticPony_V9.0a_FP16.safetensors"], ""),
    ("wai_il", True, ["models/checkpoints/waiNSFWIllustrious_v140.safetensors"], ""),
    ("realvisxl", True, ["models/checkpoints/RealVisXL_V5.0_fp16.safetensors"], ""),
    ("anime25d", True, ["models/checkpoints/another_realistic_anime_25d_IL.safetensors"], ""),
    ("anima", True, ["models/diffusion_models/anima-aesthetic-v1.1.safetensors", "models/text_encoders/qwen_3_06b_base.safetensors", "models/vae/qwen_image_vae.safetensors"], ""),
    ("krea2", True, ["models/diffusion_models/krea2_turbo_fp8_scaled.safetensors", "models/text_encoders/qwen3vl_4b_int8_convrot.safetensors", "models/vae/qwen_image_vae.safetensors"], "models/loras/krea2/krea2_nsfw_v5_verite_realism.safetensors"),
    ("zit", False, ["models/diffusion_models/z_image_turbo_int8_convrot.safetensors", "models/text_encoders/qwen_3_4b_fp8_mixed.safetensors", "models/vae/ae.safetensors"], ""),
    ("flux3", False, ["models/diffusion_models/flux3-image-klein-int8-convrot.safetensors", "models/text_encoders/qwen3vl_4b_int8_convrot.safetensors", "models/vae/flux2-vae.safetensors"], ""),
    ("qwen21", False, ["models/diffusion_models/qwen_image_2.1_int8_convrot.safetensors", "models/text_encoders/qwen3vl_8b_w4a8.safetensors", "models/vae/qwen_image_2.1_vae_bf16.safetensors"], ""),
]


def get_health_report():
    comfy_ok = comfy_alive(use_cache=False)
    gpu = get_gpu_stats(use_cache=False) if comfy_ok else None
    node_keys = _get_comfy_node_keys(use_cache=False) if comfy_ok else set()
    face_mode = _detect_face_detailer_mode(node_keys)
    llm_probe = prompt_harness.list_local_models("http://127.0.0.1:8080/v1")
    models_out = []
    ready_count = 0
    for mid, is_uncensored, reqs, opt_lora in _MODEL_REQUIREMENTS:
        missing = [r for r in reqs if not os.path.isfile(os.path.join(COMFY_DIR, *r.split("/")))]
        ready = len(missing) == 0
        if ready:
            ready_count += 1
        note = ""
        if opt_lora:
            has_opt = os.path.isfile(os.path.join(COMFY_DIR, *opt_lora.split("/")))
            note = "NSFW-V5 LoRA 已就绪" if has_opt else "缺 NSFW-V5 LoRA（仅基础版）"
        models_out.append({
            "id": mid,
            "name": MODEL_MAP.get(mid, {}).get("name", mid),
            "ready": ready,
            "uncensored": is_uncensored,
            "missing": missing,
            "note": note,
        })
    upscale_ok = os.path.isfile(os.path.join(COMFY_DIR, "models", "upscale_models", "RealESRGAN_x4plus.pth"))
    cutout_ok = ("LoadBackgroundRemovalModel" in node_keys) if comfy_ok else os.path.isdir(os.path.join(COMFY_DIR, "models"))
    yolo_ok = os.path.isfile(os.path.join(COMFY_DIR, "models", "ultralytics", "bbox", "face_yolov8n.pt"))
    vlm_ready = os.path.isfile(LOCAL_VLM_GGUF) and os.path.isfile(LOCAL_VLM_MMPROJ)
    h3_base = _h3_base_files()
    h3_swap = _h3_swap_files()
    if h3_swap:
        h3_note = "底模 + 换角色 LoRA 全就绪（6 步极速换角与只当参考）"
    elif h3_base:
        h3_note = "底模 3 件套就绪（只当参考可用；缺换角色 LoRA 时换角自动回退 Qwen 2.1）"
    else:
        h3_note = "未装 H3 权重，换角色/只当参考将自动使用 Qwen 2.1"
    return {
        "ok": True,
        "version": "13.3",
        "comfy_ok": comfy_ok,
        "gpu": gpu,
        "llm_ok": bool(llm_probe.get("ok")),
        "llm_models": llm_probe.get("models") or [],
        "llm_gguf_ready": os.path.isfile(LOCAL_GGUF_PATH),
        "vlm_ready": vlm_ready,
        "h3_base_ready": bool(h3_base),
        "h3_swap_ready": bool(h3_swap),
        "face_detailer_mode": face_mode,
        "ready_count": ready_count,
        "total_count": len(models_out),
        "models": models_out,
        "tools": [
            {"id": "h3_image", "name": "MiniMax-H3-Image 换角/参考", "ready": bool(h3_base), "note": h3_note},
            {"id": "vlm_brain", "name": "破甲视觉大脑 Qwen3-VL-8B", "ready": vlm_ready, "note": "纯 CPU 0 显存 · 支持读图换角规划与 AI 自检修图" if vlm_ready else "未检测到 VLM 视觉权重，仅启用纯文本破甲"},
            {"id": "face_detailer", "name": "FaceDetailer 局部修脸", "ready": face_mode in ("ultralytics", "mediapipe"), "note": "YOLO 人脸检测 (真人+二次元)" if face_mode == "ultralytics" else ("MediaPipe 人脸检测" if face_mode == "mediapipe" else ("已装权重待加载节点" if yolo_ok else "将自动回退全图精修"))},
            {"id": "upscale", "name": "RealESRGAN 2× 超分", "ready": upscale_ok, "note": "RealESRGAN_x4plus.pth" if upscale_ok else "缺 RealESRGAN_x4plus.pth"},
            {"id": "cutout", "name": "BiRefNet-V2 透明抠图", "ready": cutout_ok, "note": "支持 RGBA 真透明通道"},
        ],
    }


def free_comfy_vram():
    with STATE_LOCK:
        if STATE["busy"]:
            return {"ok": False, "error": "当前有任务正在生成中，请先停止任务再释放显存"}
    if not comfy_alive(use_cache=False):
        return {"ok": True, "already_idle": True, "freed_gb": 0.0, "msg": "绘图引擎没有在运行，显存已经空闲"}
    before = get_gpu_stats(use_cache=False)
    before_used = before["vram_used_gb"] if before else 0.0
    try:
        url = f"{COMFY_API}/free"
        data = json.dumps({"unload_models": True, "free_memory": True}).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=10) as _r:
            pass
    except Exception as e:
        return {"ok": False, "error": f"显存释放请求失败: {e}"}
    time.sleep(0.5)
    after = get_gpu_stats(use_cache=False)
    after_used = after["vram_used_gb"] if after else 0.0
    freed = round(max(0.0, before_used - after_used), 2)
    return {
        "ok": True,
        "before_used_gb": before_used,
        "after_used_gb": after_used,
        "freed_gb": freed,
        "gpu": after,
        "msg": f"已卸载显存模型（释放 {freed:.2f} GB，当前占用 {after_used:.2f} GB）",
    }


def shutdown_background_engines(target="all"):
    with STATE_LOCK:
        if STATE["busy"]:
            return {"ok": False, "error": "当前有任务正在执行，请先停止任务"}
    stopped = []
    ports = []
    if target in ("all", "comfy"):
        ports.append(("绘图引擎", 8188))
    if target in ("all", "llm"):
        ports.append(("读图助手", 8080))
    for label, port in ports:
        try:
            if os.name == "nt":
                ps = (
                    f"$c = Get-NetTCPConnection -LocalPort {port} -State Listen -ErrorAction SilentlyContinue; "
                    f"if ($c) {{ $c | ForEach-Object {{ Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue }}; Write-Output 'KILLED' }}"
                )
                r = subprocess.run(
                    ["powershell", "-NoProfile", "-Command", ps],
                    capture_output=True, text=True, timeout=8,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                if "KILLED" in (r.stdout or ""):
                    stopped.append(label)
        except Exception:
            pass
    _COMFY_ALIVE_CACHE["ts"] = 0.0
    _COMFY_ALIVE_CACHE["ok"] = False
    _GPU_STATS_CACHE["ts"] = 0.0
    _GPU_STATS_CACHE["data"] = None
    _OBJ_INFO_CACHE["ts"] = 0.0
    _OBJ_INFO_CACHE["keys"] = set()
    msg = f"已关闭：{'、'.join(stopped)}（下次生成将自动按需拉起）" if stopped else "后台引擎当前均已处于待机状态"
    return {"ok": True, "stopped": stopped, "msg": msg}


def cancel_active_job():
    """置位取消标志并请求 ComfyUI 中断当前采样。"""
    CANCEL_EVENT.set()
    _reset_progress()
    try:
        if comfy_alive():
            comfy_request("/api/interrupt", payload={}, timeout=3)
    except Exception:
        pass


def ensure_comfy_started():
    if comfy_alive():
        return True
    with STATE_LOCK:
        STATE["msg"] = "正在自动拉起本机显卡引擎（首次约 20 秒）..."
    env = os.environ.copy()
    env["NO_PROXY"] = "127.0.0.1,localhost"
    subprocess.Popen(
        [
            COMFY_PY, "-s", "main.py", "--windows-standalone-build", "--disable-auto-launch",
            "--listen", "127.0.0.1", "--port", "8188",
            "--preview-method", "latent2rgb",
            "--output-directory", OUT_DIR,
        ],
        cwd=COMFY_DIR,
        env=env,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    for _ in range(60):
        if comfy_alive():
            return True
        time.sleep(2)
    return False


_LLM_PROC = None


def release_local_llm():
    """读完图就关掉读图助手。它占约 8GB 内存，和 H3 一起开会让内存不够、出图慢好几倍。只关本程序自己启动的。"""
    global _LLM_PROC
    p, _LLM_PROC = _LLM_PROC, None
    if p and p.poll() is None:
        p.terminate()
        try:
            p.wait(10)
        except subprocess.TimeoutExpired:
            p.kill()


def ensure_local_llm_started(base_url):
    """若选择本机默认 llama-server (127.0.0.1:8080) 且未启动，优先以纯 CPU (-ngl 0 --no-mmproj-offload 零显存) 拉起本地破甲视觉大脑 Huihui-Qwen3-VL-8B-abliterated。"""
    url = (base_url or "http://127.0.0.1:8080/v1").rstrip("/")
    probe = prompt_harness.list_local_models(url)
    if probe["ok"]:
        return True
    if not url.startswith("http://127.0.0.1:8080") and not url.startswith("http://localhost:8080"):
        return False
    use_vlm = os.path.isfile(LOCAL_VLM_GGUF) and os.path.isfile(LOCAL_VLM_MMPROJ)
    gguf_path = LOCAL_VLM_GGUF if use_vlm else LOCAL_GGUF_PATH
    if not os.path.isfile(gguf_path):
        gguf_path = ""
    if not (os.path.isfile(LLAMA_SERVER_EXE) and os.path.isfile(gguf_path)):
        return False
    gguf_name = os.path.basename(gguf_path)
    with STATE_LOCK:
        STATE["msg"] = "正在启动读图助手（首次较慢）..."
    cmd = [
        LLAMA_SERVER_EXE,
        "-m", gguf_path,
        "--host", "127.0.0.1",
        "--port", "8080",
        "-ngl", "0",
        "-c", "8192" if use_vlm else "4096",
        "-t", "8",
        "--reasoning-budget", "0",
    ]
    if use_vlm:
        cmd.extend(["--mmproj", LOCAL_VLM_MMPROJ, "--no-mmproj-offload"])
    global _LLM_PROC
    proc = subprocess.Popen(
        cmd,
        cwd=os.path.dirname(LLAMA_SERVER_EXE),
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    _LLM_PROC = proc
    # Cold loading the vision model under memory pressure can exceed 45 s.
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        if proc.poll() is not None or _LLM_PROC is not proc:
            return False
        if CANCEL_EVENT.is_set():
            release_local_llm()
            return False
        if prompt_harness.list_local_models(url)["ok"]:
            return True
        time.sleep(1.0)
    if _LLM_PROC is proc:
        release_local_llm()
    return False


def _resolve_ref_abs_path(ref_rel):
    """解析图库相对路径或 asset:root_idx:rel 为本机真实绝对路径。"""
    if not ref_rel:
        return None
    if ref_rel.startswith("asset:"):
        parts = ref_rel.split(":", 2)
        return _resolve_my_asset(parts[1], parts[2]) if len(parts) == 3 else None
    full = _safe_join(OUT_DIR, ref_rel)
    return full if (full and os.path.isfile(full)) else None


def _resolve_my_asset(root_idx, rel_posix):
    try:
        idx = int(root_idx)
        if idx < 0 or idx >= len(MY_ASSET_ROOTS):
            return None
        full = _safe_join(MY_ASSET_ROOTS[idx][1], rel_posix)
        if not full or not os.path.isfile(full):
            return None
        return full
    except Exception:
        return None


def scan_my_assets():
    """实时扫描配置中的本地角色与姿势参考图目录（零拷贝、按子目录自动归类）。"""
    items = []
    cat_counts = {}
    for root_idx, (root_label, root_dir, kind) in enumerate(MY_ASSET_ROOTS):
        if not os.path.isdir(root_dir):
            continue
        for cur_root, _dirs, files in os.walk(root_dir):
            for fn in files:
                if not fn.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
                    continue
                full = os.path.join(cur_root, fn)
                rel_posix = os.path.relpath(full, root_dir).replace("\\", "/")
                parts = rel_posix.split("/")
                if kind == "pose":
                    cat = "姿势参考图"
                else:
                    cat = parts[0] if len(parts) > 1 else "未分类角色"
                cat_counts[cat] = cat_counts.get(cat, 0) + 1
                items.append({
                    "id": f"a_{root_idx}_{hashlib.md5(rel_posix.encode('utf-8')).hexdigest()[:10]}",
                    "root_idx": root_idx,
                    "rel": rel_posix,
                    "name": os.path.splitext(fn)[0],
                    "category": cat,
                    "kind": kind,
                    "thumb_url": f"/my_asset_thumb/{root_idx}/{urllib.parse.quote(rel_posix, safe='/')}",
                })

    # 排序：姿势参考图与高频角色文件夹排前，超大专项包（奶蛙）排在后面方便翻阅
    def _cat_rank(c):
        if c == "姿势参考图":
            return (0, c)
        if c == "奶蛙":
            return (2, c)
        return (1, c)

    categories = sorted(cat_counts.keys(), key=_cat_rank)
    items.sort(key=lambda x: (_cat_rank(x["category"]), x["name"].lower()))
    return {"ok": True, "categories": categories, "items": items}


def get_or_make_asset_thumb(full_path):
    """为高分辨率本地素材生成 360px 轻量 WebP 缩略图缓存，防止浏览器卡顿。"""
    st = os.stat(full_path)
    key = hashlib.md5(f"{full_path}|{st.st_mtime}|{st.st_size}".encode("utf-8")).hexdigest()[:16]
    cache_path = os.path.join(ASSET_THUMB_DIR, f"{key}.webp")
    if os.path.isfile(cache_path):
        with open(cache_path, "rb") as f:
            return f.read()
    with Image.open(full_path) as im:
        im = im.convert("RGBA") if im.mode in ("RGBA", "LA", "P") else im.convert("RGB")
        im.thumbnail((360, 450), Image.Resampling.LANCZOS)
        im.save(cache_path, format="WEBP", quality=82, method=4)
    with open(cache_path, "rb") as f:
        return f.read()


def _stage_ref_image(ref_rel):
    """将输出目录或本地素材参考图同步至 ComfyUI/input，并自动保护超大尺寸/对齐 16 的倍数。"""
    if not ref_rel:
        return None
    _cleanup_old_temp_inputs()
    if ref_rel.startswith("asset:"):
        parts = ref_rel.split(":", 2)
        if len(parts) != 3:
            return None
        full = _resolve_my_asset(parts[1], parts[2])
        if not full:
            return None
    else:
        full = _safe_join(OUT_DIR, ref_rel)
        if not full or not os.path.isfile(full):
            return None
    ext = os.path.splitext(full)[1].lower()
    if ext not in _ALLOWED_IMAGE_EXTS:
        ext = ".png"
    inp_name = f"studio_ref_{int(time.time() * 1000)}_{random.randint(1000, 9999)}.png"
    inp_path = os.path.join(COMFY_DIR, "input", inp_name)
    os.makedirs(os.path.dirname(inp_path), exist_ok=True)
    try:
        with Image.open(full) as im:
            im = im.convert("RGB")
            w, h = im.size
            max_side = 1536
            if max(w, h) > max_side:
                scale = max_side / float(max(w, h))
                w = max(64, int(round(w * scale)))
                h = max(64, int(round(h * scale)))
            nw = max(64, (w // 16) * 16)
            nh = max(64, (h // 16) * 16)
            if (nw, nh) != im.size:
                im = im.resize((nw, nh), Image.Resampling.LANCZOS)
            im.save(inp_path, format="PNG")
    except Exception:
        inp_name = f"studio_ref_{int(time.time() * 1000)}_{random.randint(1000, 9999)}{ext}"
        inp_path = os.path.join(COMFY_DIR, "input", inp_name)
        shutil.copy2(full, inp_path)
    return inp_name


def _stage_swap_inputs(ref_rel, char_ref_rel, char_box, head_box, h3=False):
    """换角色的三张输入：底图（或头部局部）用大尺寸，角色参考缩小。返回 (底图, 角色图, 特写, 底图路径, 取景框)。"""
    base_abs, char_abs = _resolve_ref_abs_path(ref_rel), _resolve_ref_abs_path(char_ref_rel)
    if not base_abs or not char_abs:
        return (None if not base_abs else "ok"), (None if not char_abs else "ok"), None, None, None
    inp = os.path.join(COMFY_DIR, "input")
    os.makedirs(inp, exist_ok=True)

    def put(im, kind):
        name = f"studio_ref_{kind}_{int(time.time() * 1000)}_{random.randint(1000, 9999)}.png"
        im.save(os.path.join(inp, name))
        return name

    _cleanup_old_temp_inputs()
    with Image.open(base_abs) as im:
        im = im.convert("RGB")
        crop_box = swap_engine.head_crop_box(head_box, im.size)
        part = im.crop(crop_box) if crop_box else im
        # 小图放到 1MP，大图最多 1.4MP，再大显存会溢出，单张要八九分钟
        # H3 按 2MP 出图更清楚，耗时和 1MP 差不多；头部局部不需要那么大
        lo, hi = ((1.1, 1.4) if crop_box else (2.0, 2.0)) if h3 else (1.0, 1.4)
        ref_input = put(swap_engine.fit_pixels(part, max(lo, min(hi, part.width * part.height / 1e6))), "base")
    with Image.open(char_abs) as im:
        char_input = put(swap_engine.fit_pixels(im, 1.0 if h3 else 0.6), "char")
    if h3:
        # 设定图里的脸太小，另给一张头部特写，五官、神态和扎发才像
        face = _stage_ref_crop(char_ref_rel, char_box) if char_box else None
        if face:
            with Image.open(os.path.join(inp, face)) as im:
                face = put(swap_engine.fit_pixels(im.convert("RGB"), 0.5), "face")
        return ref_input, char_input, face, base_abs, crop_box
    extra = _stage_ref_crop(char_ref_rel, char_box) if char_box else None
    if extra:
        with Image.open(os.path.join(inp, extra)) as im:
            extra = put(swap_engine.fit_pixels(im, 0.3 if crop_box else 0.5), "face")
    return ref_input, char_input, extra, base_abs, crop_box


def _run_wear_step(head_rel, base_abs, char_ref_rel, char_box, prompt, neg, seed, steps, cfg, use_omni_lora, t0):
    """换整个人的第二步：在换好头的图上换衣服，再把没变的背景和其他人恢复成底图。返回成品；取消返回空串。"""
    inp = os.path.join(COMFY_DIR, "input")
    head_abs = _safe_join(OUT_DIR, head_rel)
    body = _stage_ref_crop(char_ref_rel, char_box)
    if not body:
        raise RuntimeError("裁不出角色的全身像，请换一张角色图")
    name = f"studio_ref_head_{int(time.time() * 1000)}.png"
    shutil.copy2(head_abs, os.path.join(inp, name))
    with Image.open(os.path.join(inp, body)) as im:
        fitted = swap_engine.fit_pixels(im, 0.6)
    fitted.save(os.path.join(inp, body))
    wf = build_workflow("qwen_omni", prompt, neg, 1024, 1024, seed, steps, cfg, ref_input_name=name, char_input_name=body,
                        ref_mode="swap_char", use_omni_lora=use_omni_lora, native_refs=True)
    rel = _submit_and_wait(wf, t0)
    # 第一步的图只是中间结果，不留在图库里
    os.remove(head_abs)
    if rel:
        p = _safe_join(OUT_DIR, rel)
        with Image.open(base_abs) as base, Image.open(p) as im:
            merged, _ = swap_engine.merge_changed(base, im.convert("RGB"))
        merged.save(p + ".tmp", format="PNG")
        os.replace(p + ".tmp", p)
    return rel


def _merge_head_output(rel, base_abs, crop_box, head_box):
    """把引擎输出的头部局部贴回底图，覆盖同名文件。"""
    p = _safe_join(OUT_DIR, rel)
    with Image.open(base_abs) as base, Image.open(p) as part:
        merged, _ = swap_engine.merge_head(base, part, crop_box, head_box)
    merged.save(p + ".tmp", format="PNG")
    os.replace(p + ".tmp", p)


def _first_output(entry):
    """取任务的成品图；没有出图时报错，避免把空结果记成成功。"""
    for out in entry.get("outputs", {}).values():
        for img in out.get("images", []):
            if img.get("filename") and img.get("type", "output") == "output":
                sub = img.get("subfolder", "")
                return f"{sub}/{img['filename']}" if sub else img["filename"]
    raise RuntimeError("引擎没有输出图片，请重试")


def _image_size(rel):
    try:
        with Image.open(_safe_join(OUT_DIR, rel)) as im:
            return list(im.size)
    except Exception:
        return None


def _ref_crop_ok(char_abs, box):
    """试裁一次，确认区域可用。"""
    p = os.path.join(COMFY_DIR, "input", f"studio_face_probe_{int(time.time() * 1000)}.png")
    try:
        return bool(swap_engine.crop_reference(char_abs, box, p))
    except Exception:
        return False
    finally:
        if os.path.exists(p):
            os.remove(p)


def _stage_ref_crop(char_ref_rel, box):
    src = _resolve_ref_abs_path(char_ref_rel)
    if not src:
        return None
    name = f"studio_face_{int(time.time() * 1000)}_{random.randint(1000, 9999)}.png"
    return name if swap_engine.crop_reference(src, box, os.path.join(COMFY_DIR, "input", name)) else None


def _vlm_caller(base_url):
    def call(paths, system, user, max_side, max_tokens):
        return prompt_harness._call_local_vlm_json(paths, system, user, base_url=base_url, max_side=max_side, max_tokens=max_tokens)
    return call


def _ensure_vlm(base_url):
    """确认当前服务确实能看图；8080 上跑着纯文字模型时返回 False。"""
    if not (base_url or (os.path.isfile(LOCAL_VLM_GGUF) and os.path.isfile(LOCAL_VLM_MMPROJ))):
        return False
    if not ensure_local_llm_started(base_url):
        return False
    models = prompt_harness.list_local_models((base_url or prompt_harness.DEFAULT_LOCAL_BASE_URL)).get("models") or []
    return any("vl" in str(m).lower() for m in models)


def _sync_comfy_output(rel_out):
    """若 ComfyUI 启动时未指定 OUT_DIR，自动把成品从 ComfyUI/output 或 /api/view 同步进 OUT_DIR。"""
    if not rel_out:
        return rel_out
    dst = _safe_join(OUT_DIR, rel_out)
    if not dst:
        return rel_out
    if os.path.isfile(dst) and os.path.getsize(dst) > 0:
        return rel_out
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    # 1) 优先从默认 ComfyUI/output 移动
    alt = _safe_join(os.path.join(COMFY_DIR, "output"), rel_out)
    if alt and os.path.isfile(alt) and os.path.getsize(alt) > 0:
        shutil.copy2(alt, dst)
        return rel_out
    # 2) 兜底从 ComfyUI /api/view 拉取
    try:
        sub = os.path.dirname(rel_out).replace("\\", "/")
        fn = os.path.basename(rel_out)
        qs = urllib.parse.urlencode({"filename": fn, "subfolder": sub, "type": "output"})
        url = f"{COMFY_API}/api/view?{qs}"
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(url, timeout=30) as r:
            data = r.read()
        if data:
            with open(dst, "wb") as f:
                f.write(data)
    except Exception:
        pass
    return rel_out


H3_BASE_FILES = {
    "diffusion_models": ("minimax_h3_image_pruned_int8_convrot.safetensors", "minimax_h3_image_pruned_w4a8.safetensors"),
    "text_encoders": ("qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",),
    "vae": ("minimax_h3_image_vae_fp16.safetensors",),
}

H3_SWAP_FILES = {
    **H3_BASE_FILES,
    "loras": ("h3_image_character_swap_v1.safetensors",),
}


def _find_h3_files(spec):
    """在 ComfyUI/models 或 extra_model_paths.yaml 中查找指定 MiniMax-H3-Image 文件集。缺任一项返回 None。"""
    roots = []
    try:
        with open(os.path.join(COMFY_DIR, "extra_model_paths.yaml"), encoding="utf-8") as f:
            roots = [m.strip().strip("'\"") for m in re.findall(r"^\s+base_path:\s*(.+?)\s*$", f.read(), re.M)]
    except OSError:
        pass
    found = {}
    for kind, names in spec.items():
        dirs = [os.path.join(COMFY_DIR, "models", kind)] + [d for r in roots for d in (r, os.path.join(r, kind))]
        found[kind] = next((n for n in names if any(os.path.isfile(os.path.join(d, n)) for d in dirs)), None)
    return found if all(found.values()) else None


def _h3_base_files():
    """找 MiniMax-H3-Image 基础三件套（diffusion/text_encoder/vae），供「只当参考」使用，不依赖换角色 LoRA。"""
    return _find_h3_files(H3_BASE_FILES)


def _h3_swap_files():
    """找 MiniMax-H3-Image 换角色全套文件（含换角色 LoRA）。缺一个就返回 None。"""
    return _find_h3_files(H3_SWAP_FILES)


def build_h3_ref_workflow(files, prompt, ref_input, w, h, seed):
    """参考图只提供人物长相：不挂换角色 LoRA，画布用自己的尺寸（仅需 H3 基础三件套）。"""
    n = lambda cls, **kw: {"class_type": cls, "inputs": kw}
    wf = {
        "1": n("LoadImage", image=ref_input),
        "3": n("UNETLoader", unet_name=files["diffusion_models"], weight_dtype="default"),
        "5": n("CLIPLoader", clip_name=files["text_encoders"], type="minimax", device="default"),
        "6": n("VAELoader", vae_name=files["vae"]),
        "7": n("MiniMaxH3ImageConditioning", clip=["5", 0], vae=["6", 0], prompt=prompt, width=w, height=h),
        "8": n("ConditioningZeroOut", conditioning=["7", 0]),
        "9": n("KSampler", model=["3", 0], positive=["7", 0], negative=["8", 0], latent_image=["7", 1], seed=seed,
               steps=6, cfg=1.0, sampler_name="euler", scheduler="simple", denoise=1.0),
        "10": n("VAEDecode", samples=["9", 0], vae=["6", 0]),
        "11": n("SaveImage", images=["10", 0], filename_prefix="Auto_H3Ref"),
    }
    wf["7"]["inputs"]["images.image_1"] = ["1", 0]
    return wf


def build_h3_swap_workflow(files, prompt, base_input, char_input, w, h, seed, face_input=None):
    """akatz-ai/MiniMax-H3-Image-Character-Swap-LoRA 官方工作流：6 步、CFG 1、LoRA 强度 1.0。"""
    n = lambda cls, **kw: {"class_type": cls, "inputs": kw}
    wf = {
        "1": n("LoadImage", image=base_input),
        "2": n("LoadImage", image=char_input),
        "3": n("UNETLoader", unet_name=files["diffusion_models"], weight_dtype="default"),
        "4": n("LoraLoaderModelOnly", model=["3", 0], lora_name=files["loras"], strength_model=1.0),
        "5": n("CLIPLoader", clip_name=files["text_encoders"], type="minimax", device="default"),
        "6": n("VAELoader", vae_name=files["vae"]),
        "7": n("MiniMaxH3ImageConditioning", clip=["5", 0], vae=["6", 0], prompt=prompt, width=w, height=h),
        "8": n("ConditioningZeroOut", conditioning=["7", 0]),
        "9": n("KSampler", model=["4", 0], positive=["7", 0], negative=["8", 0], latent_image=["7", 1], seed=seed,
               steps=6, cfg=1.0, sampler_name="euler", scheduler="simple", denoise=1.0),
        "10": n("VAEDecode", samples=["9", 0], vae=["6", 0]),
        "11": n("SaveImage", images=["10", 0], filename_prefix="Auto_H3Swap"),
    }
    wf["7"]["inputs"].update({"images.image_1": ["1", 0], "images.image_2": ["2", 0]})
    if face_input:
        wf["12"] = n("LoadImage", image=face_input)
        wf["7"]["inputs"]["images.image_3"] = ["12", 0]
    return wf


def _has_qwen_omni_stack():
    """检查 Qwen-Image 2.1 + Qwen3-VL 8B + 64-ch VAE + Uncensored Omni v0.2 8步 LoRA 是否齐备。"""
    m = os.path.join(COMFY_DIR, "models")
    return all(os.path.isfile(p) for p in (
        os.path.join(m, "diffusion_models", "qwen_image_2.1_int8_convrot.safetensors"),
        os.path.join(m, "text_encoders", "qwen3vl_8b_w4a8.safetensors"),
        os.path.join(m, "vae", "qwen_image_2.1_vae_bf16.safetensors"),
        os.path.join(m, "loras", "qwen", "chatrlabs-omni-lora-v0.2-bf16.safetensors"),
        os.path.join(m, "loras", "qwen", "chatrlabs-omni-turbo-v0.2-8step-fp32.safetensors"),
    ))


_UNCENSORED_OMNI_HINTS = (
    "全裸", "裸体", "赤裸", "私处", "阴道", "露点", "乳头", "情趣", "内衣", "蕾丝睡衣", "半透明",
    "黑丝连裤袜", "白丝", "吊带袜", "撕开", "没穿内裤", "真空", "色情", "涩图", "诱惑", "擦边",
    "私房", "性感", "走光", "捆绑", "足交", "假鸡巴", "nsfw", "nude", "naked", "explicit",
    "lingerie", "pussy", "nipple", "erotic", "hentai", "r18", "uncensored",
)


def _needs_uncensored_omni_lora(raw_text, prompt_text=""):
    """仅当存在无限制/擦边/成人意图时挂载社区 Omni v0.2 LoRA；常规与二次元换角直走原版 Qwen 2.1（更快且解剖/物理精度显著更高）。"""
    low = f"{raw_text or ''} {prompt_text or ''}".lower()
    if any(k in low for k in _UNCENSORED_OMNI_HINTS):
        return True
    if any(k in low for k in getattr(prompt_harness, "_EXPLICIT_HINTS", ())):
        return True
    return False


def build_workflow(model_id, prompt, neg_prompt, w, h, seed, steps, cfg, ref_input_name=None, denoise=1.0, loras=None, use_pag=False, ref_mode="img2img", char_input_name=None, use_omni_lora=None, extra_input_name=None, native_refs=False):
    """严格对齐 ComfyUI 官方 Blueprint 节点配方：Qwen-Image 2.1 智能分流（常规/换角走原版 26 步高精 CFG=4.0，无限制/极速按需挂 Omni v0.2 LoRA），并兼容 CLIPSetLastLayer(-2)、PAG、ControlNet Union 与 IP-Adapter。"""
    if model_id in ("qwen_omni", "qwen21"):
        has_omni_stack = _has_qwen_omni_stack()
        use_turbo = (model_id == "qwen_omni") and has_omni_stack and int(steps) <= 12
        # 高精 24–28 步模式：仅在需要无限制破甲时挂 Omni v0.2 LoRA；常规/二次元/换角优先纯原版 Qwen 2.1（0 LoRA，速度翻倍且解剖与物理准确性大幅领先）
        if use_turbo:
            mount_omni = True
        elif use_omni_lora is not None:
            mount_omni = bool(use_omni_lora) and has_omni_stack
        else:
            mount_omni = False
        wf = {
            "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "qwen_image_2.1_int8_convrot.safetensors", "weight_dtype": "default"}},
            "6": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen3vl_8b_w4a8.safetensors", "type": "qwen_image", "device": "default"}},
            "7": {"class_type": "VAELoader", "inputs": {"vae_name": "qwen_image_2.1_vae_bf16.safetensors"}},
        }
        m_ref = ["1", 0]
        if mount_omni:
            wf["2"] = {
                "class_type": "LoraLoaderBypassModelOnly",
                "inputs": {"model": m_ref, "lora_name": r"qwen\chatrlabs-omni-lora-v0.2-bf16.safetensors", "strength_model": 1.0},
            }
            m_ref = ["2", 0]
            if use_turbo:
                wf["3"] = {
                    "class_type": "LoraLoaderBypassModelOnly",
                    "inputs": {"model": m_ref, "lora_name": r"qwen\chatrlabs-omni-turbo-v0.2-8step-fp32.safetensors", "strength_model": 1.0},
                }
                m_ref = ["3", 0]
        for idx, lr in enumerate([x for x in (loras or []) if x and x.get("name")][:2]):
            if "chatrlabs-omni" in lr["name"].lower():
                continue
            nid = str(101 + idx)
            wf[nid] = {
                "class_type": "LoraLoaderBypassModelOnly",
                "inputs": {"model": m_ref, "lora_name": lr["name"], "strength_model": max(0.05, min(1.5, float(lr.get("strength") or 0.75)))},
            }
            m_ref = [nid, 0]
        # 改图/换角色时按 <image1> 真实纵横比动态对齐 ModelSamplingFlux 分辨率（与 TextEncodeQwenImage21 内部 1MP 32 对齐公式一致）
        eff_w, eff_h = int(w), int(h)
        if ref_input_name and ref_mode != "ref_new":
            try:
                inp_p = os.path.join(COMFY_DIR, "input", ref_input_name)
                if os.path.isfile(inp_p):
                    with Image.open(inp_p) as _im:
                        _ratio = _im.width / max(1, _im.height)
                        eff_w, eff_h = _im.size
                    if not native_refs:
                        eff_w = max(32, round(math.sqrt(1024 * 1024 * _ratio) / 32) * 32)
                        eff_h = max(32, round(math.sqrt(1024 * 1024 / _ratio) / 32) * 32)
            except Exception:
                pass
        wf["4"] = {"class_type": "QwenImage21Cache", "inputs": {"model": m_ref, "device": "auto", "dtype": "default"}}
        wf["5"] = {
            "class_type": "ModelSamplingFlux",
            "inputs": {"model": ["4", 0], "max_shift": 0.6935483870967742, "base_shift": 0.5, "width": eff_w, "height": eff_h},
        }
        # 官方 Qwen 2.1 / Omni 标准 CFG 模式要求负面词至少为单空格 " "，留空会削弱真实 CFG 引导！
        eff_neg = (neg_prompt or "") if use_turbo else (neg_prompt if (neg_prompt and neg_prompt.strip()) else " ")
        enc_in = {
            "clip": ["6", 0],
            "prompt": prompt,
            "negative_prompt": eff_neg,
            "vae": ["7", 0],
            # 0 表示参考图按送入时的尺寸使用，成图跟随第一张
            "resolution": 0 if native_refs else 1024,
            "targets": 1,
        }
        if ref_input_name:
            wf["20"] = {"class_type": "LoadImage", "inputs": {"image": ref_input_name}}
            enc_in["images.image_1"] = ["20", 0]
        if char_input_name:
            wf["21"] = {"class_type": "LoadImage", "inputs": {"image": char_input_name}}
            enc_in["images.image_2"] = ["21", 0]
            if extra_input_name:
                wf["22"] = {"class_type": "LoadImage", "inputs": {"image": extra_input_name}}
                enc_in["images.image_3"] = ["22", 0]
        wf["8"] = {"class_type": "TextEncodeQwenImage21", "inputs": enc_in}
        if ref_input_name and ref_mode != "ref_new":
            latent_ref = ["8", 2]
        else:
            wf["19"] = {"class_type": "EmptyLatentImage", "inputs": {"width": eff_w, "height": eff_h, "batch_size": 1}}
            latent_ref = ["19", 0]
        default_hq_cfg = 4.5 if mount_omni else 4.0
        eff_cfg = 1.0 if use_turbo else (default_hq_cfg if float(cfg) <= 1.5 else float(cfg))
        wf["9"] = {
            "class_type": "KSampler",
            "inputs": {
                "model": ["5", 0],
                "positive": ["8", 0],
                "negative": ["8", 1],
                "latent_image": latent_ref,
                "seed": seed,
                "steps": int(steps),
                "cfg": eff_cfg,
                "sampler_name": "er_sde",
                "scheduler": "simple",
                "denoise": 1.0,
            },
        }
        wf["10"] = {"class_type": "VAEDecode", "inputs": {"samples": ["9", 0], "vae": ["7", 0]}}
        prefix = "Auto_QwenSwap" if char_input_name else ("Auto_QwenEdit" if ref_input_name else ("Auto_QwenOmni" if mount_omni else "Auto_Qwen21"))
        wf["11"] = {"class_type": "SaveImage", "inputs": {"images": ["10", 0], "filename_prefix": prefix}}
        return wf

    is_img2img = bool(ref_input_name and ref_mode == "img2img")
    d = float(denoise) if is_img2img else 1.0
    is_ckpt = model_id in ("cyberpony", "wai_il", "realvisxl", "anime25d")
    use_clip_skip2 = model_id in ("cyberpony", "wai_il", "anime25d")
    aura_shift = None
    zero_neg = False

    if model_id == "flux3":
        zero_neg = True
        wf = {
            "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "flux3-image-klein-int8-convrot.safetensors", "weight_dtype": "default"}},
            "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen3vl_4b_int8_convrot.safetensors", "type": "flux3", "device": "default"}},
            "3": {"class_type": "VAELoader", "inputs": {"vae_name": "flux2-vae.safetensors"}},
            "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": prompt}},
            "5": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["4", 0]}},
            "7": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "positive": ["4", 0], "negative": ["5", 0], "latent_image": ["6", 0], "seed": seed, "steps": steps, "cfg": cfg, "sampler_name": "euler", "scheduler": "simple", "denoise": d}},
            "8": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["3", 0]}},
            "9": {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": "Auto_FLUX3"}},
        }
        vae_ref = ["3", 0]
        empty_node = {"class_type": "EmptySD3LatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}}
    elif model_id == "krea2":
        # 对齐官方 Text to Image (Krea-2 Turbo).json：EmptyLatentImage + ConditioningZeroOut + qwen3vl_4b(krea2) + qwen_image_vae
        zero_neg = True
        wf = {
            "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "krea2_turbo_fp8_scaled.safetensors", "weight_dtype": "default"}},
            "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen3vl_4b_int8_convrot.safetensors", "type": "krea2", "device": "default"}},
            "3": {"class_type": "VAELoader", "inputs": {"vae_name": "qwen_image_vae.safetensors"}},
            "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": prompt}},
            "5": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["4", 0]}},
            # TG 实测（aichutuce/18）：Krea 2 用 euler 易出现喷枪磨皮假脸，三阶 ab3 显著恢复皮肤毛孔与自然肤质
            "7": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "positive": ["4", 0], "negative": ["5", 0], "latent_image": ["6", 0], "seed": seed, "steps": steps, "cfg": cfg, "sampler_name": "ab3", "scheduler": "simple", "denoise": d}},
            "8": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["3", 0]}},
            "9": {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": "Auto_Krea2"}},
        }
        vae_ref = ["3", 0]
        empty_node = {"class_type": "EmptyLatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}}
    elif model_id == "qwen21":
        # 对齐官方 Text to Image (Qwen-Image).json：ModelSamplingAuraFlow(shift=3.1)
        aura_shift = 3.1
        wf = {
            "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "qwen_image_2.1_int8_convrot.safetensors", "weight_dtype": "default"}},
            "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen3vl_8b_w4a8.safetensors", "type": "qwen_image", "device": "default"}},
            "3": {"class_type": "VAELoader", "inputs": {"vae_name": "qwen_image_vae.safetensors"}},
            "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": prompt}},
            "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": neg_prompt or ""}},
            "7": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "positive": ["4", 0], "negative": ["5", 0], "latent_image": ["6", 0], "seed": seed, "steps": steps, "cfg": cfg, "sampler_name": "euler", "scheduler": "simple", "denoise": d}},
            "8": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["3", 0]}},
            "9": {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": "Auto_Qwen21"}},
        }
        vae_ref = ["3", 0]
        empty_node = {"class_type": "EmptySD3LatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}}
    elif model_id == "anima":
        # 对齐官方 Text to Image (Anima Base 1.0).json：EmptyLatentImage + er_sde + simple + score_1/2/3 negative
        neg = neg_prompt or "worst quality, low quality, score_1, score_2, score_3, blurry, jpeg artifacts, sepia"
        wf = {
            "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "anima-aesthetic-v1.1.safetensors", "weight_dtype": "default"}},
            "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen_3_06b_base.safetensors", "type": "stable_diffusion", "device": "default"}},
            "3": {"class_type": "VAELoader", "inputs": {"vae_name": "qwen_image_vae.safetensors"}},
            "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": prompt}},
            "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": neg}},
            "7": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "positive": ["4", 0], "negative": ["5", 0], "latent_image": ["6", 0], "seed": seed, "steps": steps, "cfg": cfg, "sampler_name": "er_sde", "scheduler": "simple", "denoise": d}},
            "8": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["3", 0]}},
            "9": {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": "Auto_Anima"}},
        }
        vae_ref = ["3", 0]
        empty_node = {"class_type": "EmptyLatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}}
    elif model_id == "zit":
        # 对齐官方 Text to Image (Z-Image-Turbo).json：ModelSamplingAuraFlow(shift=3) + ConditioningZeroOut + res_multistep
        aura_shift = 3.0
        zero_neg = True
        wf = {
            "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "z_image_turbo_int8_convrot.safetensors", "weight_dtype": "default"}},
            "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen_3_4b_fp8_mixed.safetensors", "type": "lumina2", "device": "default"}},
            "3": {"class_type": "VAELoader", "inputs": {"vae_name": "ae.safetensors"}},
            "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": prompt}},
            "5": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["4", 0]}},
            "7": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "positive": ["4", 0], "negative": ["5", 0], "latent_image": ["6", 0], "seed": seed, "steps": steps, "cfg": cfg, "sampler_name": "res_multistep", "scheduler": "simple", "denoise": d}},
            "8": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["3", 0]}},
            "9": {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": "Auto_ZIT"}},
        }
        vae_ref = ["3", 0]
        empty_node = {"class_type": "EmptySD3LatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}}
    elif model_id == "cyberpony":
        neg = neg_prompt or prompt_harness.DEFAULT_NEGATIVES["cyberpony"]
        wf = {
            "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "CyberRealisticPony_V9.0a_FP16.safetensors"}},
            "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 1], "text": prompt}},
            "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 1], "text": neg}},
            "7": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "positive": ["4", 0], "negative": ["5", 0], "latent_image": ["6", 0], "seed": seed, "steps": steps, "cfg": cfg, "sampler_name": "dpmpp_2m_sde", "scheduler": "karras", "denoise": d}},
            "8": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["1", 2]}},
            "9": {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": "Auto_CyberPony"}},
        }
        vae_ref = ["1", 2]
        empty_node = {"class_type": "EmptyLatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}}
    elif model_id == "wai_il":
        neg = neg_prompt or prompt_harness.DEFAULT_NEGATIVES["wai_il"]
        wf = {
            "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "waiNSFWIllustrious_v140.safetensors"}},
            "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 1], "text": prompt}},
            "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 1], "text": neg}},
            "7": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "positive": ["4", 0], "negative": ["5", 0], "latent_image": ["6", 0], "seed": seed, "steps": steps, "cfg": cfg, "sampler_name": "euler_ancestral", "scheduler": "normal", "denoise": d}},
            "8": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["1", 2]}},
            "9": {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": "Auto_WAI_IL"}},
        }
        vae_ref = ["1", 2]
        empty_node = {"class_type": "EmptyLatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}}
    elif model_id == "realvisxl":
        neg = neg_prompt or prompt_harness.DEFAULT_NEGATIVES["realvisxl"]
        wf = {
            "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "RealVisXL_V5.0_fp16.safetensors"}},
            "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 1], "text": prompt}},
            "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 1], "text": neg}},
            "7": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "positive": ["4", 0], "negative": ["5", 0], "latent_image": ["6", 0], "seed": seed, "steps": steps, "cfg": cfg, "sampler_name": "dpmpp_2m_sde", "scheduler": "karras", "denoise": d}},
            "8": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["1", 2]}},
            "9": {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": "Auto_RealVisXL"}},
        }
        vae_ref = ["1", 2]
        empty_node = {"class_type": "EmptyLatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}}
    else:
        neg = neg_prompt or prompt_harness.DEFAULT_NEGATIVES["anime25d"]
        wf = {
            "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "another_realistic_anime_25d_IL.safetensors"}},
            "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 1], "text": prompt}},
            "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 1], "text": neg}},
            "7": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "positive": ["4", 0], "negative": ["5", 0], "latent_image": ["6", 0], "seed": seed, "steps": steps, "cfg": cfg, "sampler_name": "euler_ancestral", "scheduler": "normal", "denoise": d}},
            "8": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["1", 2]}},
            "9": {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": "Auto_Anime25D"}},
        }
        vae_ref = ["1", 2]
        empty_node = {"class_type": "EmptyLatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}}

    # 链式挂接本机 LoRA（Checkpoint 用 LoraLoader，DiT/UNET 用 LoraLoaderModelOnly 防止文本编码器报错）
    m_ref = ["1", 0]
    c_ref = ["1", 1] if is_ckpt else ["2", 0]
    valid_loras = [lr for lr in (loras or []) if lr and lr.get("name")][:3]
    for idx, lr in enumerate(valid_loras):
        nid = str(101 + idx)
        strength = max(0.05, min(1.5, float(lr.get("strength") or 0.75)))
        if is_ckpt:
            wf[nid] = {
                "class_type": "LoraLoader",
                "inputs": {
                    "model": m_ref,
                    "clip": c_ref,
                    "lora_name": lr["name"],
                    "strength_model": strength,
                    "strength_clip": strength,
                },
            }
            m_ref = [nid, 0]
            c_ref = [nid, 1]
        else:
            wf[nid] = {
                "class_type": "LoraLoaderModelOnly",
                "inputs": {
                    "model": m_ref,
                    "lora_name": lr["name"],
                    "strength_model": strength,
                },
            }
            m_ref = [nid, 0]

    # Pony / Illustrious 强制 CLIP Skip -2（显著提升姿势与标签命中率）
    if use_clip_skip2:
        wf["110"] = {"class_type": "CLIPSetLastLayer", "inputs": {"clip": c_ref, "stop_at_clip_layer": -2}}
        c_ref = ["110", 0]

    # Z-Image Turbo / Qwen-Image 2.1 挂载官方 ModelSamplingAuraFlow 噪声调度偏移
    if aura_shift is not None:
        wf["111"] = {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": m_ref, "shift": float(aura_shift)}}
        m_ref = ["111", 0]

    # 纯破甲擦边路由为 SDXL/Pony/Illustrious 启用原生微扰注意力引导（PAG），增强手部结构、眼眸神采与蕾丝丝袜细节
    if use_pag and is_ckpt:
        wf["112"] = {"class_type": "PerturbedAttentionGuidance", "inputs": {"model": m_ref, "scale": 2.0}}
        m_ref = ["112", 0]

    pos_ref = ["4", 0]
    neg_ref = ["5", 0]

    # 参考图控制模式：支持 ControlNet Union ProMax (OpenPose 锁姿势 / Depth 锁构图) 与 IP-Adapter Plus Face (锁人脸)
    if ref_input_name and ref_mode in ("pose", "depth", "face") and is_ckpt:
        wf["60"] = {"class_type": "LoadImage", "inputs": {"image": ref_input_name}}
        if ref_mode == "pose":
            wf["61"] = {
                "class_type": "DWPreprocessor",
                "inputs": {
                    "image": ["60", 0],
                    "detect_hand": "enable",
                    "detect_body": "enable",
                    "detect_face": "enable",
                    "resolution": 1024,
                    "bbox_detector": "yolox_l.torchscript.pt",
                    "pose_estimator": "dw-ll_ucoco_384_bs5.torchscript.pt",
                    "scale_stick_for_xinsr_cn": "enable",
                },
            }
            wf["62"] = {"class_type": "ControlNetLoader", "inputs": {"control_net_name": "controlnet_union_sdxl_promax.safetensors"}}
            wf["63"] = {"class_type": "SetUnionControlNetType", "inputs": {"control_net": ["62", 0], "type": "openpose"}}
            wf["64"] = {
                "class_type": "ControlNetApplyAdvanced",
                "inputs": {
                    "positive": pos_ref,
                    "negative": neg_ref,
                    "control_net": ["63", 0],
                    "image": ["61", 0],
                    "strength": 0.82,
                    "start_percent": 0.0,
                    "end_percent": 0.90,
                    "vae": vae_ref,
                },
            }
            pos_ref, neg_ref = ["64", 0], ["64", 1]
        elif ref_mode == "depth":
            wf["61"] = {
                "class_type": "DepthAnythingV2Preprocessor",
                "inputs": {"image": ["60", 0], "ckpt_name": "depth_anything_v2_vitb.pth", "resolution": 1024},
            }
            wf["62"] = {"class_type": "ControlNetLoader", "inputs": {"control_net_name": "controlnet_union_sdxl_promax.safetensors"}}
            wf["63"] = {"class_type": "SetUnionControlNetType", "inputs": {"control_net": ["62", 0], "type": "depth"}}
            wf["64"] = {
                "class_type": "ControlNetApplyAdvanced",
                "inputs": {
                    "positive": pos_ref,
                    "negative": neg_ref,
                    "control_net": ["63", 0],
                    "image": ["61", 0],
                    "strength": 0.72,
                    "start_percent": 0.0,
                    "end_percent": 0.85,
                    "vae": vae_ref,
                },
            }
            pos_ref, neg_ref = ["64", 0], ["64", 1]
        elif ref_mode == "face":
            wf["61"] = {"class_type": "IPAdapterUnifiedLoader", "inputs": {"model": m_ref, "preset": "PLUS FACE (portraits)"}}
            wf["62"] = {
                "class_type": "IPAdapterAdvanced",
                "inputs": {
                    "model": ["61", 0],
                    "ipadapter": ["61", 1],
                    "image": ["60", 0],
                    "weight": 0.72,
                    "weight_type": "linear",
                    "combine_embeds": "concat",
                    "start_at": 0.0,
                    "end_at": 0.90,
                    "embeds_scaling": "V only",
                },
            }
            m_ref = ["62", 0]

    wf["7"]["inputs"]["model"] = m_ref
    wf["7"]["inputs"]["positive"] = pos_ref
    wf["7"]["inputs"]["negative"] = neg_ref
    wf["4"]["inputs"]["clip"] = c_ref
    if not zero_neg:
        wf["5"]["inputs"]["clip"] = c_ref

    if is_img2img:
        wf["60"] = {"class_type": "LoadImage", "inputs": {"image": ref_input_name}}
        wf["6"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["60", 0], "vae": vae_ref}}
    else:
        wf["6"] = empty_node
    return wf


_GALLERY_CAT_LABELS = {
    "swap": "换角色",
    "anime": "二次元",
    "real": "真人写实",
    "cutout": "透明抠图",
    "upscale": "高清放大",
    "ref": "参考原图",
    "other": "其他作品",
}


def _classify_gallery_item(rel, meta):
    low = (rel or "").lower()
    target = str((meta or {}).get("target") or "").lower()
    reason = str((meta or {}).get("reason") or "")
    if "cutout" in low or target == "cutout" or "抠图" in reason:
        return "cutout"
    if "2xhd" in low or "upscale" in low or "超分" in reason or "放大" in reason:
        return "upscale"
    if "ref_upload" in low or os.path.basename(low).startswith("ref_"):
        return "ref"
    if (meta or {}).get("char_ref_file") or "h3swap" in low:
        return "swap"
    if target in ("wai_il", "anime25d", "anima") or "wai_il" in low or "anime25d" in low or "anima" in low:
        return "anime"
    if target in ("cyberpony", "realvisxl", "krea2", "zit") or "cyberpony" in low or "realvisxl" in low or "krea2" in low or "auto_zit" in low:
        return "real"
    if target in ("qwen_omni", "qwen21") or "auto_qwen" in low:
        hint_txt = f"{(meta or {}).get('raw_text') or ''} {(meta or {}).get('prompt') or ''} {reason}".lower()
        anime_cues = ("二次元", "动漫", "动画", "插画", "立绘", "赛璐璐", "漫画", "日系动画", "anime", "manga", "cel-shaded", "illustration")
        if any(k in hint_txt for k in anime_cues) and "统一真人" not in hint_txt and "真人写实" not in hint_txt:
            return "anime"
        return "real"
    return "other"


def toggle_favorite(rel_file):
    if not rel_file:
        return {"ok": False, "error": "未指定文件"}
    with HISTORY_LOCK:
        data = load_history()
        entry = dict(data.get(rel_file) or {})
        new_val = not bool(entry.get("favorite"))
        entry["favorite"] = new_val
        if "ts" not in entry:
            entry["ts"] = int(time.time())
        data[rel_file] = entry
        _write_history_atomic(data)
    return {"ok": True, "file": rel_file, "favorite": new_val}


def list_prompt_history(limit=24):
    hist = load_history()
    rows = []
    seen = set()
    entries = sorted(hist.items(), key=lambda kv: int((kv[1] or {}).get("ts") or 0), reverse=True)
    for rel, m in entries:
        if not isinstance(m, dict):
            continue
        raw = str(m.get("raw_text") or "").strip()
        prm = str(m.get("prompt") or "").strip()
        key = (raw or prm)[:160].lower()
        if not key or key in seen:
            continue
        seen.add(key)
        rows.append({
            "rel": rel,
            "raw_text": raw,
            "prompt": prm,
            "target": m.get("target", ""),
            "target_name": m.get("target_name", ""),
            "seed": m.get("seed", ""),
            "ts": int(m.get("ts") or 0),
        })
        if len(rows) >= limit:
            break
    return {"ok": True, "items": rows}


def _decode_audio_to_f32_16k(raw_bytes):
    """将浏览器录制的 webm/opus/wav/mp4 音频统一解码为 16kHz 单声道 float32 数组（绕过 PyAV 版本兼容问题）。"""
    import io
    import wave
    import numpy as np

    if raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WAVE":
        try:
            with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
                sr = wf.getframerate()
                ch = wf.getnchannels()
                sw = wf.getsampwidth()
                if sr == 16000 and ch == 1 and sw == 2:
                    return np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        except Exception:
            pass
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", "pipe:0", "-f", "f32le", "-ac", "1", "-ar", "16000", "pipe:1"],
        input=raw_bytes,
        capture_output=True,
        timeout=25,
    )
    if proc.returncode != 0 or not proc.stdout:
        err = (proc.stderr or b"").decode("utf-8", errors="ignore")[:180]
        raise RuntimeError(f"音频解码失败：{err or '请确认本机已安装 ffmpeg'}")
    return np.frombuffer(proc.stdout, dtype=np.float32)


def _get_asr_model():
    """按需懒加载本地离线 faster-whisper（纯 CPU int8，零显存占用），优先使用 large-v3-turbo。"""
    global _ASR_MODEL, _ASR_MODEL_NAME
    if _ASR_MODEL is not None:
        return _ASR_MODEL, _ASR_MODEL_NAME
    with _ASR_LOCK:
        if _ASR_MODEL is not None:
            return _ASR_MODEL, _ASR_MODEL_NAME
        from faster_whisper import WhisperModel
        candidates = (
            "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
            "small",
            "base",
        )
        last_err = None
        for name in candidates:
            try:
                _ASR_MODEL = WhisperModel(name, device="cpu", compute_type="int8", cpu_threads=8, local_files_only=True)
                _ASR_MODEL_NAME = name.split("/")[-1]
                return _ASR_MODEL, _ASR_MODEL_NAME
            except Exception as e:
                last_err = e
        # 若本机未缓存则允许在线拉取轻量 small
        try:
            _ASR_MODEL = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=8)
            _ASR_MODEL_NAME = "faster-whisper-small"
            return _ASR_MODEL, _ASR_MODEL_NAME
        except Exception as e:
            raise RuntimeError(f"离线语音识别模型初始化失败：{last_err or e}")


def transcribe_audio_bytes(raw_bytes):
    """纯离线中文/中英混合语音转写（0 显存占用，专为 AI 绘图提示词优化）。"""
    t0 = time.time()
    if not raw_bytes or len(raw_bytes) < 256:
        return {"ok": False, "error": "录音时间太短，请按住说话后再松开"}
    try:
        audio = _decode_audio_to_f32_16k(raw_bytes)
        if len(audio) < 3200:
            return {"ok": False, "error": "未采集到有效语音"}
        model, mname = _get_asr_model()
        with _ASR_LOCK:
            segs, info = model.transcribe(
                audio,
                language="zh",
                beam_size=1,
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 320},
                initial_prompt="以下是简体中文AI绘图提示词描述，可能包含二次元、写实写真、旗袍、黑丝、赛博朋克、电影光影、服装材质、Krea2、LoRA等词。",
            )
            text = "".join(s.text for s in segs).strip()
        # 去掉末尾多余句号，方便继续叠加描述或直接发图
        text = text.rstrip("。.")
        return {"ok": True, "text": text, "elapsed": round(time.time() - t0, 2), "model": mname}
    except Exception as e:
        return {"ok": False, "error": str(e)}


def extract_png_info(raw_bytes):
    """读取 ComfyUI / A1111 / Forge PNG 元数据，提取正负面提示词、Seed、步数与 CFG。"""
    try:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            info = dict(im.info or {})
    except Exception as e:
        return {"ok": False, "error": f"无法解析图片: {e}"}

    out = {"ok": True, "positive": "", "negative": "", "seed": "", "steps": "", "cfg": "", "model": "", "source": ""}
    # 1. ComfyUI prompt JSON
    if "prompt" in info:
        try:
            graph = json.loads(info["prompt"]) if isinstance(info["prompt"], str) else info["prompt"]
            if isinstance(graph, dict):
                out["source"] = "ComfyUI"
                pos_ids, neg_ids = set(), set()
                for _nid, node in graph.items():
                    ct = str((node or {}).get("class_type") or "")
                    inp = (node or {}).get("inputs") or {}
                    if "KSampler" in ct or "FaceDetailer" in ct:
                        if not out["seed"] and inp.get("seed") is not None:
                            out["seed"] = str(inp.get("seed"))
                        if not out["steps"] and inp.get("steps") is not None:
                            out["steps"] = str(inp.get("steps"))
                        if not out["cfg"] and inp.get("cfg") is not None:
                            out["cfg"] = str(inp.get("cfg"))
                        if isinstance(inp.get("positive"), list) and inp["positive"]:
                            pos_ids.add(str(inp["positive"][0]))
                        if isinstance(inp.get("negative"), list) and inp["negative"]:
                            neg_ids.add(str(inp["negative"][0]))
                    elif ct in ("CheckpointLoaderSimple", "UNETLoader") and not out["model"]:
                        out["model"] = str(inp.get("ckpt_name") or inp.get("unet_name") or "")
                texts = []
                for nid, node in graph.items():
                    ct = str((node or {}).get("class_type") or "")
                    inp = (node or {}).get("inputs") or {}
                    if "CLIPTextEncode" in ct and isinstance(inp.get("text"), str) and inp["text"].strip():
                        t = inp["text"].strip()
                        if str(nid) in pos_ids and not out["positive"]:
                            out["positive"] = t
                        elif str(nid) in neg_ids and not out["negative"]:
                            out["negative"] = t
                        else:
                            texts.append(t)
                if not out["positive"] and texts:
                    out["positive"] = texts[0]
                if not out["negative"] and len(texts) > 1:
                    out["negative"] = texts[1]
        except Exception:
            pass

    # 2. A1111 / Forge parameters text
    if not out["positive"] and "parameters" in info:
        p = str(info["parameters"] or "").strip()
        if p:
            out["source"] = "A1111/WebUI"
            parts = p.split("Negative prompt:")
            out["positive"] = parts[0].strip()
            if len(parts) > 1:
                rest = parts[1]
                m_steps = re.search(r"\bSteps:\s*(\d+)", rest)
                if m_steps:
                    out["negative"] = rest[:m_steps.start()].strip()
                    out["steps"] = m_steps.group(1)
                else:
                    out["negative"] = rest.strip()
                m_cfg = re.search(r"CFG scale:\s*([0-9.]+)", rest)
                if m_cfg:
                    out["cfg"] = m_cfg.group(1)
                m_seed = re.search(r"Seed:\s*(\d+)", rest)
                if m_seed:
                    out["seed"] = m_seed.group(1)
                m_model = re.search(r"Model:\s*([^,\n]+)", rest)
                if m_model:
                    out["model"] = m_model.group(1).strip()

    if not out["positive"] and not out["seed"]:
        return {"ok": False, "error": "这张图里没有保存提示词信息"}
    return out


def _drain_next_queued_job():
    """当前任务结束后，若队列仍有待出图任务则无缝拉起下一条。"""
    if CANCEL_EVENT.is_set():
        return
    with QUEUE_LOCK:
        if not JOB_QUEUE:
            return
        next_body = JOB_QUEUE.pop(0)
    with STATE_LOCK:
        if STATE["busy"]:
            with QUEUE_LOCK:
                JOB_QUEUE.insert(0, next_body)
            return
        STATE["busy"] = True
        STATE["stage"] = 1
        STATE["error"] = ""
        STATE["elapsed"] = 0.0
        STATE["started_at"] = time.time()
        STATE["completed"] = 0
        STATE["batch_total"] = max(1, min(4, int(next_body.get("batch") or 1)))
        STATE["msg"] = "自动接续队列中的下一个任务..."
    _reset_progress()
    job = (run_reroll_job, next_body["_reroll"]) if next_body.get("_reroll") else (run_smart_job, next_body)
    threading.Thread(target=_run_job_then_drain, args=job, daemon=True).start()


def _run_job_then_drain(fn, *args):
    try:
        fn(*args)
    finally:
        _drain_next_queued_job()


def _load_trash_meta():
    if not os.path.isfile(TRASH_META_PATH):
        return {}
    try:
        with open(TRASH_META_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _save_trash_meta(data):
    os.makedirs(TRASH_DIR, exist_ok=True)
    tmp = TRASH_META_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, TRASH_META_PATH)


def move_to_trash(rel):
    """软删除：把图片连同元数据移入 Data/trash，支持一键恢复防误删。"""
    full = _safe_join(OUT_DIR, rel)
    if not rel or not full or not os.path.isfile(full):
        return False, "文件不存在"
    os.makedirs(TRASH_DIR, exist_ok=True)
    tid = f"{int(time.time()*1000)}_{os.path.basename(full)}"
    dst = os.path.join(TRASH_DIR, tid)
    shutil.move(full, dst)
    old_meta = load_history().get(rel) or {}
    remove_history_entry(rel)
    with HISTORY_LOCK:
        tm = _load_trash_meta()
        tm[tid] = {"id": tid, "orig_rel": rel, "deleted_at": int(time.time()), "meta": old_meta}
        _save_trash_meta(tm)
    return True, tid


def list_trash_items():
    tm = _load_trash_meta()
    items = []
    dirty = False
    for tid, info in sorted(tm.items(), key=lambda kv: kv[1].get("deleted_at", 0), reverse=True):
        fp = os.path.join(TRASH_DIR, tid)
        if not os.path.isfile(fp):
            dirty = True
            continue
        items.append({"id": tid, "orig_rel": info.get("orig_rel", tid), "deleted_at": info.get("deleted_at", 0)})
    if dirty:
        with HISTORY_LOCK:
            _save_trash_meta({x["id"]: tm[x["id"]] for x in items if x["id"] in tm})
    return items


def restore_from_trash(tid):
    tm = _load_trash_meta()
    info = tm.get(tid)
    src = os.path.join(TRASH_DIR, tid)
    if not info or not os.path.isfile(src):
        return False, "回收站中未找到该文件"
    rel = info.get("orig_rel") or tid
    dst = _safe_join(OUT_DIR, rel)
    if not dst:
        return False, "非法路径"
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst):
        base, ext = os.path.splitext(dst)
        dst = f"{base}_restored_{int(time.time())}{ext}"
        rel = os.path.relpath(dst, OUT_DIR).replace("\\", "/")
    shutil.move(src, dst)
    if info.get("meta"):
        save_history_entry(rel, info["meta"])
    with HISTORY_LOCK:
        tm = _load_trash_meta()
        tm.pop(tid, None)
        _save_trash_meta(tm)
    return True, rel


def empty_trash():
    tm = _load_trash_meta()
    n = 0
    for tid in list(tm.keys()):
        fp = os.path.join(TRASH_DIR, tid)
        if os.path.isfile(fp):
            try:
                os.remove(fp)
                n += 1
            except Exception:
                pass
    with HISTORY_LOCK:
        _save_trash_meta({})
    return n


def list_gallery_items(limit=240, offset=0):
    hist = load_history()
    raw = []
    for root, _dirs, files in os.walk(OUT_DIR):
        for fn in files:
            if fn.lower().endswith(_ALLOWED_MEDIA_EXTS):
                full = os.path.join(root, fn)
                rel = os.path.relpath(full, OUT_DIR).replace("\\", "/")
                raw.append((os.path.getmtime(full), rel))
    raw.sort(key=lambda x: x[0], reverse=True)
    total = len(raw)
    counts = {"all": total, "fav": 0}
    # 统计全量分类计数，同时仅对当前分页窗口拼装详细列表，告别 240 张硬截断
    for _mtime, rel in raw:
        meta = hist.get(rel) or {}
        is_video = rel.lower().endswith(_ALLOWED_VIDEO_EXTS)
        cat = "video" if is_video else _classify_gallery_item(rel, meta)
        if bool(meta.get("favorite")):
            counts["fav"] += 1
        counts[cat] = counts.get(cat, 0) + 1
    page_slice = raw[offset:offset + limit] if limit > 0 else raw[offset:]
    items = []
    for mtime, rel in page_slice:
        meta = hist.get(rel) or {}
        is_video = rel.lower().endswith(_ALLOWED_VIDEO_EXTS)
        cat = "video" if is_video else _classify_gallery_item(rel, meta)
        cat_label = "视频" if is_video else _GALLERY_CAT_LABELS.get(cat, "其他作品")
        fav = bool(meta.get("favorite"))
        items.append({
            "rel": rel,
            "cat": cat,
            "cat_label": cat_label,
            "favorite": fav,
            "media": "video" if is_video else "image",
            "target_name": meta.get("target_name", ""),
            "search_blob": " ".join([
                rel,
                cat_label,
                str(meta.get("target_name", "")),
                str(meta.get("raw_text", "")),
                str(meta.get("prompt", ""))[:180],
            ]).lower(),
            "ts": int(meta.get("ts") or mtime),
        })
    return {
        "items": items,
        "files": [x["rel"] for x in items],
        "counts": counts,
        "total": total,
        "offset": offset,
        "has_more": (offset + len(items)) < total,
        "trash_count": len(list_trash_items()),
    }


def list_gallery(limit=120):
    return list_gallery_items(limit)["files"]


def _input_size(name):
    with Image.open(os.path.join(COMFY_DIR, "input", name)) as im:
        return im.size


def _run_comfy_batch(target, prompt, neg, size_id, batch, t0, raw_text="", ref_rel=None, denoise=0.65, route_meta=None, loras=None, fixed_seed=None, override_steps=None, override_cfg=None, use_pag=False, auto_face_fix=False, ref_mode="img2img", char_ref_rel=None, use_omni_lora=None, char_box=None, swap_scope="", swap_style="", head_box=None, wear_prompt="", h3_swap=False):
    if not ensure_comfy_started():
        raise RuntimeError("绘图引擎没有启动成功，请重试")

    model_cfg = MODEL_MAP[target]
    size_cfg = SIZE_MAP[size_id]
    use_steps = int(override_steps) if override_steps else model_cfg["steps"]
    use_cfg = float(override_cfg) if (override_cfg is not None and override_cfg != "") else model_cfg["cfg"]
    is_swap = ref_mode == "swap_char" and bool(ref_rel and char_ref_rel)
    base_abs, crop_box = None, None
    is_ref = ref_mode == "ref_new" and bool(ref_rel)
    h3_files = (_h3_base_files() if is_ref else _h3_swap_files()) if ((is_swap or is_ref) and h3_swap) else None
    if (is_swap or is_ref) and h3_swap and not h3_files:
        raise RuntimeError("H3 模型文件不全，无法按原设置重绘")
    if h3_files:
        use_steps, use_cfg, loras = 6, 1.0, []
        model_cfg = {**model_cfg, "name": "MiniMax-H3-Image " + ("参考人物" if is_ref else "换角色")}
    if is_swap:
        ref_input, char_input, extra_input, base_abs, crop_box = _stage_swap_inputs(ref_rel, char_ref_rel, char_box if not h3_files or "<Picture 3>" in prompt else None, head_box, h3=bool(h3_files))
    else:
        ref_input = _stage_ref_image(ref_rel) if ref_rel else None
        char_input = _stage_ref_image(char_ref_rel) if char_ref_rel else None
        extra_input = None
    if ref_rel and not ref_input:
        raise RuntimeError("参考图文件已经不在了，请重新选择" if is_ref else "底图文件已经不在了，请重新选择底图")
    if char_ref_rel and not char_input:
        raise RuntimeError("角色参考图文件已经不在了，请重新选择角色图")
    job = {
        "target": target, "prompt": prompt, "neg": neg, "size_id": size_id, "raw_text": raw_text,
        "ref_rel": ref_rel, "ref_mode": ref_mode, "char_ref_rel": char_ref_rel, "char_box": char_box,
        "swap_scope": swap_scope, "swap_style": swap_style, "denoise": denoise, "route_meta": route_meta,
        "loras": loras or [], "override_steps": use_steps, "override_cfg": use_cfg, "use_pag": use_pag,
        "auto_face_fix": auto_face_fix, "use_omni_lora": use_omni_lora, "head_box": head_box, "wear_prompt": wear_prompt, "h3_swap": bool(h3_files),
    }
    job_hashes = {k: swap_engine.file_sha(p) for k, p in (("ref", _resolve_ref_abs_path(ref_rel)), ("char", _resolve_ref_abs_path(char_ref_rel))) if p}
    progress_size = size_cfg["label"]
    if is_swap:
        iw, ih = _input_size(ref_input)
        progress_size = f"{'头部局部' if crop_box else '底图输入'} {iw}×{ih}"
        route_meta = {**(route_meta or {}), "target_name": model_cfg["name"], "size_label": progress_size}
        job["route_meta"] = route_meta
        with STATE_LOCK:
            STATE["route_info"] = route_meta
        reason = (route_meta or {}).get("reason") or ""
        if "按通用要求生成" in reason:
            progress_size += " · 读图不完整，使用通用提示"
        elif "读图不完整" in reason:
            progress_size += " · 读图不完整，" + ("已保留底图动作" if "已保留底图动作" in reason else "已保留角色特征")
    elif is_ref and h3_files:
        progress_size = "{}×{}".format(*H3_SIZES[size_id])
    last_out = ""
    completed = 0
    for i in range(batch):
        if CANCEL_EVENT.is_set():
            break
        seed = (int(fixed_seed) + i) if (fixed_seed is not None and int(fixed_seed) > 0) else random.randint(1, 2_000_000_000)
        wf = build_workflow(
            target, prompt, neg, size_cfg["w"], size_cfg["h"], seed,
            use_steps, use_cfg, ref_input_name=ref_input, denoise=denoise, loras=loras, use_pag=use_pag, ref_mode=ref_mode, char_input_name=char_input, use_omni_lora=use_omni_lora, extra_input_name=extra_input, native_refs=is_swap,
        ) if not h3_files else build_h3_ref_workflow(h3_files, prompt, ref_input, *H3_SIZES[size_id], seed) if is_ref else build_h3_swap_workflow(h3_files, prompt, ref_input, char_input, *_input_size(ref_input), seed, extra_input)
        mode_tag = {
            "swap_char": "双图换角色",
            "omni_edit": "多模态智能改图",
            "ref_new": "参考人物画新图",
            "pose": "锁姿势出图",
            "depth": "锁构图出图",
            "face": "锁人脸出图",
        }.get(ref_mode, "以图生图") if ref_input else "出图"
        lora_tag = f" · {len(loras)} LoRA" if loras else ""
        tag = f"（第 {i+1}/{batch} 张）" if batch > 1 else ""
        _reset_progress()
        with STATE_LOCK:
            STATE["stage"] = 2
            STATE["batch_total"] = batch
            STATE["completed"] = completed
            STATE["msg"] = f"{model_cfg['name']}{lora_tag} · {progress_size} {mode_tag}中{tag}..."
        res = comfy_request("/api/prompt", {"prompt": wf, "client_id": _COMFY_CLIENT_ID}, timeout=300)
        pid = res.get("prompt_id")
        if not pid:
            raise RuntimeError(f"提交失败: {res}")
        while True:
            if CANCEL_EVENT.is_set():
                break
            hist = poll_history(pid)
            if pid in hist:
                entry = hist[pid]
                st = entry.get("status", {})
                if st.get("status_str") == "error":
                    raise RuntimeError(json.dumps(st.get("messages", st), ensure_ascii=False)[:400])
                last_out = _first_output(entry)
                _sync_comfy_output(last_out)
                if crop_box:
                    _merge_head_output(last_out, base_abs, crop_box, head_box)
                elif is_swap and wear_prompt:
                    with STATE_LOCK:
                        STATE["msg"] = f"头部已换好，正在换衣服{tag}..."
                    dressed = _run_wear_step(last_out, base_abs, char_ref_rel, char_box, wear_prompt, neg, seed, use_steps, use_cfg, use_omni_lora, t0)
                    if not dressed:
                        break       # 已取消
                    last_out = dressed
                out_size = _image_size(last_out)
                if is_swap and out_size:
                    with STATE_LOCK:
                        STATE["route_info"] = {**route_meta, "size_label": f"{out_size[0]}×{out_size[1]}"}
                save_history_entry(last_out, {
                    "ts": int(time.time()),
                    "raw_text": raw_text,
                    "prompt": prompt,
                    "negative": neg,
                    "target": target,
                    "target_name": model_cfg["name"],
                    "size_label": f"{out_size[0]}×{out_size[1]}" if (ref_input and out_size) else size_cfg["label"],
                    "seed": seed,
                    "ref_file": ref_rel or "",
                    "ref_mode": ref_mode if ref_input else "",
                    "denoise": denoise if ref_input else 1.0,
                    "loras": loras or [],
                    "understanding": (route_meta or {}).get("understanding", ""),
                    "reason": (route_meta or {}).get("reason", ""),
                    "char_ref_file": char_ref_rel or "",
                    "steps": use_steps,
                    "cfg": use_cfg,
                    "out_size": out_size,
                    "input_sha256": job_hashes,
                    "job": job,
                    "workflow": wf,
                })
                completed += 1
                with STATE_LOCK:
                    STATE["last_file"] = last_out
                    STATE["completed"] = completed
                break
            with STATE_LOCK:
                STATE["elapsed"] = round(time.time() - t0, 1)
            time.sleep(1.0)

    cancelled = CANCEL_EVENT.is_set()
    CANCEL_EVENT.clear()
    _reset_progress()
    # 若开启「出图自动修脸」且成功生成图片，则直接无缝串联 YOLO FaceDetailer 并自动关联原图对比
    if auto_face_fix and not cancelled and last_out:
        with STATE_LOCK:
            STATE["msg"] = "首图已出，自动串联 YOLO 局部修脸精修中..."
        run_face_fix_existing(last_out)
        return
    with STATE_LOCK:
        STATE["stage"] = 3
        STATE["busy"] = False
        STATE["last_file"] = last_out or STATE.get("last_file", "")
        STATE["elapsed"] = round(time.time() - t0, 1)
        STATE["completed"] = completed
        if cancelled:
            STATE["msg"] = f"已取消（已完成 {completed}/{batch} 张）"
            STATE["error"] = ""
        else:
            STATE["msg"] = f"完成！{model_cfg['name']} · 耗时 {STATE['elapsed']}s"
            STATE["error"] = ""


def run_smart_job(params):
    global LAST_RUN
    t0 = time.time()
    try:
        raw_text = (params.get("prompt") or "").strip()
        override_model = params.get("model", "auto")
        override_size = params.get("size", "auto")
        override_neg = (params.get("neg") or "").strip()
        batch = max(1, min(4, int(params.get("batch") or 1)))
        llm_provider = params.get("llm_provider", "local")
        local_url = (params.get("local_url") or "").strip() or None
        local_model = (params.get("local_model") or "").strip() or None
        ref_rel = (params.get("ref_file") or "").strip() or None
        char_ref_rel = (params.get("char_ref_file") or "").strip() or None
        swap_scope = (params.get("swap_scope") or "full").strip().lower()
        swap_style = (params.get("swap_style") or "scene").strip().lower()
        swap_expr = swap_engine.expr_mode(raw_text, (params.get("swap_expr") or "char").strip().lower())
        omni_quality = (params.get("omni_quality") or "hq24").strip().lower()
        ref_mode = (params.get("ref_mode") or "omni_edit").strip().lower()
        if ref_mode not in ("omni_edit", "ref_new", "swap_char", "img2img", "pose", "depth", "face"):
            ref_mode = "omni_edit" if ref_rel else "img2img"
        if ref_mode == "ref_new" and not ref_rel:
            ref_mode = "omni_edit"
        ref_keep = "face" if params.get("ref_keep") == "face" else "person"
        candid_realism = bool(params.get("candid_realism"))
        denoise = float(params.get("denoise") or 0.58)
        raw_loras = params.get("loras") or []
        raw_seed = str(params.get("seed") or "").strip()
        fixed_seed = int(raw_seed) if raw_seed.isdigit() and int(raw_seed) > 0 else None
        raw_steps = str(params.get("steps") or "").strip()
        override_steps = max(1, min(60, int(raw_steps))) if raw_steps.isdigit() and int(raw_steps) > 0 else None
        raw_cfg = str(params.get("cfg") or "").strip()
        try:
            override_cfg = max(0.0, min(15.0, float(raw_cfg))) if raw_cfg else None
        except ValueError:
            override_cfg = None

        is_spicy_route = override_model == "auto_spicy"
        ethnicity = (params.get("ethnicity") or "east_asian").strip()
        auto_face_fix = bool(params.get("auto_face_fix"))
        if is_spicy_route:
            # 纯破甲擦边路由强制 100% 本地离线破甲 LLM，严禁误传云端
            llm_provider = "local"

        provider_label = {
            "minimax": "云端 MiniMax-M3.1-Flash",
            "local": f"{'纯破甲擦边路由' if is_spicy_route else '本地破甲 LLM'} ({local_model or 'Huihui-Qwen3-8B'})",
            "direct": "直连透传",
        }.get(llm_provider, llm_provider)

        with STATE_LOCK:
            STATE["stage"] = 1
            STATE["msg"] = f"{provider_label} 正在处理提示词..."

        has_omni = _has_qwen_omni_stack()
        low_raw = raw_text.lower()
        wants_video = override_model == "h3_video" or (
            override_model == "auto" and any(k in low_raw for k in ("视频", "动起来", "运镜", "短片", "5秒"))
        )
        # 1) 原生多模态「双图换角色 / 智能指令改图 / Qwen 2.1 全能旗舰」零外部 LLM 直通：
        #    直接把原生中文/英文指令交给 Qwen3-VL-8B 视觉语言大模型，消除 8B 二次翻译失真，精准度直逼 Nano Banana！
        use_native_omni = has_omni and not wants_video and (
            (ref_rel and ref_mode == "swap_char" and char_ref_rel)
            or (ref_rel and ref_mode in ("omni_edit", "ref_new"))
            or (override_model == "qwen_omni")
            or (override_model == "auto" and not ref_rel and llm_provider != "minimax")
        )

        use_omni_lora = None
        char_box = head_box = None
        wear_prompt = ""
        h3_swap = False
        if use_native_omni:
            # v11.0 黄金配方：默认精绘 26 步真 CFG 模式（仅当检测到无限制/擦边意图时挂 Omni v0.2 LoRA，常规/二次元/换角直走纯原版 Qwen 2.1，解剖与物理准确率大幅领先且快一倍！）
            wants_hq = (omni_quality != "turbo8")
            needs_uncensored = _needs_uncensored_omni_lora(raw_text) or (ref_mode == "ref_new" and swap_engine.is_adult(raw_text))
            if override_steps is None:
                if wants_hq:
                    override_steps = 26
                    if override_cfg is None:
                        override_cfg = 4.5 if needs_uncensored else 4.0
                else:
                    override_steps = 8
                    if override_cfg is None:
                        override_cfg = 1.0
            is_hq_mode = (override_steps or 26) > 12
            use_omni_lora = True if (not is_hq_mode) else needs_uncensored
            q_label = ("26步破甲精绘" if use_omni_lora else "26步原版精绘") if is_hq_mode else "8步极速"
            inferred_size = ""
            with STATE_LOCK:
                STATE["stage"] = 1
                STATE["msg"] = f"正在准备绘图引擎（{q_label}）..."
            if ref_rel and ref_mode == "swap_char" and char_ref_rel:
                pose = char = None
                plan_notes = []
                p1_abs, p2_abs = _resolve_ref_abs_path(ref_rel), _resolve_ref_abs_path(char_ref_rel)
                if not p1_abs or not p2_abs:
                    raise RuntimeError("底图或角色参考图文件已经不在了，请重新选择")
                if not is_hq_mode or llm_provider == "direct":
                    plan_notes.append("未启用读图")
                else:
                    with STATE_LOCK:
                        STATE["msg"] = "正在读懂底图和角色图（读过的角色会直接复用）..."
                    if swap_engine.is_planned(p1_abs, p2_abs, raw_text, VISION_CACHE_PATH) or _ensure_vlm(local_url):
                        def _on_plan_progress(msg_txt):
                            with STATE_LOCK:
                                STATE["msg"] = msg_txt
                        _on_plan_progress("正在分析底图的动作、道具和角色设定...")
                        pose, char, plan_notes = swap_engine.plan_swap(p1_abs, p2_abs, raw_text, _vlm_caller(local_url), VISION_CACHE_PATH, on_progress=_on_plan_progress)
                    else:
                        pose, char = swap_engine.cached_swap_parts(p1_abs, p2_abs, raw_text, VISION_CACHE_PATH)
                        plan_notes.append("视觉模型没有启动")
                ref_kind, char_box = swap_engine.pick_reference(char, swap_scope)
                if char_box and not _ref_crop_ok(p2_abs, char_box):
                    ref_kind, char_box = "", None
                # 不换衣服时只重画头部，身体、衣服和背景保留原图像素；要统一画风时仍整图重画
                if swap_scope in ("outfit", "face") and swap_style not in ("real", "anime"):
                    head_box = (pose or {}).get("head_box")
                    with Image.open(p1_abs) as _im:
                        if not swap_engine.head_crop_box(head_box, _im.size):
                            head_box = None
                # 换整个人分两步：先换头，再换衣服；写在一条提示词里时常常顾此失彼
                two_step = swap_scope == "full" and swap_style not in ("real", "anime") and ref_kind == "body"
                # 优先用现成的 H3 换角色模型：更像、更清楚也更快；没装或需要无限制 LoRA 时走 Qwen
                h3_swap = not needs_uncensored and bool(_h3_swap_files())
                if h3_swap:
                    release_local_llm()
                    char_box = (char or {}).get("face_box") if (char or {}).get("is_sheet") else None
                    if char_box and not _ref_crop_ok(p2_abs, char_box):
                        char_box = None
                    final_prompt = swap_engine.build_h3_prompt(swap_scope, swap_style, raw_text, pose, char, swap_expr, bool(char_box))
                    q_label = "H3 换角色模型"
                elif two_step:
                    final_prompt = swap_engine.build_head_prompt(raw_text, pose, char, "body", "full", whole=True, expr=swap_expr)
                    wear_prompt = swap_engine.build_wear_prompt(char)
                elif head_box:
                    final_prompt = swap_engine.build_head_prompt(raw_text, pose, char, ref_kind, swap_scope, expr=swap_expr)
                else:
                    final_prompt = swap_engine.build_swap_prompt(swap_scope, swap_style, raw_text, pose, char, ref_kind, swap_expr)
                fallback = "已保留底图动作" if pose else ("已保留角色特征" if char else "按通用要求生成")
                vlm_tag = " · 已读图" if (pose and char) else f" · 读图不完整，{'、'.join(plan_notes)}，{fallback}"
                style_tag = {"real": " · 统一真人", "anime": " · 统一二次元"}.get(swap_style, "")
                scope_zh = {"face": "双图只换脸", "outfit": "换角穿原图衣"}.get(swap_scope, "双图换角色")
                reason_txt = f"{'MiniMax H3' if h3_swap else 'Qwen 2.1'} · {scope_zh} ({q_label}{vlm_tag}{style_tag})"
                und_txt = f"双图换角色（底图 <image1> + 角色 <image2>{vlm_tag}{style_tag} · {q_label}）{(' · ' + raw_text[:28]) if raw_text else ''}"
            elif ref_rel and ref_mode == "ref_new":
                # 「只当参考」仅需 H3 基础三件套；若触发成人/无限制意图则自动跳过 H3，无缝回退 Qwen 2.1 + Omni v0.2 无限制链路
                h3_swap = not needs_uncensored and bool(_h3_base_files())
                if h3_swap:
                    release_local_llm()
                elif not is_hq_mode and not needs_uncensored:
                    # 常规参考人物默认 26 步原版高精，避免 8 步草图画质下滑
                    override_steps, override_cfg, use_omni_lora, is_hq_mode = 26, 4.0, False, True
                final_prompt = swap_engine.build_ref_prompt(raw_text, ref_keep, qwen=not h3_swap)
                if swap_engine.people_count(raw_text) >= 2 and not any(k in raw_text for k in ("竖图", "竖屏")):
                    inferred_size = "land"
                elif not any(k in raw_text for k in ("横图", "横屏", "宽屏", "全景", "方图")):
                    inferred_size = "port"
                what = "只参考长相" if ref_keep == "face" else "参考整个人"
                unc_tag = " · 已自动切至本地无限制链路" if needs_uncensored else ""
                reason_txt = f"{'MiniMax H3' if h3_swap else 'Qwen 2.1'} · 参考人物画新图（{what}{unc_tag}）"
                und_txt = f"参考图只当人物参考，画面重新画（{what}{unc_tag}）：{raw_text[:40]}"
            elif ref_rel and ref_mode == "omni_edit":
                if "<image1>" in raw_text:
                    final_prompt = raw_text
                else:
                    final_prompt = f"基于<image1>进行精准图像编辑：{raw_text}。除指令明确要求修改的部分外，严格保持<image1>原有的人物身份、构图、背景与自然光影一致，手部与解剖结构准确清晰。"
                reason_txt = f"Qwen 2.1 · 原生多模态改图 ({q_label})"
                und_txt = f"多模态指令改图（{q_label}）：{raw_text[:44]}"
            else:
                final_prompt = raw_text
                # local 模式下对短口语词（<=80字）调用纯 CPU 本地破甲 Qwen3-8B 做中文导演级结构补全（防多人克隆/镜面与动作穿帮），direct 模式保持 100% 原始直出！
                enriched_used = False
                if llm_provider == "local" and len(raw_text) <= 80:
                    try:
                        with STATE_LOCK:
                            STATE["msg"] = "正在把你的描述补充完整..."
                        ensure_local_llm_started(local_url)
                        en = prompt_harness.enrich_qwen_chinese_prompt(
                            raw_text, ethnicity=ethnicity, provider="local", model=local_model, base_url=local_url, candid_realism=candid_realism
                        )
                        if en.get("ok") and en.get("prompt"):
                            final_prompt = en["prompt"]
                            inferred_size = en.get("size") or ""
                            enriched_used = True
                    except Exception:
                        pass
                if not enriched_used and llm_provider != "direct" and ethnicity != "auto" and prompt_harness._looks_like_human_subject(raw_text, raw_text):
                    eff_eth = prompt_harness._resolve_spicy_ethnicity(raw_text, ethnicity)
                    zh_eth_map = {"east_asian": "东亚面孔", "southeast_asian": "东南亚面孔", "caucasian": "欧美白人面孔", "black": "非裔黑人面孔"}
                    eth_kw_all = ("东亚", "中国", "日本", "韩国", "东南亚", "泰国", "越南", "白人", "欧美", "欧洲", "黑人", "非裔", "asian", "japanese", "korean", "chinese", "caucasian", "african")
                    if eff_eth in zh_eth_map and not any(k in low_raw for k in eth_kw_all):
                        final_prompt = f"{zh_eth_map[eff_eth]}，{final_prompt}"
                reason_txt = f"Qwen 2.1 全能旗舰 · {q_label}{' + 中文导演增强' if enriched_used else ''}"
                und_txt = f"{'中文导演增强 + ' if enriched_used else ''}Qwen 2.1 {q_label}：{raw_text[:40]}"

            if not inferred_size:
                inferred_size = "sq"
                if any(k in low_raw for k in ("竖图", "竖屏", "全身", "半身", "人像", "写真", "少女", "美女", "女生", "御姐", "立绘", "倒立", "下腰", "地铁")):
                    inferred_size = "port"
                elif any(k in low_raw for k in ("横图", "横屏", "宽屏", "电影画面", "风景", "全景", "混战", "跑酷", "两个", "三个")):
                    inferred_size = "wide"
            routed = {
                "ok": True,
                "provider": "qwen_omni_native",
                "media": "image",
                "target": "qwen_omni",
                "model": "qwen3vl_8b_w4a8",
                "size": override_size if override_size != "auto" else inferred_size,
                "reason": reason_txt,
                "understanding": und_txt,
                "prompt": final_prompt,
                "negative": ((swap_engine.swap_negative() if ref_mode == "swap_char" else swap_engine.NEG_ANATOMY) if is_hq_mode else ""),
            }
            if candid_realism and ref_mode not in ("swap_char", "omni_edit"):
                p_c, n_c = prompt_harness.apply_candid_realism(
                    routed["prompt"], routed["negative"], target="qwen_omni", user_text=raw_text, enabled=True
                )
                if p_c != routed["prompt"]:
                    routed["prompt"], routed["negative"] = p_c, n_c
                    routed["reason"] = f"{routed['reason']} · 真人抓拍"
        else:
            # 仅 local 模式或纯破甲路由才拉起本地破甲 8B；direct 模式 100% 零 LLM 真正直连透传！
            need_local_llm = is_spicy_route or (llm_provider == "local")
            if need_local_llm:
                ensure_local_llm_started(local_url)

            effective_override = override_model
            if ref_rel and override_model == "auto":
                src_meta = load_history().get(ref_rel) or {}
                src_target = (src_meta.get("target") or "").strip()
                wants_style_flip = any(k in low_raw for k in ("转二次元", "变二次元", "转动漫", "转真人", "变真人", "写实化"))
                if src_target in MODEL_MAP and not wants_style_flip:
                    effective_override = src_target

            if is_spicy_route:
                routed = prompt_harness.route_spicy_uncensored(
                    raw_text, model=local_model, base_url=local_url, ethnicity=ethnicity
                )
            elif effective_override == "auto":
                routed = prompt_harness.route_and_refine(
                    raw_text, provider=llm_provider, model=local_model, base_url=local_url, candid_realism=candid_realism
                )
                if llm_provider != "direct":
                    routed = prompt_harness.apply_ethnicity_to_result(routed, raw_text, ethnicity=ethnicity)
            else:
                routed = prompt_harness.refine_prompt(
                    raw_text, target=effective_override, provider=llm_provider, model=local_model, base_url=local_url, candid_realism=candid_realism
                )
                routed["media"] = "video" if effective_override == "h3_video" else "image"
                routed["size"] = override_size if override_size != "auto" else "sq"
                routed["reason"] = "改图沿用原图底模" if (override_model == "auto" and ref_rel) else "手动指定模型"
                if llm_provider != "direct":
                    routed = prompt_harness.apply_ethnicity_to_result(routed, raw_text, ethnicity=ethnicity)
            if candid_realism and routed.get("media") == "image":
                p_c, n_c = prompt_harness.apply_candid_realism(
                    routed.get("prompt", ""), routed.get("negative", ""), target=routed.get("target", ""), user_text=raw_text, enabled=True
                )
                if p_c != routed.get("prompt", ""):
                    routed["prompt"], routed["negative"] = p_c, n_c
                    routed["reason"] = f"{routed.get('reason', '')} · 真人抓拍"

        target = routed["target"]
        # ControlNet Union ProMax 与 IP-Adapter Plus Face 专适 SDXL 架构：若路由选到了非 SDXL 底模则平滑切至无限制 SDXL 主力
        if ref_rel and ref_mode in ("pose", "depth", "face") and target not in ("cyberpony", "wai_il", "realvisxl", "anime25d"):
            target = "wai_il" if target == "anima" else "cyberpony"
            routed["target"] = target
            routed["prompt"] = prompt_harness._format_model_prompt(target, routed.get("prompt", ""))
            routed["negative"] = prompt_harness._sanitize_negative(routed.get("negative", ""), target)
        size_id = override_size if override_size != "auto" else routed.get("size", "sq")
        if size_id not in SIZE_MAP:
            size_id = "sq"

        # 防跨底模串库校验：仅保留与最终 target 兼容的 LoRA
        lora_index = {x["rel"]: x for x in scan_local_loras()}
        safe_loras = []
        for lr in raw_loras[:3]:
            name = (lr or {}).get("name") or ""
            info = lora_index.get(name)
            if info and target in info["compatible_models"]:
                safe_loras.append({"name": name, "strength": float(lr.get("strength") or 0.75)})

        # 纯破甲擦边路由自动挂载本机高分肤质/细节/眼神/私拍 LoRA（用户未手动挂包时自动生效）
        if not safe_loras:
            if target == "krea2" and (is_spicy_route or llm_provider in ("local", "direct")):
                krea_v5 = r"krea2\krea2_nsfw_v5_verite_realism.safetensors"
                krea_real = r"krea2\krea2_realism_lora.safetensors"
                if krea_v5 in lora_index:
                    low_raw = (raw_text or "").lower()
                    is_exp = is_spicy_route or any(k in low_raw for k in prompt_harness._EXPLICIT_HINTS)
                    safe_loras.append({"name": krea_v5, "strength": 0.80 if is_exp else 0.50})
                if is_spicy_route and krea_real in lora_index:
                    safe_loras.append({"name": krea_real, "strength": 0.45})
            elif is_spicy_route and target == "cyberpony":
                add_det = r"pony\add_detail_xl.safetensors"
                if add_det in lora_index:
                    safe_loras.append({"name": add_det, "strength": 0.45})
            elif is_spicy_route and target == "wai_il":
                eye_det = r"illustrious\eye_detail_glossy_illus.safetensors"
                if eye_det in lora_index:
                    safe_loras.append({"name": eye_det, "strength": 0.65})

        # 常规自动路由切到 Krea2 且挂了 NSFW-V5 时也补齐官方触发词 "candid amateur photo"
        if target == "krea2" and any("nsfw_v5" in (x.get("name") or "").lower() for x in safe_loras):
            if not (routed.get("prompt") or "").lower().startswith("candid amateur photo"):
                routed["prompt"] = f"candid amateur photo, {routed.get('prompt', '')}"

        route_info = {
            "media": routed["media"],
            "provider": routed.get("provider", llm_provider),
            "llm_model": routed.get("model", ""),
            "target": target,
            "target_name": ("MiniMax-H3-Image 参考人物" if ref_mode == "ref_new" else "MiniMax-H3-Image 换角色") if h3_swap else MODEL_MAP.get(target, {"name": "MiniMax H3 视频 5 段式"})["name"],
            "size_label": "按底图比例" if ref_mode == "swap_char" else "{}×{}".format(*H3_SIZES[size_id]) if h3_swap else SIZE_MAP[size_id]["label"],
            "reason": routed.get("reason", ""),
            "understanding": routed.get("understanding", ""),
            "prompt": routed.get("prompt", ""),
            "raw_text": raw_text,
            "loras": safe_loras,
            "auto_fixed": routed.get("auto_fixed", False),
        }
        with STATE_LOCK:
            STATE["route_info"] = route_info

        if routed["media"] == "video":
            with STATE_LOCK:
                STATE["stage"] = 3
                STATE["busy"] = False
                STATE["elapsed"] = round(time.time() - t0, 1)
                STATE["msg"] = f"已生成 MiniMax H3 5 段式视频提示词（{STATE['elapsed']}s）"
                STATE["error"] = ""
            return

        final_neg = override_neg or routed.get("negative", "")
        LAST_RUN = {
            "char_box": char_box, "swap_scope": swap_scope, "swap_style": swap_style, "head_box": head_box, "wear_prompt": wear_prompt, "h3_swap": h3_swap,
            "target": target, "prompt": routed["prompt"], "neg": final_neg,
            "size_id": size_id, "raw_text": raw_text, "ref_rel": ref_rel, "ref_mode": ref_mode,
            "char_ref_rel": char_ref_rel,
            "denoise": denoise, "route_meta": route_info, "loras": safe_loras,
            "override_steps": override_steps, "override_cfg": override_cfg,
            "use_pag": is_spicy_route, "auto_face_fix": auto_face_fix, "use_omni_lora": use_omni_lora,
        }
        _run_comfy_batch(
            target, routed["prompt"], final_neg, size_id, batch, t0,
            raw_text=raw_text, ref_rel=ref_rel, denoise=denoise, route_meta=route_info, loras=safe_loras,
            fixed_seed=fixed_seed, override_steps=override_steps, override_cfg=override_cfg,
            use_pag=is_spicy_route, auto_face_fix=auto_face_fix, ref_mode=ref_mode, char_ref_rel=char_ref_rel,
            use_omni_lora=use_omni_lora, char_box=char_box, swap_scope=swap_scope, swap_style=swap_style, head_box=head_box, wear_prompt=wear_prompt, h3_swap=h3_swap,
        )
    except Exception as e:
        with STATE_LOCK:
            STATE["busy"] = False
            STATE["error"] = str(e)
            STATE["msg"] = "执行出错"


def _submit_and_wait(wf, t0):
    """提交工作流并等待首张输出；取消返回空串，没有出图则报错。"""
    res = comfy_request("/api/prompt", {"prompt": wf, "client_id": _COMFY_CLIENT_ID}, timeout=300)
    pid = res.get("prompt_id")
    if not pid:
        raise RuntimeError(f"提交失败: {res}")
    while not CANCEL_EVENT.is_set():
        h = poll_history(pid)
        if pid in h:
            st = h[pid].get("status", {})
            if st.get("status_str") == "error":
                raise RuntimeError(json.dumps(st.get("messages", st), ensure_ascii=False)[:400])
            rel = _first_output(h[pid])
            _sync_comfy_output(rel)
            return rel
        with STATE_LOCK:
            STATE["elapsed"] = round(time.time() - t0, 1)
        time.sleep(0.8)
    return ""


def _finish_check(t0, rel_file, status, msg, defects=()):
    _reset_progress()
    with STATE_LOCK:
        STATE["stage"] = 3
        STATE["busy"] = False
        STATE["last_file"] = rel_file
        STATE["elapsed"] = round(time.time() - t0, 1)
        STATE["msg"] = msg
        STATE["error"] = ""
        STATE["check"] = {"status": status, "defects": [d["what"] for d in defects], "file": rel_file}


def run_vision_repair_existing(rel_file):
    """自检修图：没有问题就原样返回；有明确缺陷时只重画缺陷所在的小块，再贴回原图。"""
    t0 = time.time()
    tmp = []
    try:
        full = _resolve_ref_abs_path(rel_file)
        if not full:
            raise RuntimeError("找不到需要自检的图片")
        meta = load_history().get(rel_file) or {}
        with STATE_LOCK:
            STATE["stage"] = 1
            STATE["check"] = None
            STATE["msg"] = "正在检查手指、肢体、五官和道具..."
        if not _ensure_vlm(None):
            raise RuntimeError("视觉模型没有启动，无法检查这张图")
        vlm = _vlm_caller(None)
        inp_dir = os.path.join(COMFY_DIR, "input")
        status, defects, why = swap_engine.inspect_image(full, vlm, inp_dir)
        if CANCEL_EVENT.is_set():
            CANCEL_EVENT.clear()
            _finish_check(t0, rel_file, "cancelled", "已取消自检，原图未改动")
            return
        if status == "pass":
            _finish_check(t0, rel_file, "pass", "检查完成：没有发现明显问题，原图未改动")
            return
        if status == "unsure":
            _finish_check(t0, rel_file, "unsure", f"需要你确认：{why[:60]}。原图未改动")
            return
        if not ensure_comfy_started():
            raise RuntimeError("绘图引擎没有启动成功，请重试")
        with Image.open(full) as im:
            current = im.convert("RGB")
        fixed, seeds = [], []
        for i, d in enumerate(defects):
            with STATE_LOCK:
                STATE["stage"] = 2
                STATE["msg"] = f"正在局部修复 {i + 1}/{len(defects)}：{d['what'][:24]}"
            crop_box = swap_engine.expand_box(d["box"], current.size)
            name = f"studio_fix_{int(time.time() * 1000)}_{i}.png"
            before = os.path.join(inp_dir, name)
            tmp.append(before)
            source, order = swap_engine.repair_input(current, d)
            source.crop(crop_box).save(before)
            seed = random.randint(1, 2_000_000_000)
            wf = build_workflow(
                "qwen_omni", order, swap_engine.NEG_ANATOMY,
                1024, 1024, seed, 22, 4.0, ref_input_name=name, ref_mode="omni_edit", use_omni_lora=False,
            )
            rel = _submit_and_wait(wf, t0)
            if not rel:
                CANCEL_EVENT.clear()
                _finish_check(t0, rel_file, "cancelled", "已取消自检修图，原图未改动")
                return
            crop_full = _safe_join(OUT_DIR, rel)
            tmp.append(crop_full)
            with Image.open(crop_full) as im:
                cand, _mask = swap_engine.paste_repair(current, im, crop_box, d["box"])
            after = before[:-4] + "_after.png"
            tmp.append(after)
            cand.crop(crop_box).save(after)
            with STATE_LOCK:
                STATE["msg"] = "正在复查修复结果..."
            if swap_engine.closeup_error(after, vlm) == "":
                current = cand
                fixed.append(d)
                seeds.append(seed)
        if not fixed:
            _finish_check(t0, rel_file, "no_gain", f"发现问题但修复后没有变好，已保留原图：{'；'.join(d['what'] for d in defects)[:60]}", defects)
            return
        out_rel = f"Auto_LocalFix_{int(time.time() * 1000)}.png"
        current.save(os.path.join(OUT_DIR, out_rel))
        entry = dict(meta)
        entry.update({
            "ts": int(time.time()), "target": meta.get("target") or "qwen_omni", "target_name": "Qwen 2.1 · 局部修复",
            "seed": seeds[0], "ref_file": rel_file, "parent_file": rel_file,
            "understanding": "局部修复：" + "；".join(d["what"] for d in fixed), "reason": "只重画缺陷区域，其余像素不变",
            "repairs": [{**d, "seed": sd} for d, sd in zip(fixed, seeds)],
        })
        save_history_entry(out_rel, entry)
        left = len(defects) - len(fixed)
        _finish_check(t0, out_rel, "repaired", f"已局部修复 {len(fixed)} 处{f'，另有 {left} 处没修好' if left else ''}，请对比确认", fixed)
    except Exception as e:
        CANCEL_EVENT.clear()
        _reset_progress()
        with STATE_LOCK:
            STATE["busy"] = False
            STATE["error"] = str(e)
            STATE["msg"] = "自检没有完成，原图未改动"
    finally:
        for p in tmp:
            try:
                os.remove(p)
            except OSError:
                pass


def run_reroll_job(cfg=None):
    t0 = time.time()
    try:
        cfg = cfg or LAST_RUN
        if not cfg:
            raise RuntimeError("还没有可复用的生成记录")
        with STATE_LOCK:
            STATE["route_info"] = cfg.get("route_meta")
        _run_comfy_batch(
            cfg["target"], cfg["prompt"], cfg["neg"], cfg["size_id"], 1, t0,
            raw_text=cfg.get("raw_text", ""), ref_rel=cfg.get("ref_rel"),
            denoise=cfg.get("denoise", 0.58), route_meta=cfg.get("route_meta"), loras=cfg.get("loras"),
            override_steps=cfg.get("override_steps"), override_cfg=cfg.get("override_cfg"),
            use_pag=cfg.get("use_pag", False), auto_face_fix=cfg.get("auto_face_fix", False),
            ref_mode=cfg.get("ref_mode", "omni_edit"), char_ref_rel=cfg.get("char_ref_rel"),
            use_omni_lora=cfg.get("use_omni_lora"), char_box=cfg.get("char_box"),
            swap_scope=cfg.get("swap_scope", ""), swap_style=cfg.get("swap_style", ""), head_box=cfg.get("head_box"), wear_prompt=cfg.get("wear_prompt", ""), h3_swap=cfg.get("h3_swap", False),
        )
    except Exception as e:
        with STATE_LOCK:
            STATE["busy"] = False
            STATE["error"] = str(e)
            STATE["msg"] = "重绘出错"


def _run_cutout_rgba(src_full_path, inp_name, src_rel=""):
    """调用 BiRefNet-V2 生成蒙版，并用 Pillow 合成真正透明背景的 RGBA PNG。"""
    t0 = time.time()
    try:
        if not ensure_comfy_started():
            raise RuntimeError("绘图引擎没有启动成功，请重试")
        wf = {
            "1": {"class_type": "LoadImage", "inputs": {"image": inp_name}},
            "2": {"class_type": "LoadBackgroundRemovalModel", "inputs": {"bg_removal_name": "birefnet_v2_dis5k_bf16.safetensors"}},
            "3": {"class_type": "RemoveBackground", "inputs": {"bg_removal_model": ["2", 0], "image": ["1", 0], "resolution": 1024}},
            "4": {"class_type": "MaskToImage", "inputs": {"mask": ["3", 0]}},
            "5": {"class_type": "SaveImage", "inputs": {"images": ["4", 0], "filename_prefix": "_tmp_biref_mask"}},
        }
        _reset_progress()
        with STATE_LOCK:
            STATE["stage"] = 2
            STATE["msg"] = "BiRefNet-V2 发丝级透明抠图中..."
        res = comfy_request("/api/prompt", {"prompt": wf, "client_id": _COMFY_CLIENT_ID}, timeout=300)
        pid = res.get("prompt_id")
        if not pid:
            raise RuntimeError(f"抠图提交失败: {res}")
        mask_full = ""
        while True:
            if CANCEL_EVENT.is_set():
                CANCEL_EVENT.clear()
                with STATE_LOCK:
                    STATE["stage"] = 3
                    STATE["busy"] = False
                    STATE["elapsed"] = round(time.time() - t0, 1)
                    STATE["msg"] = "已取消抠图"
                    STATE["error"] = ""
                return
            hist = poll_history(pid)
            if pid in hist:
                entry = hist[pid]
                st = entry.get("status", {})
                if st.get("status_str") == "error":
                    raise RuntimeError(json.dumps(st.get("messages", st), ensure_ascii=False)[:400])
                for _nid, out in entry.get("outputs", {}).items():
                    for img in out.get("images", []):
                        sub = img.get("subfolder", "")
                        fn = img.get("filename", "")
                        rel_m = f"{sub}/{fn}" if sub else fn
                        _sync_comfy_output(rel_m)
                        mask_full = os.path.join(OUT_DIR, rel_m)
                break
            with STATE_LOCK:
                STATE["elapsed"] = round(time.time() - t0, 1)
            time.sleep(0.9)

        if not mask_full or not os.path.isfile(mask_full):
            raise RuntimeError("未生成有效抠图蒙版")

        # 将原图与 BiRefNet-V2 蒙版合成为真正的透明背景 RGBA PNG
        with Image.open(src_full_path) as raw_im, Image.open(mask_full) as raw_mask:
            src_img = raw_im.convert("RGBA")
            mask_img = raw_mask.convert("L")
            if mask_img.size != src_img.size:
                mask_img = mask_img.resize(src_img.size, Image.Resampling.LANCZOS)
            src_img.putalpha(mask_img)
            out_name = f"Auto_Cutout_RGBA_{int(time.time())}.png"
            out_full = os.path.join(OUT_DIR, out_name)
            src_img.save(out_full, format="PNG")
            out_size = f"{src_img.size[0]}×{src_img.size[1]}"
        # 清理临时黑白蒙版，保持作品目录干净
        try:
            os.remove(mask_full)
        except Exception:
            pass

        src_meta = load_history().get(src_rel, {}) if src_rel else {}
        save_history_entry(out_name, {
            "ts": int(time.time()),
            "raw_text": src_meta.get("raw_text", ""),
            "prompt": src_meta.get("prompt", ""),
            "negative": src_meta.get("negative", ""),
            "target": "cutout",
            "target_name": "BiRefNet-V2 透明抠图",
            "size_label": out_size,
            "ref_file": src_rel or "",
            "understanding": "由原图生成真·透明通道 RGBA PNG",
            "reason": "透明抠图",
        })

        with STATE_LOCK:
            STATE["stage"] = 3
            STATE["busy"] = False
            STATE["last_file"] = out_name
            STATE["elapsed"] = round(time.time() - t0, 1)
            STATE["msg"] = f"透明 PNG 抠图完成！耗时 {STATE['elapsed']}s"
            STATE["error"] = ""
    except Exception as e:
        CANCEL_EVENT.clear()
        with STATE_LOCK:
            STATE["busy"] = False
            STATE["error"] = str(e)
            STATE["msg"] = "抠图出错"


def run_cutout_existing(rel_path):
    full = _safe_join(OUT_DIR, rel_path)
    if not full or not os.path.isfile(full):
        with STATE_LOCK:
            STATE["busy"] = False
            STATE["error"] = "原图不存在"
        return
    _cleanup_old_temp_inputs()
    inp_name = f"studio_cut_{int(time.time())}.png"
    inp_path = os.path.join(COMFY_DIR, "input", inp_name)
    os.makedirs(os.path.dirname(inp_path), exist_ok=True)
    shutil.copy2(full, inp_path)
    _run_cutout_rgba(full, inp_name, src_rel=rel_path)


def run_refine_existing(rel_path):
    """低噪二遍精修（参考 2026 社区低 denoise 重绘方案，全程无审查底模）：自动按原图类别选 RealVisXL 或 二次元 IL。"""
    t0 = time.time()
    try:
        full = _safe_join(OUT_DIR, rel_path)
        if not full or not os.path.isfile(full):
            raise RuntimeError("原图不存在")
        if not ensure_comfy_started():
            raise RuntimeError("绘图引擎没有启动成功，请重试")
        src_meta = load_history().get(rel_path) or {}
        cat = _classify_gallery_item(rel_path, src_meta)
        target = "anime25d" if cat == "anime" else "realvisxl"
        prompt = src_meta.get("prompt") or (
            "detailed anime illustration, crisp clean lineart, expressive eyes, balanced natural lighting"
            if target == "anime25d"
            else "authentic candid photograph, sharp facial features, natural skin texture, pores, soft directional light"
        )
        neg = src_meta.get("negative") or "lowres, bad anatomy, bad hands, blurry, plastic skin, watermark, text, extra fingers"
        ref_input = _stage_ref_image(rel_path)
        if not ref_input:
            raise RuntimeError("无法暂存原图用于精修")
        seed = random.randint(1, 2_000_000_000)
        wf = build_workflow(
            target, prompt, neg, 1024, 1024, seed,
            steps=18, cfg=4.8, ref_input_name=ref_input, denoise=0.28, loras=None,
        )
        wf["9"]["inputs"]["filename_prefix"] = f"Auto_Refine_{target}"
        label = MODEL_MAP[target]["name"]
        _reset_progress()
        with STATE_LOCK:
            STATE["stage"] = 2
            STATE["msg"] = f"低噪二遍精修中（{label}，denoise 0.28）..."
        res = comfy_request("/api/prompt", {"prompt": wf, "client_id": _COMFY_CLIENT_ID}, timeout=300)
        pid = res.get("prompt_id")
        if not pid:
            raise RuntimeError(f"提交失败: {res}")
        out_rel = ""
        while True:
            if CANCEL_EVENT.is_set():
                CANCEL_EVENT.clear()
                with STATE_LOCK:
                    STATE["stage"] = 3
                    STATE["busy"] = False
                    STATE["elapsed"] = round(time.time() - t0, 1)
                    STATE["msg"] = "已取消精修"
                    STATE["error"] = ""
                return
            hist = poll_history(pid)
            if pid in hist:
                entry = hist[pid]
                st = entry.get("status", {})
                if st.get("status_str") == "error":
                    raise RuntimeError(json.dumps(st.get("messages", st), ensure_ascii=False)[:400])
                for _nid, out in entry.get("outputs", {}).items():
                    for img in out.get("images", []):
                        sub = img.get("subfolder", "")
                        fn = img.get("filename", "")
                        out_rel = f"{sub}/{fn}" if sub else fn
                break
            with STATE_LOCK:
                STATE["elapsed"] = round(time.time() - t0, 1)
            time.sleep(0.9)

        if out_rel:
            _sync_comfy_output(out_rel)
            save_history_entry(out_rel, {
                "ts": int(time.time()),
                "raw_text": src_meta.get("raw_text", ""),
                "prompt": prompt,
                "negative": neg,
                "target": target,
                "target_name": f"{label} · 低噪精修",
                "size_label": "二遍精修 0.28",
                "seed": seed,
                "ref_file": rel_path,
                "denoise": 0.28,
                "understanding": src_meta.get("understanding", "低噪二遍细节精修"),
                "reason": "二遍精修",
            })

        _reset_progress()
        with STATE_LOCK:
            STATE["stage"] = 3
            STATE["busy"] = False
            STATE["last_file"] = out_rel
            STATE["elapsed"] = round(time.time() - t0, 1)
            STATE["msg"] = f"二遍精修完成 · {STATE['elapsed']}s"
            STATE["error"] = ""
    except Exception as e:
        CANCEL_EVENT.clear()
        _reset_progress()
        with STATE_LOCK:
            STATE["busy"] = False
            STATE["error"] = str(e)
            STATE["msg"] = "精修出错"


def run_inpaint_job(body):
    """独立画布局部重绘 / 智能消除 / 无缝扩图（ComfyUI-Inpaint-CropAndStitch + DifferentialDiffusion）。"""
    import base64
    t0 = time.time()
    try:
        rel_path = (body.get("file") or "").strip()
        mode = (body.get("mode") or "inpaint").strip().lower()
        mask_data_url = (body.get("mask_data_url") or "").strip()
        raw_prompt = (body.get("prompt") or "").strip()
        req_model = (body.get("model") or "auto").strip()
        denoise = max(0.20, min(0.99, float(body.get("denoise") or 0.72)))
        blend_px = max(4, min(128, int(body.get("blend_pixels") or 32)))
        ext_up = max(1.0, min(2.5, float(body.get("ext_up") or 1.0)))
        ext_down = max(1.0, min(2.5, float(body.get("ext_down") or 1.0)))
        ext_left = max(1.0, min(2.5, float(body.get("ext_left") or 1.0)))
        ext_right = max(1.0, min(2.5, float(body.get("ext_right") or 1.0)))

        full = _safe_join(OUT_DIR, rel_path)
        if not full or not os.path.isfile(full):
            raise RuntimeError("原图不存在")
        if not ensure_comfy_started():
            raise RuntimeError("绘图引擎没有启动成功，请重试")

        src_meta = load_history().get(rel_path) or {}
        cat = _classify_gallery_item(rel_path, src_meta)
        if req_model in ("cyberpony", "wai_il", "realvisxl", "anime25d"):
            target = req_model
        elif src_meta.get("target") in ("cyberpony", "wai_il", "realvisxl", "anime25d"):
            target = src_meta["target"]
        else:
            target = "wai_il" if cat == "anime" else "cyberpony"

        ckpt_map = {
            "cyberpony": ("CyberRealisticPony_V9.0a_FP16.safetensors", "dpmpp_2m_sde", "karras", 28, 5.5, -2),
            "wai_il": ("waiNSFWIllustrious_v140.safetensors", "euler_ancestral", "normal", 26, 5.0, -2),
            "realvisxl": ("RealVisXL_V5.0_fp16.safetensors", "dpmpp_2m_sde", "karras", 28, 5.0, -1),
            "anime25d": ("another_realistic_anime_25d_IL.safetensors", "euler_ancestral", "normal", 26, 5.0, -2),
        }
        ckpt, sampler, sched, steps, cfg, clip_skip = ckpt_map[target]
        if not os.path.isfile(os.path.join(COMFY_DIR, "models", "checkpoints", ckpt)):
            ckpt = "RealVisXL_V5.0_fp16.safetensors"
            target = "realvisxl"
            clip_skip = -1

        # 翻译中文局绘描述（零审查离线破甲）
        if raw_prompt:
            if prompt_harness._has_cjk(raw_prompt):
                ensure_local_llm_started(None)
                tr = prompt_harness.refine_prompt(raw_prompt, target=target, provider="local")
                prompt_txt = tr.get("prompt") or raw_prompt
                neg_txt = tr.get("negative") or prompt_harness.DEFAULT_NEGATIVES[target]
            else:
                prompt_txt = prompt_harness._format_model_prompt(target, raw_prompt)
                neg_txt = prompt_harness.DEFAULT_NEGATIVES[target]
        elif mode == "remove":
            prompt_txt = prompt_harness._format_model_prompt(target, "clean seamless natural background, consistent lighting and texture, empty area")
            neg_txt = prompt_harness.DEFAULT_NEGATIVES[target]
        else:
            prompt_txt = src_meta.get("prompt") or prompt_harness._format_model_prompt(target, "seamless natural continuation of scene, matching lighting, high detail")
            neg_txt = src_meta.get("negative") or prompt_harness.DEFAULT_NEGATIVES[target]

        ref_input = _stage_ref_image(rel_path)
        if not ref_input:
            raise RuntimeError("无法暂存原图")

        # 保存前端导出的黑白蒙版 PNG 到 ComfyUI/input/
        mask_input = f"studio_mask_{int(time.time()*1000)}.png"
        mask_full = os.path.join(COMFY_DIR, "input", mask_input)
        if mask_data_url and "," in mask_data_url:
            b64 = mask_data_url.split(",", 1)[1]
            with open(mask_full, "wb") as f:
                f.write(base64.b64decode(b64))
        else:
            # 扩图未涂抹时生成全黑蒙版，让 InpaintCropImproved 仅重绘外扩边
            with Image.open(full) as im:
                Image.new("RGB", im.size, (0, 0, 0)).save(mask_full)

        nodes_set = _get_comfy_node_keys(use_cache=False)
        use_crop_stitch = ("InpaintCropImproved" in nodes_set) and ("InpaintStitchImproved" in nodes_set)
        seed = random.randint(1, 2_000_000_000)

        wf = {
            "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt}},
            "2": {"class_type": "LoadImage", "inputs": {"image": ref_input}},
            "3": {"class_type": "LoadImage", "inputs": {"image": mask_input}},
            "4": {"class_type": "ImageToMask", "inputs": {"image": ["3", 0], "channel": "red"}},
            "5": {"class_type": "CLIPSetLastLayer", "inputs": {"clip": ["1", 1], "stop_at_clip_layer": clip_skip}},
            "6": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["5", 0], "text": prompt_txt}},
            "7": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["5", 0], "text": neg_txt}},
            "8": {"class_type": "DifferentialDiffusion", "inputs": {"model": ["1", 0]}},
        }
        if use_crop_stitch:
            is_out = (mode == "outpaint")
            wf["9"] = {
                "class_type": "InpaintCropImproved",
                "inputs": {
                    "image": ["2", 0],
                    "mask": ["4", 0],
                    "downscale_algorithm": "bilinear",
                    "upscale_algorithm": "bicubic",
                    "preresize": False,
                    "preresize_mode": "ensure minimum resolution",
                    "preresize_min_width": 1024,
                    "preresize_min_height": 1024,
                    "preresize_max_width": 4096,
                    "preresize_max_height": 4096,
                    "mask_fill_holes": True,
                    "mask_expand_pixels": 12 if not is_out else 0,
                    "mask_invert": False,
                    "mask_blend_pixels": blend_px,
                    "mask_hipass_filter": 0.1,
                    "extend_for_outpainting": is_out,
                    "extend_up_factor": ext_up if is_out else 1.0,
                    "extend_down_factor": ext_down if is_out else 1.0,
                    "extend_left_factor": ext_left if is_out else 1.0,
                    "extend_right_factor": ext_right if is_out else 1.0,
                    "context_from_mask_extend_factor": 1.45,
                    "output_resize_to_target_size": True,
                    "output_target_width": 1024,
                    "output_target_height": 1024,
                    "output_padding": "32",
                    "device_mode": "cpu (compatible)",
                },
            }
            wf["10"] = {
                "class_type": "InpaintModelConditioning",
                "inputs": {
                    "positive": ["6", 0],
                    "negative": ["7", 0],
                    "vae": ["1", 2],
                    "pixels": ["9", 1],
                    "mask": ["9", 2],
                    "noise_mask": True,
                },
            }
            wf["11"] = {
                "class_type": "KSampler",
                "inputs": {
                    "model": ["8", 0],
                    "positive": ["10", 0],
                    "negative": ["10", 1],
                    "latent_image": ["10", 2],
                    "seed": seed,
                    "steps": steps,
                    "cfg": cfg,
                    "sampler_name": sampler,
                    "scheduler": sched,
                    "denoise": denoise,
                },
            }
            wf["12"] = {"class_type": "VAEDecode", "inputs": {"samples": ["11", 0], "vae": ["1", 2]}}
            wf["13"] = {"class_type": "InpaintStitchImproved", "inputs": {"stitcher": ["9", 0], "inpainted_image": ["12", 0]}}
            wf["14"] = {"class_type": "SaveImage", "inputs": {"images": ["13", 0], "filename_prefix": f"Canvas_{mode}_{target}"}}
        else:
            wf["10"] = {
                "class_type": "InpaintModelConditioning",
                "inputs": {
                    "positive": ["6", 0],
                    "negative": ["7", 0],
                    "vae": ["1", 2],
                    "pixels": ["2", 0],
                    "mask": ["4", 0],
                    "noise_mask": True,
                },
            }
            wf["11"] = {
                "class_type": "KSampler",
                "inputs": {
                    "model": ["8", 0],
                    "positive": ["10", 0],
                    "negative": ["10", 1],
                    "latent_image": ["10", 2],
                    "seed": seed,
                    "steps": steps,
                    "cfg": cfg,
                    "sampler_name": sampler,
                    "scheduler": sched,
                    "denoise": denoise,
                },
            }
            wf["12"] = {"class_type": "VAEDecode", "inputs": {"samples": ["11", 0], "vae": ["1", 2]}}
            wf["14"] = {"class_type": "SaveImage", "inputs": {"images": ["12", 0], "filename_prefix": f"Canvas_{mode}_{target}"}}

        _reset_progress()
        engine_tag = "CropAndStitch + DiffDiffusion" if use_crop_stitch else "DiffDiffusion Inpaint"
        mode_zh = {"inpaint": "局部重绘", "remove": "智能消除", "outpaint": "无缝扩图"}.get(mode, "局部重绘")
        with STATE_LOCK:
            STATE["stage"] = 2
            STATE["msg"] = f"独立画布 {mode_zh}（{engine_tag}）渲染中..."
        res = comfy_request("/api/prompt", {"prompt": wf, "client_id": _COMFY_CLIENT_ID}, timeout=300)
        pid = res.get("prompt_id")
        if not pid:
            raise RuntimeError(f"画布任务提交失败: {res}")

        out_rel = ""
        while True:
            if CANCEL_EVENT.is_set():
                CANCEL_EVENT.clear()
                _reset_progress()
                with STATE_LOCK:
                    STATE["stage"] = 3
                    STATE["busy"] = False
                    STATE["elapsed"] = round(time.time() - t0, 1)
                    STATE["msg"] = "已取消画布局绘"
                return
            hist = poll_history(pid)
            if pid in hist:
                entry = hist[pid]
                st = entry.get("status", {})
                if st.get("status_str") == "error":
                    raise RuntimeError(json.dumps(st.get("messages", st), ensure_ascii=False)[:400])
                for _nid, out in entry.get("outputs", {}).items():
                    for img in out.get("images", []):
                        sub = img.get("subfolder", "")
                        fn = img.get("filename", "")
                        out_rel = f"{sub}/{fn}" if sub else fn
                break
            with STATE_LOCK:
                STATE["elapsed"] = round(time.time() - t0, 1)
            time.sleep(0.9)

        if out_rel:
            _sync_comfy_output(out_rel)
            save_history_entry(out_rel, {
                "ts": int(time.time()),
                "raw_text": raw_prompt or src_meta.get("raw_text", ""),
                "prompt": prompt_txt,
                "negative": neg_txt,
                "target": target,
                "target_name": f"{MODEL_MAP[target]['name']} · {mode_zh}",
                "size_label": f"画布 {mode_zh} {denoise:.2f}",
                "seed": seed,
                "ref_file": rel_path,
                "denoise": denoise,
                "understanding": f"Aura Canvas {mode_zh}（{engine_tag}）",
                "reason": mode_zh,
            })

        _reset_progress()
        with STATE_LOCK:
            STATE["stage"] = 3
            STATE["busy"] = False
            STATE["last_file"] = out_rel
            STATE["elapsed"] = round(time.time() - t0, 1)
            STATE["msg"] = f"画布{mode_zh}完成 · {STATE['elapsed']}s"
            STATE["error"] = ""
    except Exception as e:
        CANCEL_EVENT.clear()
        _reset_progress()
        with STATE_LOCK:
            STATE["busy"] = False
            STATE["error"] = str(e)
            STATE["msg"] = "画布局绘出错"


def run_face_fix_existing(rel_path):
    """真·局部人脸精修（FaceDetailer）：自动三级探测 Ultralytics YOLO -> MediaPipe -> 全图低噪精修。"""
    t0 = time.time()
    try:
        full = _safe_join(OUT_DIR, rel_path)
        if not full or not os.path.isfile(full):
            raise RuntimeError("原图不存在")
        if not ensure_comfy_started():
            raise RuntimeError("绘图引擎没有启动成功，请重试")
        mode = _detect_face_detailer_mode(_get_comfy_node_keys(use_cache=False))
        if mode == "refine":
            run_refine_existing(rel_path)
            return

        src_meta = load_history().get(rel_path) or {}
        cat = _classify_gallery_item(rel_path, src_meta)
        is_anime = (cat == "anime")
        src_eth = (src_meta.get("ethnicity") or "east_asian").strip().lower()
        eth_cfg = prompt_harness.ETHNICITY_PROFILES.get(src_eth) or prompt_harness.ETHNICITY_PROFILES["east_asian"]
        eth_face = (
            prompt_harness._specific_east_asian_anchor(src_meta.get("raw_text", ""))
            if src_eth == "east_asian"
            else (eth_cfg.get("real_anchor") or "young woman")
        )
        # 关键修复：FaceDetailer 仅重绘裁切后的人脸框，绝对不能把原图的全身/服装/动作提示词喂进去，
        # 否则 SDXL 会在脸部区域强行脑补衣服或肢体导致“糊脸马赛克”；必须用纯特写面部精修词！
        if is_anime:
            ckpt = "waiNSFWIllustrious_v140.safetensors"
            if not os.path.isfile(os.path.join(COMFY_DIR, "models", "checkpoints", ckpt)):
                ckpt = "another_realistic_anime_25d_IL.safetensors"
            target = "wai_il"
            clip_skip = -2
            sampler, sched = "euler_ancestral", "normal"
            prompt = "masterpiece, best quality, amazing quality, 1girl, close-up face, detailed expressive anime eyes, crisp clean lineart, delicate facial features, soft natural shading"
            neg = prompt_harness.DEFAULT_NEGATIVES["wai_il"]
        else:
            # 若原图源自 CyberRealisticPony，复用同一底模避免额外重载 6GB 显存且肤质光影 100% 统一
            cp_ckpt = "CyberRealisticPony_V9.0a_FP16.safetensors"
            if src_meta.get("target") == "cyberpony" and os.path.isfile(os.path.join(COMFY_DIR, "models", "checkpoints", cp_ckpt)):
                ckpt = cp_ckpt
                target = "cyberpony"
                clip_skip = -2  # Pony V6 架构强制 clip_skip -2，-1 会导致 CLIP 失真糊脸
                prompt = f"score_9, score_8_up, score_7_up, source_real, photorealistic, close-up face portrait of {eth_face}, sharp detailed eyes, natural iris reflection, realistic skin texture, fine pores, delicate lips, soft natural lighting"
                neg = prompt_harness.DEFAULT_NEGATIVES["cyberpony"]
            else:
                ckpt = "RealVisXL_V5.0_fp16.safetensors"
                target = "realvisxl"
                clip_skip = -1
                prompt = f"authentic candid close-up face portrait of {eth_face}, sharp focused eyes, natural skin texture, fine pores, crisp eyelashes, natural lighting"
                neg = prompt_harness.DEFAULT_NEGATIVES["realvisxl"]
            # 使用确定性 dpmpp_2m + karras，避免 dpmpp_2m_sde 在低降噪步数下引入噪点/马赛克颗粒
            sampler, sched = "dpmpp_2m", "karras"

        ref_input = _stage_ref_image(rel_path)
        if not ref_input:
            raise RuntimeError("无法暂存原图用于局部修脸")
        seed = random.randint(1, 2_000_000_000)

        wf = {
            "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt}},
            "2": {"class_type": "LoadImage", "inputs": {"image": ref_input}},
            "3": {"class_type": "CLIPSetLastLayer", "inputs": {"clip": ["1", 1], "stop_at_clip_layer": clip_skip}},
            "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["3", 0], "text": prompt}},
            "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["3", 0], "text": neg}},
        }
        if mode == "ultralytics":
            wf["6"] = {"class_type": "UltralyticsDetectorProvider", "inputs": {"model_name": "bbox/face_yolov8n.pt"}}
            wf["7"] = {
                "class_type": "FaceDetailer",
                "inputs": {
                    "image": ["2", 0],
                    "model": ["1", 0],
                    "clip": ["3", 0],
                    "vae": ["1", 2],
                    "guide_size": 1024,       # SDXL/Pony 原生 1024 分辨率！512 会严重触发 SDXL 马赛克/糊脸
                    "guide_size_for": True,
                    "max_size": 1024,
                    "seed": seed,
                    "steps": 28,
                    "cfg": 5.5,
                    "sampler_name": sampler,
                    "scheduler": sched,
                    "positive": ["4", 0],
                    "negative": ["5", 0],
                    "denoise": 0.34,
                    "feather": 16,
                    "noise_mask": True,
                    "force_inpaint": True,
                    "bbox_threshold": 0.45,
                    "bbox_dilation": 16,
                    "bbox_crop_factor": 3.0,
                    "sam_detection_hint": "center-1",
                    "sam_dilation": 0,
                    "sam_threshold": 0.93,
                    "sam_bbox_expansion": 0,
                    "sam_mask_hint_threshold": 0.7,
                    "sam_mask_hint_use_negative": "False",
                    "drop_size": 10,
                    "bbox_detector": ["6", 0],
                    "wildcard": "",
                    "cycle": 1,
                },
            }
            wf["8"] = {"class_type": "SaveImage", "inputs": {"images": ["7", 0], "filename_prefix": f"Auto_FaceFix_{target}"}}
            engine_label = "YOLO FaceDetailer (1024 SDXL)"
        else:
            wf["6"] = {
                "class_type": "MediaPipeFaceMeshToSEGS",
                "inputs": {
                    "image": ["2", 0], "crop_factor": 3.0, "bbox_fill": False,
                    "crop_min_size": 48, "drop_size": 10, "dilation": 16,
                    "face": True, "mouth": False, "left_eyebrow": False,
                    "left_eye": False, "left_pupil": False, "right_eyebrow": False,
                    "right_eye": False, "right_pupil": False,
                },
            }
            wf["7"] = {
                "class_type": "DetailerForEach",
                "inputs": {
                    "image": ["2", 0], "segs": ["6", 0], "model": ["1", 0], "clip": ["3", 0], "vae": ["1", 2],
                    "guide_size": 1024, "guide_size_for": True, "max_size": 1024, "seed": seed,
                    "steps": 28, "cfg": 5.5, "sampler_name": sampler, "scheduler": sched,
                    "positive": ["4", 0], "negative": ["5", 0], "denoise": 0.34, "feather": 16,
                    "noise_mask": True, "force_inpaint": True, "wildcard": "", "cycle": 1,
                },
            }
            wf["8"] = {"class_type": "SaveImage", "inputs": {"images": ["7", 0], "filename_prefix": f"Auto_FaceFix_{target}"}}
            engine_label = "MediaPipe FaceDetailer (1024 SDXL)"

        label = MODEL_MAP.get(target, {}).get("name", target)
        _reset_progress()
        with STATE_LOCK:
            STATE["stage"] = 2
            STATE["msg"] = f"局部人脸精修中（{engine_label} · {label}）..."
        res = comfy_request("/api/prompt", {"prompt": wf, "client_id": _COMFY_CLIENT_ID}, timeout=300)
        pid = res.get("prompt_id")
        if not pid:
            raise RuntimeError(f"提交失败: {res}")
        out_rel = ""
        while True:
            if CANCEL_EVENT.is_set():
                CANCEL_EVENT.clear()
                _reset_progress()
                with STATE_LOCK:
                    STATE["stage"] = 3
                    STATE["busy"] = False
                    STATE["elapsed"] = round(time.time() - t0, 1)
                    STATE["msg"] = "已取消修脸"
                    STATE["error"] = ""
                return
            hist = poll_history(pid)
            if pid in hist:
                entry = hist[pid]
                st = entry.get("status", {})
                if st.get("status_str") == "error":
                    raise RuntimeError(json.dumps(st.get("messages", st), ensure_ascii=False)[:400])
                for _nid, out in entry.get("outputs", {}).items():
                    for img in out.get("images", []):
                        sub = img.get("subfolder", "")
                        fn = img.get("filename", "")
                        out_rel = f"{sub}/{fn}" if sub else fn
                break
            with STATE_LOCK:
                STATE["elapsed"] = round(time.time() - t0, 1)
            time.sleep(0.8)

        if out_rel:
            _sync_comfy_output(out_rel)
            save_history_entry(out_rel, {
                "ts": int(time.time()),
                "raw_text": src_meta.get("raw_text", ""),
                "prompt": prompt,
                "negative": neg,
                "target": target,
                "target_name": f"{label} · 局部修脸",
                "size_label": f"{engine_label} 0.38",
                "seed": seed,
                "ref_file": rel_path,
                "denoise": 0.38,
                "understanding": src_meta.get("understanding", "自动裁切人脸高精度重绘"),
                "reason": "自动裁切人脸高清重绘",
            })

        _reset_progress()
        with STATE_LOCK:
            STATE["stage"] = 3
            STATE["busy"] = False
            STATE["last_file"] = out_rel
            STATE["elapsed"] = round(time.time() - t0, 1)
            STATE["msg"] = f"局部修脸完成（{engine_label}）· {STATE['elapsed']}s"
            STATE["error"] = ""
    except Exception as e:
        CANCEL_EVENT.clear()
        _reset_progress()
        with STATE_LOCK:
            STATE["busy"] = False
            STATE["error"] = str(e)
            STATE["msg"] = "修脸出错"


def run_upscale_existing(rel_path):
    """2× 锐利超分：RealESRGAN_x4plus (4× 重建) -> ImageScaleBy(lanczos, 0.5) 抗锯齿收束至 2×。"""
    t0 = time.time()
    try:
        full = _safe_join(OUT_DIR, rel_path)
        if not full or not os.path.isfile(full):
            raise RuntimeError("原图不存在")
        if not ensure_comfy_started():
            raise RuntimeError("绘图引擎没有启动成功，请重试")
        _cleanup_old_temp_inputs()
        inp_name = f"studio_up_{int(time.time())}.png"
        inp_path = os.path.join(COMFY_DIR, "input", inp_name)
        os.makedirs(os.path.dirname(inp_path), exist_ok=True)
        shutil.copy2(full, inp_path)
        wf = {
            "1": {"class_type": "LoadImage", "inputs": {"image": inp_name}},
            "2": {"class_type": "UpscaleModelLoader", "inputs": {"model_name": "RealESRGAN_x4plus.pth"}},
            "3": {"class_type": "ImageUpscaleWithModel", "inputs": {"upscale_model": ["2", 0], "image": ["1", 0]}},
            "4": {"class_type": "ImageScaleBy", "inputs": {"image": ["3", 0], "upscale_method": "lanczos", "scale_by": 0.5}},
            "5": {"class_type": "SaveImage", "inputs": {"images": ["4", 0], "filename_prefix": "Auto_2xHD"}},
        }
        _reset_progress()
        with STATE_LOCK:
            STATE["stage"] = 2
            STATE["msg"] = "2× 高清超分重建中..."
        res = comfy_request("/api/prompt", {"prompt": wf, "client_id": _COMFY_CLIENT_ID}, timeout=300)
        pid = res.get("prompt_id")
        if not pid:
            raise RuntimeError(f"提交失败: {res}")
        out_rel = ""
        while True:
            if CANCEL_EVENT.is_set():
                CANCEL_EVENT.clear()
                with STATE_LOCK:
                    STATE["stage"] = 3
                    STATE["busy"] = False
                    STATE["elapsed"] = round(time.time() - t0, 1)
                    STATE["msg"] = "已取消超分"
                    STATE["error"] = ""
                return
            hist = poll_history(pid)
            if pid in hist:
                entry = hist[pid]
                st = entry.get("status", {})
                if st.get("status_str") == "error":
                    raise RuntimeError(json.dumps(st.get("messages", st), ensure_ascii=False)[:400])
                for _nid, out in entry.get("outputs", {}).items():
                    for img in out.get("images", []):
                        sub = img.get("subfolder", "")
                        fn = img.get("filename", "")
                        out_rel = f"{sub}/{fn}" if sub else fn
                break
            with STATE_LOCK:
                STATE["elapsed"] = round(time.time() - t0, 1)
            time.sleep(0.9)

        if out_rel:
            _sync_comfy_output(out_rel)
            src_meta = load_history().get(rel_path, {})
            save_history_entry(out_rel, {
                "ts": int(time.time()),
                "raw_text": src_meta.get("raw_text", ""),
                "prompt": src_meta.get("prompt", ""),
                "negative": src_meta.get("negative", ""),
                "target": src_meta.get("target", "upscale"),
                "target_name": f"{src_meta.get('target_name', '原图')} · 2×超分",
                "size_label": "2× 高清放大",
                "ref_file": rel_path,
                "understanding": src_meta.get("understanding", "RealESRGAN 2× 锐利超分"),
                "reason": "高清放大",
            })

        with STATE_LOCK:
            STATE["stage"] = 3
            STATE["busy"] = False
            STATE["last_file"] = out_rel
            STATE["elapsed"] = round(time.time() - t0, 1)
            STATE["msg"] = f"2× 超分完成 · {STATE['elapsed']}s"
            STATE["error"] = ""
    except Exception as e:
        CANCEL_EVENT.clear()
        with STATE_LOCK:
            STATE["busy"] = False
            STATE["error"] = str(e)
            STATE["msg"] = "超分出错"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return

    def _send_json(self, obj, code=200):
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/":
            with open(UI_HTML_PATH, "rb") as f:
                html = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return
        if parsed.path == "/canvas":
            with open(CANVAS_HTML_PATH, "rb") as f:
                html = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return
        if parsed.path == "/api/status":
            with STATE_LOCK:
                snap = dict(STATE)
            if snap.get("busy") and snap.get("started_at"):
                snap["elapsed"] = round(time.time() - snap["started_at"], 1)
            comfy_ok = comfy_alive(use_cache=True)
            snap["comfy_ok"] = comfy_ok
            snap["gpu"] = get_gpu_stats(use_cache=True) if comfy_ok else None
            with QUEUE_LOCK:
                snap["queue_len"] = len(JOB_QUEUE)
                snap["queue_previews"] = [str(q.get("prompt") or q.get("text") or "参考图重绘")[:28] for q in JOB_QUEUE[:5]]
            self._send_json(snap)
            return
        if parsed.path == "/api/health":
            self._send_json(get_health_report())
            return
        if parsed.path == "/api/prompt_history":
            self._send_json(list_prompt_history())
            return
        if parsed.path == "/api/live_preview":
            with STATE_LOCK:
                data = _LIVE_PREVIEW["data"]
                ctype = _LIVE_PREVIEW["ctype"]
            if not data:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if parsed.path == "/favicon.ico":
            fav_path = os.path.join(ASSETS_DIR, "favicon.ico")
            if not os.path.isfile(fav_path):
                fav_path = os.path.join(ASSETS_DIR, "aura_chibi_avatar.png")
            if os.path.isfile(fav_path):
                with open(fav_path, "rb") as f:
                    data = f.read()
                self.send_response(200)
                self.send_header("Content-Type", "image/x-icon" if fav_path.endswith(".ico") else "image/png")
                self.send_header("Cache-Control", "public, max-age=86400")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
        if parsed.path.startswith("/assets/"):
            rel = urllib.parse.unquote(parsed.path[8:])
            full = _safe_join(ASSETS_DIR, rel)
            if not full or not os.path.isfile(full):
                self.send_error(404)
                return
            ctype, _ = mimetypes.guess_type(full)
            with open(full, "rb") as f:
                data = f.read()
            self.send_response(200)
            self.send_header("Content-Type", ctype or "application/octet-stream")
            self.send_header("Cache-Control", "public, max-age=3600")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if parsed.path == "/api/gallery":
            qs = urllib.parse.parse_qs(parsed.query)
            try:
                lim = max(20, min(1000, int((qs.get("limit") or ["120"])[0])))
            except Exception:
                lim = 120
            try:
                off = max(0, int((qs.get("offset") or ["0"])[0]))
            except Exception:
                off = 0
            self._send_json(list_gallery_items(limit=lim, offset=off))
            return
        if parsed.path == "/api/trash":
            self._send_json({"ok": True, "items": list_trash_items()})
            return
        if parsed.path == "/api/meta":
            qs = urllib.parse.parse_qs(parsed.query)
            rel = (qs.get("file") or [""])[0]
            hist = load_history()
            self._send_json({"ok": True, "meta": hist.get(rel)})
            return
        if parsed.path == "/api/local_models":
            qs = urllib.parse.parse_qs(parsed.query)
            base_url = (qs.get("base_url") or [None])[0]
            self._send_json(prompt_harness.list_local_models(base_url))
            return
        if parsed.path == "/api/loras":
            self._send_json({"ok": True, "loras": scan_local_loras()})
            return
        if parsed.path == "/api/inspire":
            self._send_json(load_inspire_catalog())
            return
        if parsed.path == "/api/my_assets":
            self._send_json(scan_my_assets())
            return
        if parsed.path.startswith("/my_asset_thumb/"):
            rest = parsed.path[16:]
            if "/" not in rest:
                self.send_error(404)
                return
            root_idx, rel_enc = rest.split("/", 1)
            rel_posix = urllib.parse.unquote(rel_enc)
            full = _resolve_my_asset(root_idx, rel_posix)
            if not full:
                self.send_error(404)
                return
            try:
                data = get_or_make_asset_thumb(full)
            except Exception:
                self.send_error(500)
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/webp")
            self.send_header("Cache-Control", "public, max-age=86400")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if parsed.path.startswith("/refstyle_thumb/"):
            fn = os.path.basename(urllib.parse.unquote(parsed.path[16:]))
            if not _SAFE_THUMB_RE.match(fn):
                self.send_error(404)
                return
            full = os.path.join(REFSTYLE_DIR, "assets", "style_gallery", fn)
            if not os.path.isfile(full):
                self.send_error(404)
                return
            with open(full, "rb") as f:
                data = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "image/webp")
            self.send_header("Cache-Control", "public, max-age=86400")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if parsed.path.startswith("/api/trash_thumb/"):
            tid = os.path.basename(urllib.parse.unquote(parsed.path[17:]))
            full = _safe_join(TRASH_DIR, tid)
            if not full or not os.path.isfile(full):
                self.send_error(404)
                return
            try:
                data = get_or_make_asset_thumb(full)
            except Exception:
                self.send_error(500)
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/webp")
            self.send_header("Cache-Control", "public, max-age=86400")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if parsed.path.startswith("/img_thumb/"):
            rel = urllib.parse.unquote(parsed.path[11:])
            full = _safe_join(OUT_DIR, rel)
            if not full or not os.path.isfile(full):
                self.send_error(404)
                return
            try:
                data = get_or_make_asset_thumb(full)
            except Exception:
                self.send_error(500)
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/webp")
            self.send_header("Cache-Control", "public, max-age=86400")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if parsed.path.startswith("/img/"):
            rel = urllib.parse.unquote(parsed.path[5:])
            full = _safe_join(OUT_DIR, rel)
            if not full or not os.path.isfile(full):
                self.send_error(404)
                return
            ctype, _ = mimetypes.guess_type(full)
            with open(full, "rb") as f:
                data = f.read()
            self.send_response(200)
            self.send_header("Content-Type", ctype or "application/octet-stream")
            self.send_header("Cache-Control", "public, max-age=86400")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        self.send_error(404)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        if self.path == "/api/upload_cutout":
            raw = self.rfile.read(length) if length else b""
            if not raw:
                self._send_json({"ok": False, "error": "空文件"})
                return
            CANCEL_EVENT.clear()
            with STATE_LOCK:
                if STATE["busy"]:
                    self._send_json({"ok": False, "error": "当前已有任务在进行中"})
                    return
                STATE["busy"] = True
                STATE["stage"] = 1
                STATE["error"] = ""
                STATE["elapsed"] = 0.0
                STATE["started_at"] = time.time()
                STATE["msg"] = "已接收图片，准备透明抠图..."
            inp_name = f"studio_up_{int(time.time())}.png"
            inp_path = os.path.join(COMFY_DIR, "input", inp_name)
            os.makedirs(os.path.dirname(inp_path), exist_ok=True)
            with open(inp_path, "wb") as f:
                f.write(raw)
            threading.Thread(target=_run_job_then_drain, args=(_run_cutout_rgba, inp_path, inp_name), daemon=True).start()
            self._send_json({"ok": True})
            return

        if self.path == "/api/upload_ref":
            raw = self.rfile.read(length) if length else b""
            if not raw:
                self._send_json({"ok": False, "error": "空文件"})
                return
            ref_name = f"Ref_Upload_{int(time.time() * 1000)}_{random.randint(1000, 9999)}.png"
            ref_full = os.path.join(OUT_DIR, ref_name)
            with open(ref_full, "wb") as f:
                f.write(raw)
            self._send_json({"ok": True, "file": ref_name})
            return

        if self.path == "/api/png_info":
            raw = self.rfile.read(length) if length else b""
            if not raw:
                self._send_json({"ok": False, "error": "空文件"})
                return
            self._send_json(extract_png_info(raw))
            return

        if self.path == "/api/transcribe":
            raw = self.rfile.read(length) if length else b""
            self._send_json(transcribe_audio_bytes(raw))
            return

        try:
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
        except Exception:
            self._send_json({"ok": False, "error": "请求 JSON 格式无效"}, code=400)
            return
        if self.path == "/api/cancel":
            cancel_active_job()
            self._send_json({"ok": True})
            return
        if self.path == "/api/queue/clear":
            with QUEUE_LOCK:
                n = len(JOB_QUEUE)
                JOB_QUEUE.clear()
            self._send_json({"ok": True, "cleared": n})
            return
        if self.path == "/api/favorite":
            self._send_json(toggle_favorite(body.get("file", "")))
            return
        if self.path == "/api/generate":
            with STATE_LOCK:
                is_busy = STATE["busy"]
            if is_busy:
                with QUEUE_LOCK:
                    if len(JOB_QUEUE) >= 10:
                        self._send_json({"ok": False, "error": "队列已满（最多排队 10 条任务）"})
                        return
                    JOB_QUEUE.append(body)
                    qlen = len(JOB_QUEUE)
                self._send_json({"ok": True, "queued": True, "queue_len": qlen})
                return
            CANCEL_EVENT.clear()
            _reset_progress()
            with STATE_LOCK:
                STATE["busy"] = True
                STATE["stage"] = 1
                STATE["error"] = ""
                STATE["elapsed"] = 0.0
                STATE["started_at"] = time.time()
                STATE["completed"] = 0
                STATE["batch_total"] = max(1, min(4, int(body.get("batch") or 1)))
                STATE["msg"] = "准备中..."
            threading.Thread(target=_run_job_then_drain, args=(run_smart_job, body), daemon=True).start()
            self._send_json({"ok": True, "queued": False, "queue_len": 0})
            return
        if self.path == "/api/reroll":
            rel = (body.get("file") or "").strip()
            reroll_cfg = (load_history().get(rel) or {}).get("job") if rel else LAST_RUN
            if not reroll_cfg:
                self._send_json({"ok": False, "error": "这张图没有保存完整参数，无法原样重绘" if rel else "请先生成一次，之后即可一键再来一张"})
                return
            with STATE_LOCK:
                is_busy = STATE["busy"]
            if is_busy:
                with QUEUE_LOCK:
                    if len(JOB_QUEUE) >= 10:
                        self._send_json({"ok": False, "error": "队列已满（最多排队 10 条任务）"})
                        return
                    JOB_QUEUE.append({"_reroll": reroll_cfg, "prompt": "再来一张：" + str(reroll_cfg.get("raw_text") or "")})
                    qlen = len(JOB_QUEUE)
                self._send_json({"ok": True, "queued": True, "queue_len": qlen})
                return
            CANCEL_EVENT.clear()
            with STATE_LOCK:
                if STATE["busy"]:
                    self._send_json({"ok": False, "error": "当前已有任务在生成中"})
                    return
                STATE["busy"] = True
                STATE["stage"] = 2
                STATE["error"] = ""
                STATE["elapsed"] = 0.0
                STATE["started_at"] = time.time()
                STATE["completed"] = 0
                STATE["batch_total"] = 1
                STATE["msg"] = "换个种子再来一张..."
            threading.Thread(target=_run_job_then_drain, args=(run_reroll_job, reroll_cfg), daemon=True).start()
            self._send_json({"ok": True})
            return
        if self.path == "/api/cutout":
            CANCEL_EVENT.clear()
            with STATE_LOCK:
                if STATE["busy"]:
                    self._send_json({"ok": False, "error": "当前已有任务在进行中"})
                    return
                STATE["busy"] = True
                STATE["stage"] = 1
                STATE["error"] = ""
                STATE["elapsed"] = 0.0
                STATE["started_at"] = time.time()
                STATE["msg"] = "准备透明抠图..."
            threading.Thread(target=_run_job_then_drain, args=(run_cutout_existing, body.get("file", "")), daemon=True).start()
            self._send_json({"ok": True})
            return
        if self.path == "/api/refine":
            CANCEL_EVENT.clear()
            _reset_progress()
            with STATE_LOCK:
                if STATE["busy"]:
                    self._send_json({"ok": False, "error": "当前已有任务在进行中"})
                    return
                STATE["busy"] = True
                STATE["stage"] = 1
                STATE["error"] = ""
                STATE["elapsed"] = 0.0
                STATE["started_at"] = time.time()
                STATE["msg"] = "准备低噪二遍精修..."
            threading.Thread(target=_run_job_then_drain, args=(run_refine_existing, body.get("file", "")), daemon=True).start()
            self._send_json({"ok": True})
            return
        if self.path == "/api/vision_repair":
            CANCEL_EVENT.clear()
            _reset_progress()
            with STATE_LOCK:
                if STATE["busy"]:
                    self._send_json({"ok": False, "error": "当前已有任务在进行中"})
                    return
                STATE["busy"] = True
                STATE["stage"] = 1
                STATE["error"] = ""
                STATE["elapsed"] = 0.0
                STATE["started_at"] = time.time()
                STATE["msg"] = "准备 AI 视觉自检修图..."
            threading.Thread(target=_run_job_then_drain, args=(run_vision_repair_existing, body.get("file", "")), daemon=True).start()
            self._send_json({"ok": True})
            return
        if self.path == "/api/face_fix":
            CANCEL_EVENT.clear()
            _reset_progress()
            with STATE_LOCK:
                if STATE["busy"]:
                    self._send_json({"ok": False, "error": "当前已有任务在进行中"})
                    return
                STATE["busy"] = True
                STATE["stage"] = 1
                STATE["error"] = ""
                STATE["elapsed"] = 0.0
                STATE["started_at"] = time.time()
                STATE["msg"] = "准备局部人脸精修（FaceDetailer）..."
            threading.Thread(target=_run_job_then_drain, args=(run_face_fix_existing, body.get("file", "")), daemon=True).start()
            self._send_json({"ok": True})
            return
        if self.path == "/api/free_vram":
            self._send_json(free_comfy_vram())
            return
        if self.path == "/api/shutdown_engines":
            self._send_json(shutdown_background_engines(body.get("target", "all")))
            return
        if self.path == "/api/upscale":
            CANCEL_EVENT.clear()
            with STATE_LOCK:
                if STATE["busy"]:
                    self._send_json({"ok": False, "error": "当前已有任务在进行中"})
                    return
                STATE["busy"] = True
                STATE["stage"] = 1
                STATE["error"] = ""
                STATE["elapsed"] = 0.0
                STATE["started_at"] = time.time()
                STATE["msg"] = "准备 2× 高清超分..."
            threading.Thread(target=_run_job_then_drain, args=(run_upscale_existing, body.get("file", "")), daemon=True).start()
            self._send_json({"ok": True})
            return
        if self.path == "/api/inpaint":
            CANCEL_EVENT.clear()
            _reset_progress()
            with STATE_LOCK:
                if STATE["busy"]:
                    self._send_json({"ok": False, "error": "当前已有任务在进行中"})
                    return
                STATE["busy"] = True
                STATE["stage"] = 1
                STATE["error"] = ""
                STATE["elapsed"] = 0.0
                STATE["started_at"] = time.time()
                STATE["msg"] = "准备独立画布局部重绘..."
            threading.Thread(target=_run_job_then_drain, args=(run_inpaint_job, body), daemon=True).start()
            self._send_json({"ok": True})
            return
        if self.path == "/api/delete":
            rel = body.get("file", "")
            ok, info = move_to_trash(rel)
            self._send_json({"ok": ok, "trash_id": info if ok else "", "error": "" if ok else info})
            return
        if self.path == "/api/delete_batch":
            rels = body.get("files") or []
            if not isinstance(rels, list) or not rels:
                self._send_json({"ok": False, "error": "未选择要删除的文件"})
                return
            deleted = 0
            errors = []
            for rel in rels:
                ok, info = move_to_trash(rel)
                if ok:
                    deleted += 1
                else:
                    errors.append(f"{rel}: {info}")
            self._send_json({"ok": True, "deleted": deleted, "errors": errors})
            return
        if self.path == "/api/trash/restore":
            ok, info = restore_from_trash(body.get("id", ""))
            self._send_json({"ok": ok, "file": info if ok else "", "error": "" if ok else info})
            return
        if self.path == "/api/trash/empty":
            n = empty_trash()
            self._send_json({"ok": True, "cleared": n})
            return
        if self.path == "/api/open_dir":
            try:
                os.startfile(OUT_DIR)
            except Exception:
                pass
            self._send_json({"ok": True})
            return
        self.send_error(404)


def main():
    url = f"http://{HOST}:{PORT}"
    open_page = os.environ.get("AURA_OPEN_BROWSER") == "1"
    if open_page:
        try:
            with socket.create_connection((HOST, PORT), timeout=1):
                pass
            webbrowser.open(url)    # 已经开着，直接打开页面，不重复启动
            return
        except OSError:
            pass
    _start_comfy_ws_watcher()
    print(f"[Aura Studio · Local Creative Atelier] 启动成功: http://{HOST}:{PORT}", flush=True)
    print(f"[存储分层] 热模型: D盘固态  |  作品与透明抠图: {OUT_DIR}", flush=True)
    srv = ThreadingHTTPServer((HOST, PORT), Handler)
    if open_page:       # 服务就绪后再开页面，不会先看到“无法访问”
        webbrowser.open(url)
    srv.serve_forever()


if __name__ == "__main__":
    main()
