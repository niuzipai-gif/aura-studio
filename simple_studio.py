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
import time
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from PIL import Image

import prompt_harness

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
LOCAL_VLM_GGUF = os.environ.get("AURA_VLM_GGUF", _CFG.get("local_vlm_gguf", r"D:\AI Model\llm\Huihui-Qwen3-VL-8B-Instruct-abliterated.Q4_K_M.gguf"))
LOCAL_VLM_MMPROJ = os.environ.get("AURA_VLM_MMPROJ", _CFG.get("local_vlm_mmproj", r"D:\AI Model\llm\Huihui-Qwen3-VL-8B-Instruct-abliterated.mmproj-Q8_0.gguf"))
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
            if not fn.startswith(("studio_ref_", "studio_cut_", "studio_up_")):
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
    return {
        "ok": True,
        "version": "12.0",
        "comfy_ok": comfy_ok,
        "gpu": gpu,
        "llm_ok": bool(llm_probe.get("ok")),
        "llm_models": llm_probe.get("models") or [],
        "llm_gguf_ready": os.path.isfile(LOCAL_GGUF_PATH),
        "vlm_ready": vlm_ready,
        "face_detailer_mode": face_mode,
        "ready_count": ready_count,
        "total_count": len(models_out),
        "models": models_out,
        "tools": [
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
        return {"ok": True, "already_idle": True, "freed_gb": 0.0, "msg": "ComfyUI 当前未运行，显存已空闲"}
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
        ports.append(("ComfyUI (8188)", 8188))
    if target in ("all", "llm"):
        ports.append(("本地破甲 LLM (8080)", 8080))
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
            COMFY_PY, "-s", "main.py", "--windows-standalone-build",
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
        STATE["msg"] = f"正在按需拉起本地破甲{'视觉大脑' if use_vlm else '模型'} {gguf_name}（纯 CPU 零显存）..."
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
    subprocess.Popen(
        cmd,
        cwd=os.path.dirname(LLAMA_SERVER_EXE),
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    for _ in range(45):
        if prompt_harness.list_local_models(url)["ok"]:
            return True
        time.sleep(1.0)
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


def build_workflow(model_id, prompt, neg_prompt, w, h, seed, steps, cfg, ref_input_name=None, denoise=1.0, loras=None, use_pag=False, ref_mode="img2img", char_input_name=None, use_omni_lora=None):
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
        if ref_input_name:
            try:
                inp_p = os.path.join(COMFY_DIR, "input", ref_input_name)
                if os.path.isfile(inp_p):
                    with Image.open(inp_p) as _im:
                        _ratio = _im.width / max(1, _im.height)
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
            "resolution": 1024,
            "targets": 1,
        }
        if ref_input_name:
            wf["20"] = {"class_type": "LoadImage", "inputs": {"image": ref_input_name}}
            enc_in["images.image_1"] = ["20", 0]
        if char_input_name:
            wf["21"] = {"class_type": "LoadImage", "inputs": {"image": char_input_name}}
            enc_in["images.image_2"] = ["21", 0]
        wf["8"] = {"class_type": "TextEncodeQwenImage21", "inputs": enc_in}
        if ref_input_name:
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
        return {"ok": False, "error": "该图片未包含 ComfyUI 或 WebUI 提示词元数据"}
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
    threading.Thread(target=_run_job_then_drain, args=(run_smart_job, next_body), daemon=True).start()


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


def _run_comfy_batch(target, prompt, neg, size_id, batch, t0, raw_text="", ref_rel=None, denoise=0.65, route_meta=None, loras=None, fixed_seed=None, override_steps=None, override_cfg=None, use_pag=False, auto_face_fix=False, ref_mode="img2img", char_ref_rel=None, use_omni_lora=None):
    if not ensure_comfy_started():
        raise RuntimeError("未能启动本机 ComfyUI 引擎（8188 端口）")

    model_cfg = MODEL_MAP[target]
    size_cfg = SIZE_MAP[size_id]
    use_steps = int(override_steps) if override_steps else model_cfg["steps"]
    use_cfg = float(override_cfg) if (override_cfg is not None and override_cfg != "") else model_cfg["cfg"]
    ref_input = _stage_ref_image(ref_rel) if ref_rel else None
    char_input = _stage_ref_image(char_ref_rel) if char_ref_rel else None
    last_out = ""
    completed = 0
    for i in range(batch):
        if CANCEL_EVENT.is_set():
            break
        seed = (int(fixed_seed) + i) if (fixed_seed is not None and int(fixed_seed) > 0) else random.randint(1, 2_000_000_000)
        wf = build_workflow(
            target, prompt, neg, size_cfg["w"], size_cfg["h"], seed,
            use_steps, use_cfg, ref_input_name=ref_input, denoise=denoise, loras=loras, use_pag=use_pag, ref_mode=ref_mode, char_input_name=char_input, use_omni_lora=use_omni_lora,
        )
        mode_tag = {
            "swap_char": "双图换角色",
            "omni_edit": "多模态智能改图",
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
            STATE["msg"] = f"{model_cfg['name']}{lora_tag} · {size_cfg['label']} {mode_tag}中{tag}..."
        res = comfy_request("/api/prompt", {"prompt": wf, "client_id": _COMFY_CLIENT_ID})
        pid = res.get("prompt_id")
        if not pid:
            raise RuntimeError(f"提交失败: {res}")
        while True:
            if CANCEL_EVENT.is_set():
                break
            hist = comfy_request(f"/api/history/{pid}")
            if pid in hist:
                entry = hist[pid]
                st = entry.get("status", {})
                if st.get("status_str") == "error":
                    raise RuntimeError(json.dumps(st.get("messages", st), ensure_ascii=False)[:400])
                for _nid, out in entry.get("outputs", {}).items():
                    for img in out.get("images", []):
                        sub = img.get("subfolder", "")
                        fn = img.get("filename", "")
                        last_out = f"{sub}/{fn}" if sub else fn
                _sync_comfy_output(last_out)
                save_history_entry(last_out, {
                    "ts": int(time.time()),
                    "raw_text": raw_text,
                    "prompt": prompt,
                    "negative": neg,
                    "target": target,
                    "target_name": model_cfg["name"],
                    "size_label": size_cfg["label"],
                    "seed": seed,
                    "ref_file": ref_rel or "",
                    "denoise": denoise if ref_input else 1.0,
                    "loras": loras or [],
                    "understanding": (route_meta or {}).get("understanding", ""),
                    "reason": (route_meta or {}).get("reason", ""),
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
        omni_quality = (params.get("omni_quality") or "hq24").strip().lower()
        ref_mode = (params.get("ref_mode") or "omni_edit").strip().lower()
        if ref_mode not in ("omni_edit", "swap_char", "img2img", "pose", "depth", "face"):
            ref_mode = "omni_edit" if ref_rel else "img2img"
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
            or (ref_rel and ref_mode == "omni_edit")
            or (override_model == "qwen_omni")
            or (override_model == "auto" and not ref_rel and llm_provider != "minimax")
        )

        use_omni_lora = None
        if use_native_omni:
            # v11.0 黄金配方：默认精绘 26 步真 CFG 模式（仅当检测到无限制/擦边意图时挂 Omni v0.2 LoRA，常规/二次元/换角直走纯原版 Qwen 2.1，解剖与物理准确率大幅领先且快一倍！）
            wants_hq = (omni_quality != "turbo8")
            needs_uncensored = _needs_uncensored_omni_lora(raw_text)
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
                STATE["msg"] = f"Qwen-Image 2.1 多模态引擎准备中（{q_label}）..."
            if ref_rel and ref_mode == "swap_char" and char_ref_rel:
                extra = f"额外要求：{raw_text}。" if raw_text else ""
                # v12.0 视觉读图规划：高精模式下由纯 CPU 本地破甲 Qwen3-VL-8B 先真实看懂 <image1> 姿态/道具与 <image2> 角色确切发长/标志特征（0显存）
                pose_cue = ""
                char_cue = ""
                vlm_planned = False
                if is_hq_mode and llm_provider != "direct" and os.path.isfile(LOCAL_VLM_GGUF) and os.path.isfile(LOCAL_VLM_MMPROJ):
                    p1_abs = _resolve_ref_abs_path(ref_rel)
                    p2_abs = _resolve_ref_abs_path(char_ref_rel)
                    if p1_abs and p2_abs:
                        try:
                            with STATE_LOCK:
                                STATE["msg"] = "本地破甲视觉大脑正在双图读图规划（提取真实姿态、道具与确切发长 · 0显存）..."
                            if ensure_local_llm_started(local_url):
                                vp = prompt_harness.plan_qwen_swap_with_vlm(
                                    p1_abs, p2_abs, raw_text=raw_text, swap_scope=swap_scope, swap_style=swap_style, base_url=local_url
                                )
                                if vp.get("ok"):
                                    pose_cue = vp.get("pose_summary") or ""
                                    char_cue = vp.get("char_summary") or ""
                                    vlm_planned = bool(pose_cue or char_cue)
                        except Exception:
                            pass
                pose_anchor = f"（图1真实姿态与道具：{pose_cue}）" if pose_cue else ""
                char_anchor = f"（图2角色准确特征：{char_cue}）" if char_cue else ""
                vlm_tag = " · 视觉规划" if vlm_planned else ""
                sheet_guard = "仅绘制单人完整画面（若<image2>是多视角三视图或表情表，只提取其中单个角色形象，不复制多视角排版），严格保持正常人体两条手臂与两只手（绝不把设定图的垂袖画成多余手臂），双手五指清晰自然。"
                if swap_style == "real":
                    style_clause = "整体统一为真实三次元电影级真人写实摄影与Cosplay面料质感，人脸清晰精致、全身受光与场景完全融合。"
                    style_tag = " · 统一真人"
                elif swap_style == "anime":
                    style_clause = "整体统一为精致日系二次元插画画风，线条、肤色与环境光影和谐统一。"
                    style_tag = " · 统一二次元"
                else:
                    style_clause = "渲染质感与光影完全融入整体画面，自然统一无贴头感。"
                    style_tag = ""
                if swap_scope == "face":
                    final_prompt = f"保持<image1>中的身体姿势{pose_anchor}、服装、镜头景别与背景一致，仅将<image1>人物的脸部五官、神态与发色发型发长替换为<image2>中的角色{char_anchor}。{style_clause}{sheet_guard}{extra}"
                    reason_txt = f"Qwen 2.1 · 双图只换脸 ({q_label}{vlm_tag}{style_tag})"
                elif swap_scope == "outfit":
                    final_prompt = f"让<image2>中的角色穿上<image1>中人物的服装并100%保持<image1>的身体姿态、手势、道具与镜头景别构图{pose_anchor}：头部的五官、瞳色、神态以及发色发型和实际发长100%按<image2>还原{char_anchor}（绝不沿用<image1>的旧发长），同时保持<image1>的服装穿着逻辑、环境逆光与前后遮挡关系自然合理。{style_clause}{sheet_guard}{extra}"
                    reason_txt = f"Qwen 2.1 · 换角穿原图衣 ({q_label}{vlm_tag}{style_tag})"
                else:
                    final_prompt = f"将<image1>中的人物完全替换为<image2>中的角色，并换穿<image2>角色自己的完整服装、配饰与鞋袜：100%严格保持<image1>的身体姿态与镜头景别构图{pose_anchor}（原图是仰躺、坐姿、俯身还是站姿均严格保持，绝不擅自改成站姿或坐姿），同时100%忠实还原<image2>角色原本的发色发型发长、独特瞳孔特征、神态以及所有标志性造型细节{char_anchor}。{style_clause}{sheet_guard}{extra}"
                    reason_txt = f"Qwen 2.1 · 双图换角色 ({q_label}{vlm_tag}{style_tag})"
                und_txt = f"双图换角色（底图 <image1> + 角色 <image2>{vlm_tag}{style_tag} · {q_label}）{(' · ' + raw_text[:28]) if raw_text else ''}"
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
                            STATE["msg"] = f"本地破甲大脑正在做中文结构化导演增强（防克隆/防手部物理穿帮）..."
                        ensure_local_llm_started(local_url)
                        en = prompt_harness.enrich_qwen_chinese_prompt(
                            raw_text, ethnicity=ethnicity, provider="local", model=local_model, base_url=local_url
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
                "negative": ("多余手臂，四条手臂，多余肢体，多指，畸形手，肢体融合" if is_hq_mode else ""),
            }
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
                    raw_text, provider=llm_provider, model=local_model, base_url=local_url
                )
                if llm_provider != "direct":
                    routed = prompt_harness.apply_ethnicity_to_result(routed, raw_text, ethnicity=ethnicity)
            else:
                routed = prompt_harness.refine_prompt(
                    raw_text, target=effective_override, provider=llm_provider, model=local_model, base_url=local_url
                )
                routed["media"] = "video" if effective_override == "h3_video" else "image"
                routed["size"] = override_size if override_size != "auto" else "sq"
                routed["reason"] = "改图沿用原图底模" if (override_model == "auto" and ref_rel) else "手动指定模型"
                if llm_provider != "direct":
                    routed = prompt_harness.apply_ethnicity_to_result(routed, raw_text, ethnicity=ethnicity)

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
            "target_name": MODEL_MAP.get(target, {"name": "MiniMax H3 视频 5 段式"})["name"],
            "size_label": SIZE_MAP[size_id]["label"],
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
            use_omni_lora=use_omni_lora,
        )
    except Exception as e:
        with STATE_LOCK:
            STATE["busy"] = False
            STATE["error"] = str(e)
            STATE["msg"] = "执行出错"


def run_vision_repair_existing(rel_file):
    """v12.0 AI 视觉自检微创修图：由纯 CPU 本地破甲 Qwen3-VL-8B 放大审片挑刺，再直连 Qwen-Image 2.1 做定点局部精修。"""
    t0 = time.time()
    try:
        full = _safe_join(OUT_DIR, rel_file)
        if not full or not os.path.isfile(full):
            raise RuntimeError("找不到需要自检修图的原图片")
        hist = load_history()
        meta = hist.get(rel_file) or {}
        user_goal = str(meta.get("raw_text") or "").strip()
        with STATE_LOCK:
            STATE["stage"] = 1
            STATE["msg"] = "本地破甲视觉大脑正在全分辨率挑刺审片（检查手指/肢体/镜影/道具 · 0显存）..."
        if not ensure_local_llm_started(None):
            raise RuntimeError("本地视觉大脑服务未就绪（请确认 8080 端口 llama-server 可用）")
        crit = prompt_harness.critique_image_with_vlm(full, user_goal=user_goal)
        if not crit.get("ok"):
            raise RuntimeError(crit.get("error") or "视觉质检失败")
        defects = crit.get("defects") or []
        rep_inst = crit.get("repair_instruction") or ""
        score = crit.get("score", 7)
        defect_summary = "；".join(defects[:3]) if defects else "细节微调"
        edit_prompt = f"基于<image1>做极精准的局部微创精修：{rep_inst}。严格保持<image1>其余所有完好人物身份、表情、构图、服饰与环境光影100%不变，双手五指自然准确。"
        neg_anat = "多余手臂，四条手臂，多余肢体，多指，畸形手，肢体融合"
        with STATE_LOCK:
            STATE["stage"] = 2
            STATE["msg"] = f"视觉质检 {score}/10（发现：{defect_summary[:26]}），Qwen 2.1 微创精修中..."
        if not ensure_comfy_started():
            raise RuntimeError("未能启动本机 ComfyUI 引擎")
        inp = _stage_ref_image(rel_file)
        if not inp:
            raise RuntimeError("参考图暂存失败")
        seed = random.randint(1, 2_000_000_000)
        needs_uncensored = _needs_uncensored_omni_lora(user_goal)
        wf = build_workflow(
            "qwen_omni", edit_prompt, neg_anat, 1024, 1024, seed,
            22, 4.0 if not needs_uncensored else 4.5,
            ref_input_name=inp, ref_mode="omni_edit", use_omni_lora=needs_uncensored,
        )
        res = comfy_request("/api/prompt", {"prompt": wf, "client_id": _COMFY_CLIENT_ID})
        pid = res.get("prompt_id")
        if not pid:
            raise RuntimeError(f"微创精修提交失败: {res}")
        last_out = ""
        while True:
            if CANCEL_EVENT.is_set():
                CANCEL_EVENT.clear()
                with STATE_LOCK:
                    STATE["stage"] = 3
                    STATE["busy"] = False
                    STATE["msg"] = "已取消 AI 自检修图"
                return
            h = comfy_request(f"/api/history/{pid}")
            if pid in h:
                entry = h[pid]
                st = entry.get("status", {})
                if st.get("status_str") == "error":
                    raise RuntimeError(json.dumps(st.get("messages", st), ensure_ascii=False)[:400])
                for _nid, out in entry.get("outputs", {}).items():
                    for img in out.get("images", []):
                        sub = img.get("subfolder", "")
                        fn = img.get("filename", "")
                        last_out = f"{sub}/{fn}" if sub else fn
                break
            with STATE_LOCK:
                STATE["elapsed"] = round(time.time() - t0, 1)
            time.sleep(1.0)
        _sync_comfy_output(last_out)
        save_history_entry(last_out, {
            "ts": int(time.time()),
            "raw_text": user_goal,
            "prompt": edit_prompt,
            "negative": neg_anat,
            "target": "qwen_omni",
            "target_name": "Qwen 2.1 · AI视觉自检修图",
            "size_label": meta.get("size_label", "原图比例"),
            "seed": seed,
            "ref_file": rel_file,
            "understanding": f"VLM 审片({score}/10) 发现：{defect_summary}",
            "reason": "Qwen3-VL 挑刺 + Qwen 2.1 微创精修",
        })
        _reset_progress()
        with STATE_LOCK:
            STATE["stage"] = 3
            STATE["busy"] = False
            STATE["last_file"] = last_out
            STATE["elapsed"] = round(time.time() - t0, 1)
            STATE["msg"] = f"AI 自检修图完成（{STATE['elapsed']}s · 已修复：{defect_summary[:24]}）"
            STATE["error"] = ""
    except Exception as e:
        _reset_progress()
        with STATE_LOCK:
            STATE["busy"] = False
            STATE["error"] = str(e)
            STATE["msg"] = "AI 自检修图失败"


def run_reroll_job():
    t0 = time.time()
    try:
        cfg = LAST_RUN
        if not cfg:
            raise RuntimeError("还没有可复用的生成记录")
        _run_comfy_batch(
            cfg["target"], cfg["prompt"], cfg["neg"], cfg["size_id"], 1, t0,
            raw_text=cfg.get("raw_text", ""), ref_rel=cfg.get("ref_rel"),
            denoise=cfg.get("denoise", 0.58), route_meta=cfg.get("route_meta"), loras=cfg.get("loras"),
            override_steps=cfg.get("override_steps"), override_cfg=cfg.get("override_cfg"),
            ref_mode=cfg.get("ref_mode", "omni_edit"), char_ref_rel=cfg.get("char_ref_rel"),
            use_omni_lora=cfg.get("use_omni_lora"),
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
            raise RuntimeError("未能启动本机 ComfyUI 引擎")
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
        res = comfy_request("/api/prompt", {"prompt": wf, "client_id": _COMFY_CLIENT_ID})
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
            hist = comfy_request(f"/api/history/{pid}")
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
            raise RuntimeError("未能启动本机 ComfyUI 引擎")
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
        res = comfy_request("/api/prompt", {"prompt": wf, "client_id": _COMFY_CLIENT_ID})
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
            hist = comfy_request(f"/api/history/{pid}")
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
            raise RuntimeError("未能启动本机 ComfyUI 引擎")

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
        res = comfy_request("/api/prompt", {"prompt": wf, "client_id": _COMFY_CLIENT_ID})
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
            hist = comfy_request(f"/api/history/{pid}")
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
            raise RuntimeError("未能启动本机 ComfyUI 引擎")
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
        res = comfy_request("/api/prompt", {"prompt": wf, "client_id": _COMFY_CLIENT_ID})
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
            hist = comfy_request(f"/api/history/{pid}")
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
            raise RuntimeError("未能启动本机 ComfyUI 引擎")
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
        res = comfy_request("/api/prompt", {"prompt": wf, "client_id": _COMFY_CLIENT_ID})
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
            hist = comfy_request(f"/api/history/{pid}")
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
            threading.Thread(target=_run_cutout_rgba, args=(inp_path, inp_name), daemon=True).start()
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
            if not LAST_RUN:
                self._send_json({"ok": False, "error": "请先生成一次，之后即可一键再来一张"})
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
                STATE["msg"] = "复用上次精炼词，极速重绘中..."
            threading.Thread(target=run_reroll_job, daemon=True).start()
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
            threading.Thread(target=run_cutout_existing, args=(body.get("file", ""),), daemon=True).start()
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
            threading.Thread(target=run_refine_existing, args=(body.get("file", ""),), daemon=True).start()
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
            threading.Thread(target=run_vision_repair_existing, args=(body.get("file", ""),), daemon=True).start()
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
            threading.Thread(target=run_face_fix_existing, args=(body.get("file", ""),), daemon=True).start()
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
            threading.Thread(target=run_upscale_existing, args=(body.get("file", ""),), daemon=True).start()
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
    _start_comfy_ws_watcher()
    print(f"[Aura Studio · Local Creative Atelier] 启动成功: http://{HOST}:{PORT}", flush=True)
    print(f"[存储分层] 热模型: D盘固态  |  作品与透明抠图: {OUT_DIR}", flush=True)
    srv = ThreadingHTTPServer((HOST, PORT), Handler)
    srv.serve_forever()


if __name__ == "__main__":
    main()
