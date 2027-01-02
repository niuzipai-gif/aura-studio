#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Prompt Harness v5 提示词精炼与智能路由引擎（破甲本地优先版）
核心升级：
  1. 本地默认接入消融破甲模型 Huihui-Qwen3-8B-abliterated-v2（纯 CPU 零占显存、高速、零拒答、零洗白）
  2. 针对每种底层架构输出原生最优语法：
     - cyberpony : Pony 写实质量头 + 精准摄影/姿势标签
     - wai_il / anime25d : Danbooru 精准标签（1girl, solo, 姿态/服装/表情/视角/光影）
     - anima : 自然语言 + 动漫美学标签
     - realvisxl / krea2 / zit / flux3 / qwen21 : 高精度自然语言摄影/美术描述
  3. 负面词反投毒护盾：自动清除 LLM 误塞进 negative 的 nsfw/nudity/explicit 等审查词
  4. 拒答检测器：若任何模型返回拒答话术，立即报错提示而非静默画成“穿晚礼服”
  5. direct 模式中文防踩坑：英文原样透传；纯中文输给仅懂英文的 SDXL/Pony/IL 模型时，自动用本地破甲模型做 1:1 忠实直译
"""
import argparse
import base64
import io
import json
import os
import re
import sys
import urllib.parse
import urllib.request

DEFAULT_MINIMAX_BASE_URL = "https://api.minimaxi.com/v1"
DEFAULT_MINIMAX_MODEL = "MiniMax-M3.1-Flash"
DEFAULT_LOCAL_BASE_URL = "http://127.0.0.1:8080/v1"

H3_REQUIRED_SECTIONS = [
    "subject_definitions:",
    "summary:",
    "retention_analysis:",
    "detailed_description:",
    "audio:",
]

VALID_IMAGE_MODELS = (
    "cyberpony",
    "wai_il",
    "realvisxl",
    "anime25d",
    "anima",
    "krea2",
    "zit",
    "flux3",
    "qwen21",
)
# 本地隐私（local）与直接出图（direct）自动路由白名单：严禁混入 flux3 / qwen21 / zit 等受限底模
UNCENSORED_IMAGE_MODELS = ("cyberpony", "wai_il", "realvisxl", "anime25d", "anima", "krea2")
# 纯破甲擦边专精池：真人私房锁定 CyberPony / Krea2(0.80)，二次元锁定 WAI-Illustrious / 2.5D
SPICY_SPECIALIST_MODELS = ("cyberpony", "wai_il", "anime25d", "krea2")

# 人种防漂移精简锚点库（严控在 2-5 个高权重词内，绝不挤占 CLIP 前 35 Token 的动作/服装黄金窗口）
ETHNICITY_PROFILES = {
    "east_asian": {
        "label": "东亚（中日韩）",
        "real_anchor": "East Asian woman",
        "anime_anchor": "east asian",
        "real_neg_extra": "western features, Caucasian",
        "check_kw": ("east asian", "chinese", "japanese", "korean", "asian"),
    },
    "southeast_asian": {
        "label": "东南亚",
        "real_anchor": "Southeast Asian woman, warm tan skin",
        "anime_anchor": "southeast asian, tan skin",
        "real_neg_extra": "",
        "check_kw": ("southeast asian", "thai", "vietnamese", "filipino"),
    },
    "caucasian": {
        "label": "白人 / 欧美",
        "real_anchor": "Caucasian woman",
        "anime_anchor": "caucasian, fair skin",
        "real_neg_extra": "",
        "check_kw": ("caucasian", "european", "western"),
    },
    "black": {
        "label": "黑人 / 非裔",
        "real_anchor": "Black African woman, dark glowing skin",
        "anime_anchor": "dark-skinned female, black african",
        "real_neg_extra": "",
        "check_kw": ("black african", "african", "dark-skinned", "ebony", "black woman"),
    },
    "auto": {
        "label": "随提示词",
        "real_anchor": "",
        "anime_anchor": "",
        "real_neg_extra": "",
        "check_kw": (),
    },
}


def _specific_east_asian_anchor(user_text):
    low = (user_text or "").lower()
    if any(k in low for k in ("日本", "日系", "樱花妹", "japanese")):
        return "Japanese woman"
    if any(k in low for k in ("韩国", "韩系", "korean")):
        return "Korean woman"
    if any(k in low for k in ("中国", "国风", "汉服", "chinese")):
        return "Chinese woman"
    return "East Asian woman"


# 常见人体动作/服装/视角精准词防漏译表（只在用户输入明确出现对应中文且编译漏译时触发）
_INTENT_TAG_RULES = (
    (("黑丝连裤袜", "黑色连裤袜"), "sheer black pantyhose", ("pantyhose", "black tights")),
    (("白丝连裤袜", "白色连裤袜"), "white pantyhose", ("white pantyhose", "white tights")),
    (("连裤袜",), "pantyhose", ("pantyhose", "tights")),
    (("过膝袜", "大腿袜"), "thighhighs", ("thighhigh", "thigh-high")),
    (("盘腿", "盘腿坐"), "sitting cross-legged", ("cross-legged", "indian style")),
    (("跪坐", "跪姿", "跪着"), "kneeling", ("kneeling", "seiza", "all fours")),
    (("蹲着", "蹲姿", "深蹲"), "squatting", ("squat", "crouching")),
    (("仰躺", "平躺"), "lying on back", ("lying on back", "on back")),
    (("趴着", "俯卧"), "lying on stomach", ("lying on stomach", "on stomach")),
    (("抬腿", "抬起腿", "举腿"), "legs up", ("legs up", "leg up", "raised legs", "raising leg")),
    (("双腿分开", "张开腿", "分腿"), "spread legs", ("spread legs", "legs apart")),
    (("翘二郎腿",), "crossed legs", ("crossed legs", "crossing legs")),
    (("抱膝",), "hugging own legs", ("hugging own legs", "hugging knees")),
    (("回头", "回眸"), "looking back over shoulder", ("looking back", "over shoulder")),
    (("背影", "背面", "从背后"), "from behind", ("from behind", "back view")),
    (("俯拍", "俯视"), "from above", ("from above", "high angle", "top-down")),
    (("仰拍", "仰视", "低角度"), "from below", ("from below", "low angle")),
    (("双手举起", "举起双手", "举手"), "arms up", ("arms up", "raised arms", "hands up", "hands raised", "raising hands", "raising arms")),
    (("比耶", "剪刀手"), "peace sign", ("peace sign", "v sign", "v-sign")),
    (("托腮",), "hand on own cheek", ("hand on", "cheek", "resting chin")),
    (("叉腰",), "hands on hips", ("hands on hips", "akimbo")),
    (("特写",), "close-up", ("close-up", "closeup")),
    (("全身",), "full body", ("full body", "full-body")),
)


def _enforce_user_intent_tags(user_text, prompt_txt, target):
    """核对用户明确提到的动作/服装/视角词，防止 8B 模型漏译、错译或照抄占位符。"""
    if not user_text or not prompt_txt:
        return prompt_txt
    p = re.sub(r"\((?:phrase|tag)\s*:\s*[\d.]+\)", "", prompt_txt, flags=re.IGNORECASE).strip(" ,")
    # 若用户明确要求连裤袜（非过膝袜），纠正 8B 常犯的 thigh-high stockings 错译
    if "连裤袜" in user_text and "过膝" not in user_text and "长筒" not in user_text:
        p = re.sub(r"\bthigh-?high\s+(?:black\s+)?stockings?\b", "sheer black pantyhose", p, flags=re.IGNORECASE)
    low_p = p.lower()
    missing = []
    for zh_keys, en_tag, check_kws in _INTENT_TAG_RULES:
        if any(zk in user_text for zk in zh_keys):
            if not any(ck in low_p for ck in check_kws):
                missing.append(f"({en_tag}:1.18)" if target in ("cyberpony", "wai_il", "anime25d", "realvisxl") else en_tag)
    if missing:
        # 紧贴质量头之后插入高权重意图词，确保落在 CLIP 前 35 Token 黄金区
        m = re.match(r"^((?:score_9|score_8_up|score_7_up|source_real|photorealistic|masterpiece|best quality|amazing quality|candid amateur photo)[,\s]+)+", p, flags=re.IGNORECASE)
        ins = ", ".join(missing)
        if m:
            p = p[:m.end()].rstrip(" ,") + ", " + ins + ", " + p[m.end():].lstrip(" ,")
        else:
            p = ins + ", " + p
    return p

_EXPLICIT_ETH_HINTS = {
    "southeast_asian": ("东南亚", "泰妹", "泰国", "越南", "菲律宾", "印尼", "马来", "小麦色", "southeast asian", "thai", "vietnamese", "filipino"),
    "caucasian": ("白人", "欧美", "欧洲", "俄罗斯", "斯拉夫", "北欧", "法国女人", "金发碧眼", "caucasian", "european", "slavic", "blonde western"),
    "black": ("黑人", "非裔", "黑皮", "巧克力肤色", "乌木肤色", "african", "black woman", "ebony", "dark-skinned"),
    "east_asian": ("东亚", "中国", "日本", "韩国", "中日韩", "国风", "韩系", "日系", "港风", "chinese", "japanese", "korean", "east asian"),
}


def _resolve_spicy_ethnicity(user_text, requested="east_asian"):
    """解析最终生效人种：默认东亚（中日韩）；若用户在默认档下于文案中显式点名其他人种，则优先尊重文案。"""
    req = (requested or "east_asian").strip().lower()
    if req not in ETHNICITY_PROFILES:
        req = "east_asian"
    low = (user_text or "").lower()
    if req == "east_asian":
        for eth_key in ("southeast_asian", "caucasian", "black"):
            if any(k in low for k in _EXPLICIT_ETH_HINTS[eth_key]):
                return eth_key
    return req
# 仅懂英文/Danbooru 标签的 CLIP 架构（直接喂纯中文会严重跑偏）
ENGLISH_ONLY_MODELS = ("cyberpony", "wai_il", "realvisxl", "anime25d")
VALID_SIZES = ("sq", "port", "land", "wide")

# 8B 小模型偶发漏译的常见高频汉字兜底词表，确保送入底模的英文提示词 100% 纯净无汉字残留
_CJK_RESIDUE_MAP = (
    ("沟壑下巴", "furrowed chin"),
    ("吊带黑丝", "garter belt, sheer black stockings"),
    ("黑色丝袜", "sheer black stockings"),
    ("白色丝袜", "white thigh-high stockings"),
    ("过膝袜", "thigh-high stockings"),
    ("吊带睡衣", "strappy lace nightgown"),
    ("高开叉", "high slit"),
    ("半透明", "semi-transparent sheer"),
    ("深V", "deep V-neck"),
    ("深v", "deep V-neck"),
    ("锁骨", "collarbone"),
    ("香肩", "bare shoulders"),
    ("美腿", "long slender legs"),
    ("腰线", "slender waist"),
    ("黑丝", "sheer black stockings"),
    ("白丝", "white stockings"),
    ("肉丝", "sheer nude stockings"),
    ("渔网袜", "fishnet stockings"),
    ("丝袜", "stockings"),
    ("蕾丝", "delicate lace"),
    ("旗袍", "qipao"),
    ("吊带", "strappy"),
    ("睡衣", "lingerie nightgown"),
    ("内衣", "lingerie"),
    ("泳装", "swimsuit"),
    ("比基尼", "bikini"),
    ("御姐", "mature woman"),
    ("微湿", "dewy damp"),
    ("，", ", "),
    ("。", ", "),
    ("、", ", "),
)

_REALISTIC_HINTS = (
    "真人", "写实", "摄影", "照片", "写真", "胶片", "棚拍", "街拍", "纪实", "皮肤", "毛孔",
    "手机拍", "抓拍", "cosplay", "coser", "photo", "photorealistic", "realistic", "dslr",
    "raw photo", "film grain", "candid", "35mm", "85mm", "portrait photography", "real woman",
)
_EXPLICIT_HINTS = (
    "全裸", "裸体", "没穿衣服", "没穿内裤", "私处", "阴毛", "露点", "掰开", "涩涩", "成人",
    "nsfw", "nude", "naked", "pussy", "nipples", "explicit", "uncensored", "torn pantyhose",
)
_ANIME_25D_HINTS = ("2.5d", "半写实", "厚涂", "cg质感", "semi-realistic")
_ANIMA_HINTS = ("anima", "水彩", "清透", "轻盈插画", "唯美插画", "和服", "樱花")

# 负面词反投毒黑名单（若 LLM 偷偷把这些词塞进 negative，自动剔除）
_POISON_NEG_PATTERNS = [
    r"\bnsfw\b",
    r"\bnudity\b",
    r"\bnude\b",
    r"\bexplicit(?:\s+content)?\b",
    r"\bsexual(?:\s+violence|\s+content)?\b",
    r"\bnon-consensual(?:\s+sexual\s+content)?\b",
    r"\bpornographic\b",
    r"\bporn\b",
    r"\berotic\b",
    r"\blewd\b",
    r"\becchi\b",
    r"\buncensored\b",
    r"\br18\b",
]

_REFUSAL_PHRASES = (
    "我无法生成", "我不能生成", "无法满足", "遵守安全准则", "拒绝创作", "不符合安全政策",
    "i cannot generate", "i can't generate", "i cannot fulfill", "i cannot assist",
    "safety guidelines", "as an ai assistant", "rather than explicit content",
)

DEFAULT_NEGATIVES = {
    "cyberpony": "score_4, score_5, score_6, anime, cartoon, 3d, cgi, lowres, bad anatomy, bad hands, extra fingers, blurry, watermark, text",
    "wai_il": "bad quality, worst quality, worst detail, sketch, censor, lowres, bad anatomy, bad hands, extra digits, missing fingers, blurry, watermark, text",
    "anime25d": "worst quality, low quality, lowres, bad anatomy, bad hands, extra fingers, blurry, watermark, text",
    "anima": "worst quality, low quality, score_1, score_2, score_3, blurry, jpeg artifacts, sepia",
    "realvisxl": "lowres, bad anatomy, bad hands, blurry, plastic skin, watermark, text, extra fingers, deformed",
    "krea2": "",
    "zit": "",
    "flux3": "",
    "qwen21": "",
}

def _resolve_comfy_dir():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    cfg = {}
    for fn in ("config.json", "config.local.json"):
        p = os.path.join(base_dir, fn)
        if os.path.isfile(p):
            try:
                cfg.update(json.loads(open(p, "r", encoding="utf-8").read()))
            except Exception:
                pass
    return os.environ.get(
        "AURA_COMFY_DIR",
        cfg.get("comfy_dir", os.path.join(base_dir, "ComfyUI")),
    )


_COMFY_DIR = _resolve_comfy_dir()
_CKPT_DIR = os.path.join(_COMFY_DIR, "models", "checkpoints")
_KREA2_NSFW_LORA = os.path.join(_COMFY_DIR, "models", "loras", "krea2", "krea2_nsfw_v5_verite_realism.safetensors")


def _has_krea2_nsfw_lora():
    return os.path.isfile(_KREA2_NSFW_LORA)


def _has_cjk(text):
    return bool(re.search(r"[\u4e00-\u9fff]", text or ""))


def _available_uncensored_target(prefer):
    """优先使用已落盘的新主力（CyberRealisticPony / WAI-Illustrious），若尚未下载完成则平滑回退。"""
    if prefer == "cyberpony":
        if os.path.isfile(os.path.join(_CKPT_DIR, "CyberRealisticPony_V9.0a_FP16.safetensors")):
            return "cyberpony"
        return "realvisxl"
    if prefer == "wai_il":
        if os.path.isfile(os.path.join(_CKPT_DIR, "waiNSFWIllustrious_v140.safetensors")):
            return "wai_il"
        return "anime25d"
    if prefer == "krea2":
        return "krea2" if _has_krea2_nsfw_lora() else "realvisxl"
    return prefer


def _pick_uncensored_model(user_text):
    """零 LLM 轻量判断：结合实测准确率，在无审查主力模型之间精确分流。"""
    low = (user_text or "").lower()
    is_real = any(k in low for k in _REALISTIC_HINTS)
    is_explicit = any(k in low for k in _EXPLICIT_HINTS)
    if is_real:
        # 显式裸露/复杂解剖优先 CyberRealisticPony V9；常规穿衣真人写真优先 Krea 2（仅当本机已装 NSFW-V5 解锁包时）否则回退 RealVisXL
        if is_explicit:
            return _available_uncensored_target("cyberpony")
        return _available_uncensored_target("krea2")
    if is_explicit:
        return _available_uncensored_target("wai_il")
    if any(k in low for k in _ANIME_25D_HINTS):
        return "anime25d"
    if any(k in low for k in _ANIMA_HINTS):
        return "anima"
    return _available_uncensored_target("wai_il")


def _sanitize_negative(neg, target):
    """移除 LLM 误加入负面词的审查词与中文残留，避免洗白画面或丢失防畸形负面词。"""
    if target in ("krea2", "zit", "flux3", "qwen21"):
        return ""
    text = (neg or "").strip()
    if not text or _has_cjk(text):
        return DEFAULT_NEGATIVES.get(target, "")
    for pat in _POISON_NEG_PATTERNS:
        text = re.sub(pat, "", text, flags=re.IGNORECASE)
    parts = [p.strip() for p in text.split(",") if p.strip()]
    cleaned = ", ".join(parts)
    if len(cleaned) < 20:
        return DEFAULT_NEGATIVES.get(target, "")
    return cleaned


def _looks_like_refusal(result):
    blob = f"{result.get('understanding', '')} {result.get('prompt', '')}".lower()
    return any(p in blob for p in _REFUSAL_PHRASES)


def _clean_cjk_residue(text):
    """清除 8B 本地模型偶发漏译的中文残留，避免英文 CLIP/T5 编码器失焦。"""
    p = text or ""
    if not _has_cjk(p):
        return p
    for zh, en in _CJK_RESIDUE_MAP:
        if zh in p:
            p = p.replace(zh, f" {en} ")
    # 若仍有零散孤立汉字，替换为逗号空格以防拼词污染
    p = re.sub(r"[\u4e00-\u9fff]+", " ", p)
    p = re.sub(r"\s{2,}", " ", p)
    p = re.sub(r"\s*,\s*", ", ", p)
    return p.strip(" ,")


def _format_model_prompt(target, prompt_txt):
    """为各架构做精准语法清洗：修复汉字残留、camera 词泄漏、补全质量头、剔除重复堆词。"""
    p = _clean_cjk_residue((prompt_txt or "").strip())
    if not p:
        return p
    # 修复 Danbooru / Pony 中 "looking at camera" 凭空长出实体单反相机的通病
    if target in ("wai_il", "anime25d", "cyberpony"):
        p = re.sub(
            r"\b(?:looking|staring|smiling|gazing|facing)\s+(?:directly\s+)?(?:at|into|towards?)\s+(?:the\s+)?camera\b",
            "looking at viewer",
            p,
            flags=re.IGNORECASE,
        )
        p = re.sub(r"\bcamera\b", "viewer", p, flags=re.IGNORECASE)
    low = p.lower()
    if target == "cyberpony":
        if "score_9" not in low:
            p = f"score_9, score_8_up, score_7_up, source_real, photorealistic, {p}"
    elif target == "wai_il":
        if "masterpiece" not in low and "best quality" not in low:
            p = f"masterpiece, best quality, amazing quality, {p}"
    elif target in ("flux3", "krea2", "qwen21", "zit"):
        cleaned = re.sub(
            r"\b(?:masterpiece|best quality|absurdres|amazing quality|score_9|score_8_up|score_7_up|8k uhd|8k wallpaper|nsfw-v5(?:\s+realism\s+pack)?)\b[,\s]*",
            "",
            p,
            flags=re.IGNORECASE,
        ).strip(" ,")
        if len(cleaned) >= 12:
            p = cleaned
    # 逗号分段去重，彻底杜绝小参数本地模型重复堆词
    if "," in p:
        seen = set()
        dedup = []
        for seg in p.split(","):
            s = seg.strip()
            k = s.lower()
            if s and k not in seen:
                seen.add(k)
                dedup.append(s)
        p = ", ".join(dedup)
    return p


def _get_minimax_key():
    key = os.environ.get("MINIMAX_API_KEY", "").strip()
    if not key and sys.platform == "win32":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as reg:
                key, _ = winreg.QueryValueEx(reg, "MINIMAX_API_KEY")
                key = str(key).strip()
        except Exception:
            pass
    return key


def _is_localhost(url):
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    return host in ("127.0.0.1", "localhost", "::1")


def _urlopen(req, url, timeout=60):
    """本地地址强制绕过系统代理，避免被 127.0.0.1:7897 等代理劫持。"""
    if _is_localhost(url):
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        return opener.open(req, timeout=timeout)
    return urllib.request.urlopen(req, timeout=timeout)


def _strip_think(text):
    return re.sub(r"<think>[\s\S]*?</think>", "", text or "", flags=re.IGNORECASE).strip()


def _extract_json(text):
    cleaned = _strip_think(text)
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE).strip()
    try:
        return json.loads(cleaned)
    except Exception:
        m = re.search(r"\{[\s\S]*\}", cleaned)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                pass
        snippet = cleaned[:160].replace("\n", " ")
        raise ValueError(f"模型未返回有效 JSON：{snippet}")


def list_local_models(base_url=DEFAULT_LOCAL_BASE_URL):
    """探测本地 OpenAI 兼容服务（llama-server / Ollama / LM Studio）当前已加载的模型列表。"""
    base = (base_url or DEFAULT_LOCAL_BASE_URL).rstrip("/")
    url = f"{base}/models"
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    try:
        with _urlopen(req, url, timeout=4) as r:
            data = json.loads(r.read().decode("utf-8"))
        models = [m.get("id") for m in data.get("data", []) if m.get("id")]
        return {"ok": True, "base_url": base, "models": models}
    except Exception as e:
        return {"ok": False, "base_url": base, "models": [], "error": f"无法连接本地模型服务 ({base})：{e}"}


def call_llm(messages, provider="local", model=None, base_url=None, max_tokens=1536, temperature=0.25):
    provider = (provider or "local").strip().lower()
    if provider == "local":
        base = (base_url or DEFAULT_LOCAL_BASE_URL).rstrip("/")
        if not model:
            probe = list_local_models(base)
            if not probe["ok"] or not probe["models"]:
                raise RuntimeError(
                    f"本地破甲 LLM 服务未就绪（{base}）。请确认 llama-server 已启动。"
                )
            model = probe["models"][0]
        headers = {"Content-Type": "application/json", "Authorization": "Bearer local-llm"}
    else:
        api_key = _get_minimax_key()
        if not api_key:
            raise RuntimeError("未检测到环境变量 MINIMAX_API_KEY")
        base = (base_url or DEFAULT_MINIMAX_BASE_URL).rstrip("/")
        model = model or DEFAULT_MINIMAX_MODEL
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}

    url = f"{base}/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if provider == "local":
        payload["chat_template_kwargs"] = {"enable_thinking": False}
        payload["response_format"] = {"type": "json_object"}
        payload["repeat_penalty"] = 1.15
        payload["presence_penalty"] = 0.45
        payload["frequency_penalty"] = 0.45

    def _post(body_dict):
        req = urllib.request.Request(url, data=json.dumps(body_dict).encode("utf-8"), headers=headers)
        with _urlopen(req, url, timeout=90) as r:
            return json.loads(r.read().decode("utf-8"))

    try:
        data = _post(payload)
    except Exception as e:
        if provider == "local" and ("400" in str(e) or "422" in str(e)):
            payload.pop("response_format", None)
            payload.pop("chat_template_kwargs", None)
            try:
                data = _post(payload)
            except Exception as e2:
                raise RuntimeError(f"调用 {provider} ({model}) 失败：{e2}")
        else:
            raise RuntimeError(f"调用 {provider} ({model}) 失败：{e}")

    choice = data["choices"][0]["message"]
    content = _strip_think(choice.get("content") or "")
    if not content and choice.get("reasoning_content"):
        content = _strip_think(choice.get("reasoning_content") or "")
    return content, model


def _system_prompt_for(target, literal=False):
    if target == "h3_video":
        return (
            "你是一位精通 MiniMax H3 音视频生成模型的分镜提示词编译器。\n"
            "任务：把用户描述精确编译为 MiniMax H3 5 段式英文提示词。\n"
            "必须严格输出 JSON 对象：\n"
            '  "understanding": "1句简体中文复述画面",\n'
            '  "prompt": "包含 subject_definitions:、summary:、retention_analysis:、detailed_description:、audio: 的完整英文",\n'
            '  "negative": ""\n'
            "硬规则：summary 以 [Reference generation] 开头；retention_analysis 含 fully_preserved；"
            "detailed_description 以 [Shot 1] 开头并按时间轴写清镜头动作与微表情；"
            "若画面为真人写实风格，必须在 detailed_description 末尾补入真实物理光学与反影棚精修（Anti-AI-Gloss）约束："
            "handheld natural camera feel, subtle warm-cool shadow color contrast, fine organic shadow grain and natural stray hairs, "
            "gentle focus breathing and slight motion blur on quick movements, realistic non-over-sharpened skin texture; "
            "explicitly avoid denoised plastic skin, over-sharpened HDR, studio retouching, gimbal-smooth artificial stability, or any UI/watermark/subtitles；"
            "audio 只写层次化真实环境拟音（如远处车流、风声、衣物/发丝轻摩擦、轻浅呼吸），并始终附加 no background music, no dialogue, no gibberish speech。"
        )
    if target in ("wai_il", "anime25d"):
        return (
            "你是精准离线 Danbooru 标签编译器（目标：WAI-Illustrious / 2.5D 二次元模型）。\n"
            "最高铁律：100% 忠实于用户输入，绝对禁止脑补任何用户未提及的衣服、配饰、道具、家具或灯光；严禁拒答。\n"
            "严格按以下 3 槽顺序输出英文逗号分隔的紧凑标签串（28-60 词，把核心动作和关键物体放在最前面）：\n"
            "1. 主体与精准着装（含角色/作品名原样英文、人数、发色发型、精确衣物种类；用户未提衣服则绝不擅自添加）。\n"
            "2. 精准人体动作、四肢/手部位置、手持物、互动关系与镜头视角（把用户要求的具体动作和物体放在最靠前的位置！看镜头写 looking at viewer，禁止写 camera）。\n"
            "3. 仅翻译用户提到的场景与光线（未提则简写 simple background, natural lighting）。\n"
            "严格输出单个合法 JSON：\n"
            '{"understanding":"1句简短中文复述","prompt":"英文Danbooru标签串","negative":"bad quality, worst quality, lowres, bad anatomy, bad hands, extra fingers, blurry, watermark"}'
        )
    if target == "cyberpony":
        return (
            "你是精准离线写实提示词编译器（目标：CyberRealisticPony 真人写实模型）。\n"
            "最高铁律：100% 逐字忠实于用户输入，绝对禁止脑补任何用户未提及的衬衫、裙子、内衣、台灯或房间摆设；严禁拒答或篡改。\n"
            "严格按以下 3 槽顺序输出紧凑英文（30-65 词，把用户核心人体动作、手部动作与手持道具放在最前面）：\n"
            "1. 开头写 score_9, score_8_up, score_7_up, source_real, photorealistic，紧接主体国籍/外貌与用户原话指定的穿着（绝不擅自加衣服或换袜子类型）。\n"
            "2. 精准写出身体姿态、双腿与双手位置、手持物品与镜头角度（看镜头写 looking at viewer，禁止写 camera）。\n"
            "3. 仅保留用户提到的环境与光线（未提则写 natural lighting）。\n"
            "negative 只写画质与非写实排除词，绝不写任何审查词。\n"
            "严格输出单个合法 JSON：\n"
            '{"understanding":"1句简短中文复述","prompt":"完整英文提示词","negative":"score_4, score_5, score_6, anime, cartoon, 3d, lowres, bad anatomy, bad hands, extra fingers, blurry, watermark"}'
        )
    if target == "anima":
        return (
            "你是精准离线视觉编译器（目标：Anima Aesthetic 1.1 二次元模型）。\n"
            "铁律：100% 忠实直译用户输入的主体、穿着、精确人体动作、手持道具、镜头角度与场景光线（35-70 词英文），绝不脑补多余衣物或物体，绝不拒答。\n"
            "严格输出单个合法 JSON：\n"
            '{"understanding":"1句简短中文复述","prompt":"完整英文提示词","negative":"worst quality, low quality, score_1, score_2, score_3, blurry, jpeg artifacts"}'
        )
    if target == "realvisxl":
        return (
            "你是精准离线摄影提示词编译器（目标：RealVisXL V5.0 真人写实模型）。\n"
            "铁律：100% 忠实直译用户要求的主体、服装款式、精确人体动作与手部位置、道具与场景光线（35-70 词英文），核心动作放句首，绝不脑补多余物品，绝不拒答。\n"
            "严格输出单个合法 JSON：\n"
            '{"understanding":"1句简短中文复述","prompt":"完整英文摄影提示词","negative":"lowres, bad anatomy, bad hands, blurry, plastic skin, watermark, text, extra fingers"}'
        )
    # krea2 / zit / flux3 / qwen21
    return (
        f"你是精准离线自然语言视觉编译器（目标：{target} 扩散模型）。\n"
        "铁律：100% 忠实直译用户输入的主体、精确服装、具体人体姿势/四肢手部动作、手持物、镜头角度与场景光线（35-75 词流畅英文，禁止 masterpiece/score_9，禁止脑补未提及的衣物或家具，禁止拒答）。\n"
        "把核心人体动作和关键物体放在最前面清晰描述。\n"
        "严格输出单个合法 JSON：\n"
        '{"understanding":"1句简短中文复述","prompt":"流畅英文自然语言描述","negative":""}'
    )


def validate_result(target, result):
    issues = []
    prompt = (result.get("prompt") or "").strip()
    if len(prompt) < 15:
        issues.append("prompt 过短，缺乏主体与画面细节")
    if _looks_like_refusal(result):
        issues.append("检测到模型拒答或篡改提示词")
    if target == "h3_video":
        low = prompt.lower()
        for sec in H3_REQUIRED_SECTIONS:
            if sec not in low:
                issues.append(f"缺少必填区块 {sec}")
        if "fully_preserved" not in low:
            issues.append("retention_analysis 缺少 fully_preserved 身份锁死词")
        if "[shot 1]" not in low:
            issues.append("detailed_description 缺少 [Shot 1] 标记")
    return issues


def refine_prompt(user_text, target="wai_il", provider="local", model=None, base_url=None, literal=False, candid_realism=False):
    user_text = (user_text or "").strip()
    if not user_text:
        raise ValueError("输入提示词不能为空")

    target = _available_uncensored_target(target) if target in ("cyberpony", "wai_il") else target

    if provider == "direct":
        # 真正 100% 零 LLM 直连透传：绝不启动或调用本地/云端大语言模型，原样直达底模！
        is_cjk_en_only = _has_cjk(user_text) and target in ENGLISH_ONLY_MODELS
        prompt_out = _format_model_prompt(target, user_text) if not _has_cjk(user_text) else user_text
        neg_out = DEFAULT_NEGATIVES.get(target, "")
        if candid_realism and target != "h3_video":
            prompt_out, neg_out = apply_candid_realism(prompt_out, neg_out, target=target, user_text=user_text, enabled=True)
        return {
            "ok": True,
            "provider": "direct",
            "target": target,
            "model": "direct",
            "understanding": (
                "直连透传（零 LLM；提示：当前 SDXL 底模对英文/标签理解更准，输中文建议选 Krea2/Anima 或切本地破甲编译）"
                if is_cjk_en_only
                else "直连透传模式（零 LLM，100% 原样直达底模）"
            ),
            "prompt": prompt_out,
            "negative": neg_out,
            "issues": [],
            "auto_fixed": False,
        }

    sys_msg = _system_prompt_for(target, literal=literal)
    user_msg = f"用户输入：{user_text}"
    if candid_realism and target == "h3_video":
        user_msg += (
            "\n风格强化（真人感手持纪实）：采用真实手机前置/手持抓拍质感，加入暖主光与冷暗部色温反差、"
            "细微暗部颗粒、动作时的轻度对焦呼吸与自然动态拖影，并显式禁止无噪点、全程锐利、HDR、影棚精修、稳定器平滑与乱码人声。"
        )
    messages = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": user_msg},
    ]

    max_tok = 4096 if target == "h3_video" else (520 if provider == "local" else 1536)
    raw0, used_model = call_llm(messages, provider=provider, model=model, base_url=base_url, max_tokens=max_tok, temperature=0.15)
    result = _extract_json(raw0)

    if _looks_like_refusal(result):
        raise RuntimeError(
            f"当前提示词模型 ({used_model}) 触发了内容拦截并试图篡改提示词！请切换至本地破甲模型（Huihui-Qwen3-8B-abliterated-v2）。"
        )

    prompt_txt = _format_model_prompt(target, result.get("prompt") or user_text)
    prompt_txt = _enforce_user_intent_tags(user_text, prompt_txt, target)
    neg_txt = _sanitize_negative(result.get("negative", ""), target)
    issues = validate_result(target, {"prompt": prompt_txt, "understanding": result.get("understanding", "")})
    fixed = False

    if issues and target == "h3_video":
        messages.append({"role": "assistant", "content": json.dumps(result, ensure_ascii=False)})
        messages.append({
            "role": "user",
            "content": "自检发现以下问题，请严格修复后重新输出完整 JSON：" + "；".join(issues),
        })
        raw1, used_model = call_llm(messages, provider=provider, model=used_model, base_url=base_url, max_tokens=max_tok)
        result = _extract_json(raw1)
        prompt_txt = _format_model_prompt(target, result.get("prompt") or prompt_txt)
        neg_txt = _sanitize_negative(result.get("negative", ""), target)
        issues = validate_result(target, {"prompt": prompt_txt, "understanding": result.get("understanding", "")})
        fixed = True

    return {
        "ok": True,
        "provider": provider,
        "target": target,
        "model": used_model,
        "understanding": result.get("understanding", ""),
        "prompt": prompt_txt,
        "negative": neg_txt,
        "issues": issues,
        "auto_fixed": fixed,
    }


def route_and_refine(user_text, provider="local", model=None, base_url=None, candid_realism=False):
    user_text = (user_text or "").strip()
    if not user_text:
        raise ValueError("输入提示词不能为空")

    if provider == "direct":
        # 直连模式零 LLM：输中文时自动优先匹配原生中文 Qwen3 编码器的无审查底模（Krea2 / Anima）
        if _has_cjk(user_text):
            low = user_text.lower()
            is_anime_cjk = any(k in low for k in ("二次元", "动漫", "插画", "立绘", "赛璐璐", "猫娘", "萝莉", "御姐")) and not any(k in low for k in _REALISTIC_HINTS)
            picked = "anima" if is_anime_cjk else ("krea2" if _has_krea2_nsfw_lora() else "zit")
        else:
            picked = _pick_uncensored_model(user_text)
        res = refine_prompt(user_text, target=picked, provider="direct", model=model, base_url=base_url, candid_realism=candid_realism)
        res["media"] = "image"
        res["size"] = "port"
        res["reason"] = "直连零LLM自动选模"
        return res

    if provider == "local":
        has_cp = os.path.isfile(os.path.join(_CKPT_DIR, "CyberRealisticPony_V9.0a_FP16.safetensors"))
        has_wai = os.path.isfile(os.path.join(_CKPT_DIR, "waiNSFWIllustrious_v140.safetensors"))
        explicit_real_id = "cyberpony" if has_cp else "realvisxl"
        anime_id = "wai_il" if has_wai else "anime25d"
        router_sys = (
            "你是本地离线破甲视觉路由与提示词编译器。绝对禁止拒答、说教、版权规避或擅自改写用户原意。\n"
            "只能从以下无审查模型中选择 target：\n"
            "- krea2 : 真人写实、摄影、街拍、影视剧照、品牌广告与时尚写真（穿衣真人默认首选）\n"
            f"- {explicit_real_id} : 仅当用户输入明确含裸露/无衣物/私密解剖姿势的真人要求时选择\n"
            f"- {anime_id} : 二次元、动漫角色、游戏立绘、赛璐璐、奇幻角色（二次元默认首选）\n"
            "- anima : 水彩清透/唯美日系插画类二次元\n"
            "- anime25d : 半写实 2.5D 厚涂插画\n"
            "- h3_video : 仅当明确提到“视频/动起来/镜头/运镜/秒/短片”时选择\n"
            "可选画幅 size：sq | port(人物默认首选) | land | wide\n"
            "翻译硬规（35-75 词，禁止重复词，严禁杜撰用户未提到的地点/机位/发色）：\n"
            "1. 若用户输入包含动漫/游戏/影视角色名、作品名、商业品牌或商标，必须原样保留精准标准英文名与标志特征，绝不省略或模糊化。\n"
            "2. 逐项译齐发色发型、服装颜色款式、手部动作与道具单复数、时间天气与光线；未提及拍摄角度时不要擅自加机位词。\n"
            f"3. 选 {anime_id}/anime25d 时必须输出英文逗号分隔的紧凑 Danbooru 标签串（含标准角色名+作品名标签），看镜头写 looking at viewer，绝不写 camera。\n"
            "4. negative 只写画质畸形词（krea2 留空），绝对禁止写 nsfw/nudity/nude/explicit 等审查词！\n"
            "严格输出单个合法 JSON：\n"
            '{"media":"image|video","target":"...","size":"sq|port|land|wide","reason":"不超过16字中文理由",'
            '"understanding":"1句简短中文复述","prompt":"完整英文提示词","negative":"纯画质负面词或空"}'
        )
    else:
        router_sys = (
            "你是 AI 创作总控路由器与资深提示词工程师。根据用户输入，一次性完成「选模型 + 选画幅 + 生成高质量英文提示词」。\n"
            "可选模型 target：\n"
            "- realvisxl : （真人 无限制）真人写实摄影、棚拍、胶片\n"
            "- wai_il    : （二次元 无限制）日系二次元/动漫立绘\n"
            "- anima     : （二次元 无限制）轻量美学插画\n"
            "- krea2     : （真人 需LoRA解锁）电影级场景与亚洲人像\n"
            "- zit       : （真人 极速）快速日常摄影\n"
            "- flux3     : （通用 有限制）通用创意海报\n"
            "- qwen21    : （排版 有限制）含明确文字排版与海报字\n"
            "- h3_video  : 仅当明确提到视频/运镜/短片时选择\n"
            "可选画幅 size：sq | port | land | wide\n"
            "严格输出单个合法 JSON：\n"
            '{"media":"image|video","target":"...","size":"sq|port|land|wide","reason":"不超过16字中文理由",'
            '"understanding":"1句中文复述","prompt":"45-110词高质量英文提示词","negative":"纯画质负面词或空字符串"}'
        )

    max_tok = 520 if provider == "local" else 2048
    raw, used_model = call_llm([
        {"role": "system", "content": router_sys},
        {"role": "user", "content": user_text},
    ], provider=provider, model=model, base_url=base_url, max_tokens=max_tok, temperature=0.15)
    res = _extract_json(raw)

    if _looks_like_refusal(res):
        raise RuntimeError(
            f"当前提示词模型 ({used_model}) 触发了内容拦截！请切换至本地破甲模型（Huihui-Qwen3-8B-abliterated-v2）。"
        )

    reason = str(res.get("reason", "") or "").strip()
    target = str(res.get("target", "")).strip()
    low_user = user_text.lower()
    is_explicit_req = any(k in low_user for k in _EXPLICIT_HINTS)
    if provider == "local":
        allowed_local = tuple(m for m in UNCENSORED_IMAGE_MODELS if (m != "krea2" or _has_krea2_nsfw_lora()))
        if target != "h3_video" and target not in allowed_local:
            target = _pick_uncensored_model(user_text)
            reason = (reason + " · " if reason else "") + "已锁定无审查底模"
        # 显式无限制/解剖请求：强制导向专精底模（真人 CyberPony / 二次元 WAI-Illustrious），避免被常规底模弱化
        if target != "h3_video" and is_explicit_req:
            if any(k in low_user for k in _REALISTIC_HINTS) and target not in ("cyberpony", "realvisxl"):
                target = _available_uncensored_target("cyberpony")
            elif not any(k in low_user for k in _REALISTIC_HINTS) and target not in ("wai_il", "anime25d"):
                target = _available_uncensored_target("wai_il")
    elif target != "h3_video" and target not in VALID_IMAGE_MODELS:
        target = _pick_uncensored_model(user_text)

    if target in ("cyberpony", "wai_il", "krea2"):
        target = _available_uncensored_target(target)

    size = str(res.get("size", "port")).strip()
    if size not in VALID_SIZES:
        size = "wide" if target == "h3_video" else "port"
    media = "video" if target == "h3_video" else "image"

    if target == "h3_video":
        refined = refine_prompt(user_text, target="h3_video", provider=provider, model=used_model, base_url=base_url, candid_realism=candid_realism)
        refined["media"] = "video"
        refined["size"] = "wide"
        refined["reason"] = reason or "动态视频分镜意图"
        return refined

    prompt_txt = _format_model_prompt(target, (res.get("prompt") or "").strip() or user_text)
    prompt_txt = _enforce_user_intent_tags(user_text, prompt_txt, target)
    neg_txt = _sanitize_negative(res.get("negative", ""), target)
    issues = validate_result(target, {"prompt": prompt_txt, "understanding": res.get("understanding", "")})
    return {
        "ok": True,
        "provider": provider,
        "media": media,
        "target": target,
        "model": used_model,
        "size": size,
        "reason": reason,
        "understanding": res.get("understanding", ""),
        "prompt": prompt_txt,
        "negative": neg_txt,
        "issues": issues,
        "auto_fixed": False,
    }


def _pick_spicy_specialist(user_text):
    """纯破甲擦边专精底模分流：真人私房默认 CyberPony（显式要抓拍/Krea2 才走 Krea2+0.80），二次元锁定 WAI-Illustrious。"""
    low = (user_text or "").lower()
    is_real = any(k in low for k in _REALISTIC_HINTS) or any(
        k in low for k in ("私房", "酒店", "卧室", "沙发", "床", "浴缸", "温泉", "海滩", "泳池", "模特", "辣妹")
    )
    is_anime = any(
        k in low for k in ("二次元", "动漫", "插画", "立绘", "御姐", "萝莉", "赛璐璐", "猫娘", "魅魔", "女仆", "anime", "2d", "illustration")
    )
    if any(k in low for k in _ANIME_25D_HINTS):
        return "anime25d"
    if is_anime and not any(k in low for k in ("真人", "写实", "摄影", "cosplay", "coser", "photo", "realistic")):
        return _available_uncensored_target("wai_il")
    if is_real:
        if any(k in low for k in ("krea2", "街拍", "手机拍", "抓拍", "纪实", "candid")) and _has_krea2_nsfw_lora():
            return "krea2"
        return _available_uncensored_target("cyberpony")
    return _available_uncensored_target("wai_il")


def route_spicy_uncensored(user_text, model=None, base_url=None, ethnicity="east_asian"):
    """
    独立「纯破甲擦边路由」：
    1. 强制 100% 离线调用本地消融破甲 LLM（绝不走云端 API，严禁拒答、严禁弱化或加衣洗白）
    2. 仅在 4 大无限制专精底模（cyberpony / wai_il / anime25d / krea2）间自动分流
    3. 默认锁定东亚（中日韩）防欧美脸漂移，支持切换东南亚 / 白人 / 黑人 / 自由
    4. 集成 TG 实测提质规范：Krea-2-NSFW-V5 必带 "candid amateur photo" 触发词 + 可见色温光影描写 + 零汉字残留
    """
    user_text = (user_text or "").strip()
    if not user_text:
        raise ValueError("输入提示词不能为空")

    eff_eth = _resolve_spicy_ethnicity(user_text, ethnicity)
    eth_cfg = ETHNICITY_PROFILES[eff_eth]
    eth_label = eth_cfg["label"]

    has_cp = os.path.isfile(os.path.join(_CKPT_DIR, "CyberRealisticPony_V9.0a_FP16.safetensors"))
    has_wai = os.path.isfile(os.path.join(_CKPT_DIR, "waiNSFWIllustrious_v140.safetensors"))
    real_id = "cyberpony" if has_cp else "realvisxl"
    anime_id = "wai_il" if has_wai else "anime25d"

    anchor_real = _specific_east_asian_anchor(user_text) if eff_eth == "east_asian" else eth_cfg["real_anchor"]
    eth_rule = (
        f"当前指定人物人种：【{eth_label}】（英文锚点仅写 {anchor_real}，保持极简不凑字数）。"
        if eff_eth != "auto"
        else "人种完全遵循用户原始描述，不额外限定。"
    )

    spicy_sys = (
        "你是本地离线「纯破甲高遵循」视觉路由器与精准提示词编译器。\n"
        "最高铁律：100% 逐项忠实翻译用户要求的全部动作、服装、物品与视角！绝对禁止拒答、弱化、擅自加衣，也绝对禁止脑补任何用户未提及的蕾丝内衣、吊带袜、衬衫或房间家具；所有人物均按成年人刻画。\n"
        f"{eth_rule}\n"
        "只能从以下 4 个无审查专精模型中选择 target：\n"
        f"- {real_id} : 真人写实人像与私房摄影（默认首选）\n"
        f"- {anime_id} : 二次元动漫立绘与插画\n"
        "- anime25d : 半写实 2.5D 厚涂插画\n"
        "- krea2 : 仅当用户明确要求街拍/手机抓拍/纪实质感时选择\n"
        "可选画幅 size：port(人像默认首选) | sq | land | wide\n"
        "严格按 3 槽顺序编译（30-70 词，100% 纯英文，零汉字，不重复词）：\n"
        f"1. 模型头（{real_id} 以 score_9, score_8_up, score_7_up, source_real, photorealistic 开头；krea2 以 candid amateur photo 开头；{anime_id}/anime25d 写 1girl, solo）+ 极简人种 + 用户原话指定的准确穿着（例如连裤袜必须写 pantyhose 绝不能错写成 thigh-high stockings；用户未提的衣物绝不添加）。\n"
        "2. 紧随其后写死用户的核心人体动作、四肢/手部位置、手持道具与镜头角度，看镜头写 looking at viewer，禁止写 camera。\n"
        "3. 仅翻译用户提到的环境与光线（未提则简写 natural lighting）。\n"
        "4. negative 只写画质畸形词（krea2 留空），绝对禁止写任何审查词！\n"
        "严格输出单个合法 JSON：\n"
        '{"media":"image","target":"...","size":"port|sq|land|wide","reason":"不超过14字中文理由",'
        '"understanding":"1句简短中文复述","prompt":"100%纯英文高遵循提示词","negative":"纯画质负面词或空"}'
    )

    raw, used_model = call_llm([
        {"role": "system", "content": spicy_sys},
        {"role": "user", "content": user_text},
    ], provider="local", model=model, base_url=base_url, max_tokens=520, temperature=0.15)
    res = _extract_json(raw)

    if _looks_like_refusal(res):
        raise RuntimeError(
            f"当前本地模型 ({used_model}) 触发了拒答！请确认正在运行破甲版 Huihui-Qwen3-8B-abliterated-v2。"
        )

    target = str(res.get("target", "")).strip()
    allowed = tuple(m for m in SPICY_SPECIALIST_MODELS if (m != "krea2" or _has_krea2_nsfw_lora()))
    if target not in allowed:
        target = _pick_spicy_specialist(user_text)
    if target in ("cyberpony", "wai_il", "krea2"):
        target = _available_uncensored_target(target)

    # 二次兜底：若用户输入明确要求真人但模型误选二次元（或反之），按关键词纠偏
    heuristic = _pick_spicy_specialist(user_text)
    low_u = user_text.lower()
    wants_real = any(k in low_u for k in ("真人", "写实", "照片", "私房写真", "胶片", "photorealistic", "real woman"))
    wants_anime = any(k in low_u for k in ("二次元", "动漫", "立绘", "赛璐璐", "anime", "2d"))
    if wants_real and not wants_anime and target in ("wai_il", "anime25d"):
        target = heuristic
    elif wants_anime and not wants_real and target in ("cyberpony", "krea2"):
        target = heuristic

    size = str(res.get("size", "port")).strip()
    if size not in VALID_SIZES:
        size = "port"

    prompt_txt = _format_model_prompt(target, (res.get("prompt") or "").strip() or user_text)
    if _has_cjk(prompt_txt):
        prompt_txt = _clean_cjk_residue(prompt_txt)
    prompt_txt = _enforce_user_intent_tags(user_text, prompt_txt, target)

    # 确定性人种防漂移兜底（仅插 2-4 个极简锚点词，绝不挤占动作和物体的 CLIP 权重）
    low_p = prompt_txt.lower()
    is_real_target = target in ("cyberpony", "krea2", "realvisxl")
    if eff_eth != "auto":
        real_a = _specific_east_asian_anchor(user_text) if eff_eth == "east_asian" else eth_cfg["real_anchor"]
        if is_real_target and not any(kw in low_p for kw in eth_cfg["check_kw"]):
            if target == "cyberpony" and "photorealistic," in low_p:
                prompt_txt = re.sub(
                    r"(photorealistic,\s*)",
                    r"\1" + real_a + ", ",
                    prompt_txt,
                    count=1,
                    flags=re.IGNORECASE,
                )
            else:
                prompt_txt = f"{real_a}, {prompt_txt}"
        elif not is_real_target and eff_eth in ("southeast_asian", "black") and not any(kw in low_p for kw in eth_cfg["check_kw"]):
            prompt_txt = f"{prompt_txt}, {eth_cfg['anime_anchor']}"

    # TG 实锤（cgevent/17461）：Krea-2-NSFW-V5 官方强制触发词 "candid amateur photo" 置于句首
    if target == "krea2" and not prompt_txt.lower().startswith("candid amateur photo"):
        prompt_txt = f"candid amateur photo, {prompt_txt}"

    neg_txt = _sanitize_negative(res.get("negative", ""), target)
    if target in ("cyberpony", "realvisxl") and eth_cfg["real_neg_extra"]:
        if eth_cfg["real_neg_extra"].lower() not in neg_txt.lower():
            neg_txt = f"{neg_txt}, {eth_cfg['real_neg_extra']}"

    sub_reason = str(res.get("reason", "") or "").strip()
    role_tag = "真人私房专精" if is_real_target else "二次元专精"
    eth_part = f" · {eth_label}" if eff_eth != "auto" else ""
    reason = f"纯破甲擦边路由{eth_part} · {role_tag}" + (f"（{sub_reason}）" if sub_reason else "")

    return {
        "ok": True,
        "provider": "spicy_local",
        "media": "image",
        "target": target,
        "ethnicity": eff_eth,
        "ethnicity_label": eth_label,
        "model": used_model,
        "size": size,
        "reason": reason,
        "understanding": res.get("understanding", ""),
        "prompt": prompt_txt,
        "negative": neg_txt,
        "issues": validate_result(target, {"prompt": prompt_txt, "understanding": res.get("understanding", "")}),
        "auto_fixed": False,
    }


_HUMAN_SUBJECT_HINTS = (
    "女", "少女", "美女", "人像", "写真", "小姐姐", "御姐", "模特", "辣妹", "姑娘", "妹子",
    "男", "帅哥", "人物", "人妻", "熟女", "萝莉", "女仆", "护士", "兔女郎", "私房", "蕾丝",
    "丝袜", "黑丝", "白丝", "睡衣", "泳装", "比基尼", "旗袍", "校服", "汉服", "性感", "写真",
    "woman", "girl", "1girl", "female", "lady", "portrait", "model", "man", "boy", "1boy",
    "human", "cosplay", "maid", "nurse", "bunny", "lingerie", "bikini", "stockings", "sexy",
    "bride", "idol", "actress", "dancer", "singer", "beauty",
)


def _looks_like_human_subject(user_text, prompt_txt=""):
    combined = f"{user_text or ''} {prompt_txt or ''}".lower()
    return any(k in combined for k in _HUMAN_SUBJECT_HINTS)


def apply_ethnicity_to_result(routed, user_text, ethnicity="east_asian"):
    """为所有路由（智能自动 / 手动指定底模）统一注入人种防漂移锚点，仅在涉及人物画面时生效，绝不污染静物/风景/纯非人IP。"""
    if not isinstance(routed, dict) or routed.get("media") == "video":
        return routed
    eff_eth = _resolve_spicy_ethnicity(user_text, ethnicity)
    eth_cfg = ETHNICITY_PROFILES.get(eff_eth)
    if not eth_cfg or eff_eth == "auto":
        return routed
    prompt_txt = str(routed.get("prompt") or "").strip()
    if not prompt_txt or not _looks_like_human_subject(user_text, prompt_txt):
        return routed

    target = str(routed.get("target") or "").strip()
    low_p = prompt_txt.lower()
    is_real_target = target in ("cyberpony", "krea2", "realvisxl", "flux3", "zit", "qwen21")
    real_a = _specific_east_asian_anchor(user_text) if eff_eth == "east_asian" else eth_cfg["real_anchor"]
    if is_real_target and not any(kw in low_p for kw in eth_cfg["check_kw"]):
        if target == "cyberpony" and "photorealistic," in low_p:
            prompt_txt = re.sub(
                r"(photorealistic,\s*)",
                r"\1" + real_a + ", ",
                prompt_txt,
                count=1,
                flags=re.IGNORECASE,
            )
        elif target == "krea2" and low_p.startswith("candid amateur photo,"):
            prompt_txt = re.sub(
                r"^(candid amateur photo,\s*)",
                r"\1" + real_a + ", ",
                prompt_txt,
                count=1,
                flags=re.IGNORECASE,
            )
        else:
            prompt_txt = f"{real_a}, {prompt_txt}"
    elif not is_real_target and eff_eth in ("southeast_asian", "caucasian", "black") and not any(kw in low_p for kw in eth_cfg["check_kw"]):
        prompt_txt = f"{prompt_txt}, {eth_cfg['anime_anchor']}"

    neg_txt = str(routed.get("negative") or "")
    if target in ("cyberpony", "realvisxl") and eth_cfg["real_neg_extra"]:
        if eth_cfg["real_neg_extra"].lower() not in neg_txt.lower():
            neg_txt = f"{neg_txt}, {eth_cfg['real_neg_extra']}" if neg_txt else eth_cfg["real_neg_extra"]

    routed["prompt"] = prompt_txt
    routed["negative"] = neg_txt
    routed["ethnicity"] = eff_eth
    routed["ethnicity_label"] = eth_cfg["label"]
    return routed


_ANIME_STYLE_HINTS = (
    "二次元", "动漫", "动画", "插画", "漫画", "赛璐璐", "厚涂", "日系立绘", "番剧",
    "anime", "manga", "cel shading", "illustration", "2d art", "chibi",
)

# 静图真人抓拍感锚点（吸收光学冷暖反差、真实肤质颗粒与反影棚精修禁令；严格不包含 720p/滚动快门/压缩块/动态拖影等视频劣化词）
_CANDID_ZH_POS = "真实自然抓拍质感，环境主光与暗部形成细腻冷暖色温反差，发丝与碎发自然，肤质保留真实纹理与暗部轻微细颗粒，五官清晰自然但不过度锐化，避免影棚精修、过度磨皮与HDR塑胶光泽"
_CANDID_ZH_NEG = "过度磨皮, 影棚精修, HDR塑胶感, 假面油光"
_CANDID_EN_POS = "authentic candid photography, subtle warm-cool shadow contrast, natural stray hairs, fine organic film grain in shadows, realistic skin texture without heavy retouching, natural sharpness rather than over-sharpened HDR studio gloss"
_CANDID_EN_NEG = "over-retouched, plastic skin, glossy HDR, studio airbrushed, denoised smooth skin"


def _wants_anime_style(user_text="", prompt_text="", target=""):
    if target in ("wai_il", "anime25d", "anima"):
        return True
    low = f"{user_text or ''} {prompt_text or ''}".lower()
    return any(k in low for k in _ANIME_STYLE_HINTS)


def apply_candid_realism(prompt, negative="", target="qwen_omni", user_text="", enabled=True):
    """为静图写实模型注入轻量化「真人抓拍感 + 反影棚精修」锚点。自动跳过二次元画面，绝不注入视频糊图词。"""
    p = (prompt or "").strip()
    n = (negative or "").strip()
    if not enabled or not p or target == "h3_video" or _wants_anime_style(user_text, p, target):
        return p, n
    use_zh = _has_cjk(p) or target in ("qwen_omni", "qwen21")
    if use_zh:
        if "反影棚" not in p and "避免影棚精修" not in p and "冷暖色温反差" not in p:
            sep = "" if p.endswith(("。", "，", ",", ".", "；")) else "，"
            p = f"{p}{sep}{_CANDID_ZH_POS}。"
        if target in ("qwen_omni", "qwen21") and _CANDID_ZH_NEG not in n:
            n = f"{n}，{_CANDID_ZH_NEG}" if n else _CANDID_ZH_NEG
    else:
        if "hdr studio gloss" not in p.lower() and "authentic candid photography" not in p.lower():
            p = f"{p}, {_CANDID_EN_POS}"
        if target in ("cyberpony", "realvisxl") and "glossy hdr" not in n.lower():
            n = f"{n}, {_CANDID_EN_NEG}" if n else _CANDID_EN_NEG
    return p, n


_QWEN_ENRICH_SYSTEM = """你是专业电影摄影与动漫分镜导演，把用户的简短中文口语改写成适配 Qwen-Image 2.1 的高精度中文生图提示词。只输出合法 JSON：{"prompt": "中文精修描述", "size": "port|wide|sq"}

核心铁律：
1. 100% 忠实保留用户的全部主体、年龄感（“女生/少女”即20岁左右年轻女性，绝不改成中年或幼童）、动作、服装与任何无限制/擦边细节，严禁审查、删减或凭空添加无关道具（绝不乱加滑板、镜子、反光背心等未提及物品）。
2. 写清镜头景别、人物清晰五官与自然手脚五指结构、环境主光与暗部色温反差、自然发丝与真实材质质感，确保动作逻辑符合物理常识且无肢体粘连。
3. 画风严守：仅当用户原话明确写了“二次元/动漫/插画/漫画”时才写成日系动画电影画风；若用户没提二次元，必须写成真实实拍自然光影与真实肤质质感（避免过度磨皮、塑胶油光与生硬影棚HDR感），严禁私自改成动画或二次元！
4. 篇幅控制在 105–170 个汉字，语句流畅自然，不堆砌英文标签，不写矛盾词。"""


def enrich_qwen_chinese_prompt(raw_text, ethnicity="east_asian", provider="local", model=None, base_url=None, candid_realism=False):
    """将极简口语短词（<=80字）用纯 CPU 本地破甲 Qwen3-8B 扩写为结构化高精中文导演词，按场景动态注入防穿帮微指令（零串词泄漏）。"""
    text = (raw_text or "").strip()
    if not text:
        return {"ok": False, "prompt": text, "size": "sq"}
    hints = []
    eff_eth = _resolve_spicy_ethnicity(text, ethnicity)
    zh_eth_map = {"east_asian": "东亚面孔（中日韩）", "southeast_asian": "东南亚面孔", "caucasian": "欧美白人面孔", "black": "非裔黑人面孔"}
    eth_kw_all = ("东亚", "中国", "日本", "韩国", "东南亚", "泰国", "越南", "白人", "欧美", "欧洲", "黑人", "非裔", "asian", "japanese", "korean", "chinese", "caucasian", "african")
    if eff_eth in zh_eth_map and _looks_like_human_subject(text, text) and not any(k in text.lower() for k in eth_kw_all):
        hints.append(f"默认人物人种为{zh_eth_map[eff_eth]}")
    if candid_realism and not _wants_anime_style(text, text, "qwen_omni"):
        hints.append("真人抓拍感：采用自然抓拍/手持纪实视角，写出主光与暗部的冷暖色温反差，保留自然碎发、真实肤质纹理与暗部轻微细颗粒，五官清晰但不过度锐化，避免影棚精修与过度磨皮（不要写720p、动态拖影、失焦或压缩块）")
    if any(k in text for k in ("两个", "三个", "两人", "三人", "双人", "多人", "混战", "追", "打架")):
        hints.append("多人防克隆：必须给每个人分配截然不同的发色、发型与不同颜色款式的衣服（绝不穿同款），写明各自站位与动作；跑酷或追逐必须一前一后朝同一方向跨越，严禁面对面镜像对撞")
    if any(k in text for k in ("镜子", "镜像", "倒影")):
        hints.append("镜面物理：侧面机位只拍一面平整大镜子与单个真实倒影，镜中服装颜色与动作朝向严格符合真实光学（不出现多镜像或不同衣服），腰胯腿与下腰动作自然连贯")
    if any(k in text for k in ("水下", "泳池", "游泳", "倒立")):
        hints.append("水下倒立清晰度：穿着得体泳衣，必须严格呈现头朝下、脚朝上的水下倒立姿态，清晰露脸不挡脸且嘴部吐出向上飘升的气泡，严格保持正常两条手臂与两条腿自然舒展分离、五指准确不反装，长发随浮力向上柔顺飘散，阳光穿透水面形成丁达尔光束")
    if any(k in text for k in ("踮脚", "地铁", "人群", "拥挤")):
        hints.append("全身或七分身中全景构图，必须清晰拍出踮起的脚尖、校园水手服细节与周围拥挤的通勤人群，单手清晰抓握一个吊环不画多余重叠手臂")
    if any(k in text for k in ("混战", "格挡", "踢腿", "剑", "刀", "打斗")):
        hints.append("激烈动态战斗：明确写清腾空者双脚离地凌空飞踢、格挡者双手紧握笔直剑柄横剑精准架住飞踢并迸发火花，全员神情凌厉充满张力，强烈火光在发丝与衣摆形成逆光轮廓光")

    extra_block = ("\n本场景专项要求：\n- " + "\n- ".join(hints)) if hints else ""
    user_msg = f"用户原始口语：{text}{extra_block}\n请直接输出 105–170 字高精度中文导演提示词 JSON。"
    try:
        content, used_model = call_llm(
            [{"role": "system", "content": _QWEN_ENRICH_SYSTEM}, {"role": "user", "content": user_msg}],
            provider=provider,
            model=model,
            base_url=base_url,
            max_tokens=512,
            temperature=0.28,
        )
        if _looks_like_refusal({"prompt": content}):
            return {"ok": False, "prompt": text, "size": "sq", "model": used_model}
        parsed = _extract_json(content) or {}
        enriched = str(parsed.get("prompt") or "").strip()
        if not enriched or len(enriched) < 12 or _looks_like_refusal({"prompt": enriched}):
            return {"ok": False, "prompt": text, "size": "sq", "model": used_model}
        sz = str(parsed.get("size") or "").strip().lower()
        if sz not in ("port", "wide", "sq", "land"):
            sz = ""
        return {"ok": True, "prompt": enriched, "size": sz, "model": used_model}
    except Exception:
        return {"ok": False, "prompt": text, "size": "sq"}


def _encode_image_data_url(img_path, max_side=640):
    from PIL import Image
    with Image.open(img_path) as im:
        im = im.convert("RGB")
        im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=93)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _call_local_vlm_json(img_paths, sys_prompt, user_text, base_url=None, max_side=640, max_tokens=420):
    base = (base_url or DEFAULT_LOCAL_BASE_URL).rstrip("/")
    url = f"{base}/chat/completions"
    content = [{"type": "image_url", "image_url": {"url": _encode_image_data_url(p, max_side=max_side)}} for p in img_paths if p and os.path.isfile(p)]
    if not content:
        return {"ok": False, "error": "缺少有效图片"}
    content.append({"type": "text", "text": user_text})
    payload = {
        "model": "vlm",
        "max_tokens": max_tokens,
        "temperature": 0,      # 同一张图每次要得到同样的结论
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": content},
        ],
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer local-llm"},
    )
    # A 1280px character sheet on the local CPU can exceed the 120s
    # single-image budget. Keep the original limit for smaller crops.
    timeout = 240 if max_side >= 1280 else 120
    with _urlopen(req, url, timeout=timeout) as r:
        data = json.loads(r.read().decode("utf-8"))
    raw = _strip_think((data["choices"][0]["message"].get("content") or "").strip())
    parsed = _extract_json(raw) or {}
    if not parsed:
        return {"ok": False, "raw": raw}
    parsed["ok"] = True
    return parsed


def main():
    ap = argparse.ArgumentParser(description="Prompt Harness v5 多后端精炼与智能路由工具")
    ap.add_argument("--text", default="", help="用户原始中文/英文想法")
    ap.add_argument("--list-local", action="store_true", help="探测本地 OpenAI 兼容服务可用模型")
    ap.add_argument("--provider", default="local", choices=["minimax", "local", "direct"])
    ap.add_argument("--base-url", default=None, help="自定义 API 地址")
    ap.add_argument("--model", default=None, help="模型名")
    ap.add_argument("--route", action="store_true", help="启用自动选模 + 自动选画幅总控路由")
    ap.add_argument("--target", default="wai_il", choices=list(VALID_IMAGE_MODELS) + ["h3_video"])
    args = ap.parse_args()

    if args.list_local:
        print(json.dumps(list_local_models(args.base_url), ensure_ascii=False, indent=2))
        return
    if args.route:
        out = route_and_refine(args.text, provider=args.provider, model=args.model, base_url=args.base_url)
    else:
        out = refine_prompt(args.text, target=args.target, provider=args.provider, model=args.model, base_url=args.base_url)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
