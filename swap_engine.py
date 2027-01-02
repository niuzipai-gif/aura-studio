# -*- coding: utf-8 -*-
"""双图换角色与视觉质检的核心逻辑。

网页接口和测试脚本共用这里的函数，保证同样的输入得到同样的提示词。
本模块不访问显卡，也不读写全局状态；视觉模型通过参数 vlm(img_paths, system, user, max_side, max_tokens) 传入。
"""
import hashlib
import json
import os
import re
import tempfile
import threading

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageStat

PLAN_VERSION = 24          # 改动读图协议时加一，旧缓存自动失效
# 读图只负责认人和找参考：要换谁、旁边还有谁、哪一格头像最清楚。
# 换整个人时另需一句新服装的描述，否则模型会保留底图的衣服。
# 发型只数辫子和发髻的个数，动作只留一句：描述写长了会有错，还会盖过参考图，造成多人和变发型。
# 换整个人时又不能完全没有动作，否则成图会照抄设定图的站姿。
# 读图提示词里也不要举具体物品的例子，v12 的"如木衣架、白T恤"会被模型当成画面内容抄进成图。
_CACHE_LOCK = threading.Lock()

NEG_ANATOMY = "多余手臂，四条手臂，多余肢体，多指，畸形手，肢体融合"
NEG_SHEET = "设定图排版，多视图分格，重复人物，文字标注"


# ---------------------------------------------------------------- 基础工具

def file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _cache_load(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def cached(cache_path, key, make):
    """按键缓存读图结果；只缓存成功结果，失败不落盘。"""
    with _CACHE_LOCK:
        hit = _cache_load(cache_path).get(key)
    if hit:
        return hit
    val = make()
    if val:
        with _CACHE_LOCK:
            data = _cache_load(cache_path)
            data[key] = val
            for old in list(data)[:-300]:
                data.pop(old, None)
            tmp = cache_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=1)
            os.replace(tmp, cache_path)
    return val


def norm_box(box):
    """校验 0–1000 归一化坐标；越界、反向或过小都视为无效。"""
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in box):
        return None
    x1, y1, x2, y2 = (float(v) for v in box)
    if min(x1, y1) < 0 or max(x2, y2) > 1000 or x2 - x1 < 8 or y2 - y1 < 8:
        return None
    return [x1, y1, x2, y2]


def expand_box(box, size, scale=1.6, min_side=384):
    """把归一化框放大成含上下文的像素裁切框，并限制在图内。"""
    w, h = size
    x1, y1, x2, y2 = box[0] * w / 1000, box[1] * h / 1000, box[2] * w / 1000, box[3] * h / 1000
    cw = min(w, max((x2 - x1) * scale, min_side))
    ch = min(h, max((y2 - y1) * scale, min_side))
    left = min(max(0, (x1 + x2) / 2 - cw / 2), w - cw)
    top = min(max(0, (y1 + y2) / 2 - ch / 2), h - ch)
    return tuple(int(round(v)) for v in (left, top, left + cw, top + ch))


def _s(v, limit=120):
    if isinstance(v, (list, tuple)):
        v = "、".join(str(x) for x in v if x)
    v = str(v or "").strip().strip("。.")
    return "" if v.lower() in ("无", "没有", "none", "null", "未知", "n/a") else v[:limit]


# ---------------------------------------------------------------- 读图规划

POSE_SYSTEM = """你负责在一张底图里认出要被替换的人。只写看得见的内容，不要猜。只输出 JSON：
{
 "people": 画面中真实人物的数量（整数，只露出部分身体的人也要算），
 "target": "要被替换的那个人：在画面中的位置加外观，12到30字，要能和其他人区分开",
 "head_box": 这个人的头和全部头发的边框 [x1,y1,x2,y2]，坐标范围0到1000，要包住所有发梢和头饰,
 "action": "这个人的动作：站坐蹲骑等姿态、两只手各在做什么、和什么东西接触，30字以内，不要写衣服和头发",
 "others": "其他人物或动物的位置与外观；没有就写无"
}"""

CHAR_SYSTEM = """你负责查看一张角色参考图。它可能是单人图、三视图或表情表，所有格子都是同一个角色。只输出 JSON：
{
 "is_sheet": 是否为多视图或多格排版（true/false），
 "face_box": 最清楚的一个正面或半侧面头像的边框 [x1,y1,x2,y2]，坐标范围0到1000，要包含全部头发和颈部,
 "eyes": "虹膜的颜色，6字以内；看不清就写未知",
 "head": "头上除头发以外的大型特征，写数量、颜色和形状；没有就写无",
 "body_box": 正面全身像的边框 [x1,y1,x2,y2]，要从头顶最高处一直到双脚；图中没有画出双脚就写 null，
 "outfit": "该角色穿的上衣、下装、手套、袜子和鞋，写清颜色和长短，只写正面看得到的主要衣物，不写小装饰；只有头像就写未知"
}"""


GARMENT = re.compile("衣|裙|裤|衫|袍|套|袜|鞋|靴|领带|披风|斗篷|背心")
HAIR = re.compile("发|刘海|马尾|辫|丸子|髻")      # 发型描述常出错，会盖过参考图


HAIR_SYSTEM = """你负责看清一个角色的发型。图里所有格子都是同一个角色，正面看不出后面的头发怎么扎，要重点看背面和侧面的格子。只输出 JSON：
{
 "back": "背面或侧面格子里，后面的头发是什么样：散开、编成辫子、扎成马尾，还是盘成发髻",
 "braids": 编成麻花状的辫子有几条（整数，没有就写0）,
 "buns": 盘成团的发髻有几个（整数，没有就写0）,
 "length": "头发最长垂到哪里：下巴、肩、胸、腰、大腿或更长"
}"""


BUN_SYSTEM = """定位这张头部放大图里的部位，只输出 JSON，坐标范围0到1000：
{
 "buns": [每个盘成团的圆形发髻的边框 [x1,y1,x2,y2]，没有就写 []],
 "eyes": [每只眼睛的边框 [x1,y1,x2,y2]],
 "head": 整个头部不含角和头饰的边框 [x1,y1,x2,y2]
}"""


def read_bun_level(path, face_box, vlm):
    """直接问发髻在哪里，小模型会答错；让它框出发髻和眼睛，再比高低就准。返回 low / side / top / 空。"""
    tmp = os.path.join(tempfile.gettempdir(), f"aura_bun_{os.getpid()}_{threading.get_ident()}.png")
    try:
        with Image.open(path) as im:
            im = im.convert("RGB")
            part = im.crop(expand_box(face_box, im.size, scale=1.5, min_side=128))
            fit_pixels(part, 0.8).save(tmp)
        r = vlm([tmp], BUN_SYSTEM, "定位发髻、眼睛和头部，输出 JSON。", 1280, 260) or {}
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    boxes = lambda k: [b for b in map(norm_box, r.get(k) if isinstance(r.get(k), list) else []) if b]
    buns, eyes, head = boxes("buns"), boxes("eyes"), norm_box(r.get("head"))
    if not buns or not eyes or not head:
        return ""
    mid = lambda bs: sum(b[1] + b[3] for b in bs) / 2 / len(bs)
    gap = (mid(buns) - mid(eyes)) / (head[3] - head[1])
    return "low" if gap > 0.05 else "top" if gap < -0.35 else "side"


def _bun_text(n, level):
    # 只写发髻在哪里；写"头顶没有"会把头顶的角和头饰一起抹掉
    num = {1: "one small round bun", 2: "two small round buns"}.get(n, f"{n} small round buns")
    if level == "low":
        return f"{num} placed low at the nape, {'one directly behind each ear and ' if n == 2 else ''}touching the neck, as in the side views"
    if level in ("top", "side"):
        return f"{num} on {'top of the head' if level == 'top' else 'the sides of the head at ear level'}"
    return f"有{n}个盘起的发髻，位置高低照<image2>的侧面和背面"


def read_hair(path, vlm, face_box=None):
    """只取数得清的部分；长度和扎法的整句描述常出错，留给参考图。"""
    r = vlm([path], HAIR_SYSTEM, "查看这个角色的发型，输出 JSON。", 1280, 180) or {}
    num = {k: r.get(k) if isinstance(r.get(k), int) and not isinstance(r.get(k), bool) and 0 < r.get(k) <= 4 else 0 for k in ("braids", "buns")}
    out = []
    if num["braids"]:
        out.append(f"后面的头发编成{num['braids']}条麻花辫，从一侧肩膀旁垂下来，画面里要看得见")
    if num["buns"]:
        out.append(_bun_text(num["buns"], read_bun_level(path, face_box, vlm) if face_box else ""))
    if not out and re.search("马尾|髻|扎|盘", _s(r.get("back"))):
        out.append("这不是普通短发，后面的头发扎在脑后，扎起的部分从头的侧面能看到，形状和大小照<image2>的侧面和背面")
    if not num["braids"] and re.search("腰|臀|腿|膝|脚|更长", _s(r.get("length"))):
        out.append("后面的长发一直垂到腰以下，画面里要看得见")
    return "；".join(out)


EYES_SYSTEM = """这是一张画里人物头部的放大图。只看眼睛，只输出 JSON：
{
 "left_eye": "画面左边那只眼睛：睁开、半闭、闭上，或看不见",
 "right_eye": "画面右边那只眼睛：睁开、半闭、闭上，或看不见"
}"""


HIDDEN_EYES = "两只眼睛都看不见，换完也继续挡住，不要画出眼睛"


def _parse_eyes(r):
    left, right = _s(r.get("left_eye"), 6), _s(r.get("right_eye"), 6)
    shut = [x == "闭上" for x in (left, right)]
    seen = [x in ("睁开", "半闭") for x in (left, right)]
    if left == right == "看不见":
        return HIDDEN_EYES
    if all(shut):
        return "两只眼睛都闭着"
    if shut[0] and seen[1]:
        return "只眨画面左边的眼睛，右边的睁开"
    if shut[1] and seen[0]:
        return "只眨画面右边的眼睛，左边的睁开"
    if all(seen):
        return "两只眼睛都半睁，不要眨眼" if left == right == "半闭" else "两只眼睛都睁开，不要眨眼"
    return ""


def _parse_expression(r):
    return "，".join(x for x in (_s(r.get("mouth"), 16), _s(r.get("mood"), 16)) if x and "未知" not in x)


def read_eyes(path, head_box, vlm):
    """放大头部单独看眼睛。整图里看不准，会把两眼都睁着的人写成眨眼。"""
    tmp = os.path.join(tempfile.gettempdir(), f"aura_eyes_{os.getpid()}_{threading.get_ident()}.png")
    try:
        with Image.open(path) as im:
            im = im.convert("RGB")
            im.crop(expand_box(head_box, im.size, scale=1.1, min_side=128)).save(tmp)
        r = vlm([tmp], EYES_SYSTEM, "查看眼睛，输出 JSON。", 768, 80) or {}
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return _parse_eyes(r)


def read_pose(path, raw_text, vlm, on_progress=None):
    if on_progress:
        on_progress("读图 1/2：分析底图人物位置与动作...")
    ask = f"用户的要求是：{raw_text}。据此判断谁要被替换。" if raw_text else "用户没有指定，画面主体就是要被替换的人。"
    r = vlm([path], POSE_SYSTEM, ask + "输出 JSON。", 1024, 260) or {}
    if not r.get("ok") or not _s(r.get("target")):
        return None
    try:
        people = max(1, min(20, int(r.get("people"))))
    except (TypeError, ValueError):
        people = 0      # 0 表示不确定
    head_box = norm_box(r.get("head_box"))
    eyes_txt = ""
    if head_box:
        if on_progress:
            on_progress("读图 2/2：放大确认底图睁闭眼状态...")
        eyes_txt = read_eyes(path, head_box, vlm)
    return {"people": people, "target": _s(r.get("target"), 60), "eyes": eyes_txt, "action": _s(r.get("action"), 60), "others": _s(r.get("others"), 80), "head_box": head_box}


EXPR_SYSTEM = """这是一个角色的脸部放大图。只看表情，只输出 JSON：
{
 "mouth": "嘴：闭着、微微张开、张大；嘴角：平、微微上扬、明显上扬、向下。12字以内",
 "mood": "整体神态，用2到3个词，例如平静、温柔、冷淡、自信、害羞、生气。12字以内"
}"""

FACE_DETAIL_SYSTEM = """这是一个角色的脸部放大图。同时看眼睛和表情，只输出 JSON：
{
 "left_eye": "画面左边那只眼睛：睁开、半闭、闭上，或看不见",
 "right_eye": "画面右边那只眼睛：睁开、半闭、闭上，或看不见",
 "mouth": "嘴：闭着、微微张开、张大；嘴角：平、微微上扬、明显上扬、向下。12字以内",
 "mood": "整体神态，用2到3个词，例如平静、温柔、冷淡、自信、害羞、生气。12字以内"
}"""


def read_expression(path, face_box, vlm):
    """看清角色自己的神态，换过去后要像这个角色，而不是套着她的脸做原来那个人的表情。"""
    tmp = os.path.join(tempfile.gettempdir(), f"aura_expr_{os.getpid()}_{threading.get_ident()}.png")
    try:
        with Image.open(path) as im:
            im = im.convert("RGB")
            im.crop(expand_box(face_box, im.size, scale=1.05, min_side=128)).save(tmp)
        r = vlm([tmp], EXPR_SYSTEM, "查看表情，输出 JSON。", 768, 80) or {}
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return _parse_expression(r)


def read_face_detail(path, face_box, vlm):
    """单次脸部放大裁切同时识别睁闭眼与神态表情，较分两次调用节省一次纯 CPU 视觉编码。"""
    tmp = os.path.join(tempfile.gettempdir(), f"aura_face_{os.getpid()}_{threading.get_ident()}.png")
    try:
        with Image.open(path) as im:
            im = im.convert("RGB")
            im.crop(expand_box(face_box, im.size, scale=1.08, min_side=128)).save(tmp)
        r = vlm([tmp], FACE_DETAIL_SYSTEM, "查看眼睛和表情，输出 JSON。", 768, 120) or {}
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return _parse_eyes(r), _parse_expression(r)


KEEP_EXPR = re.compile("(保留|保持|沿用|还是|不改|不要改|不变).{0,6}(表情|神态|神情)|(表情|神态|神情).{0,6}(不变|不动|不改|保留|保持)|原(来的|图的?)?(表情|神态|神情)")


def expr_mode(raw_text, chosen="char"):
    """神态跟谁：默认跟新角色；用户在要求里写了保留原表情时跟底图。"""
    return "scene" if chosen == "scene" or KEEP_EXPR.search(raw_text or "") else "char"


def read_character(path, vlm, on_progress=None):
    if on_progress:
        on_progress("读图：分析新角色外观、瞳色与服装...")
    r = vlm([path], CHAR_SYSTEM, "查看这个角色，输出 JSON。", 1280, 320) or {}
    if not r.get("ok") or not isinstance(r.get("is_sheet"), bool):
        return None
    body = norm_box(r.get("body_box"))
    if body and (body[3] - body[1]) < (body[2] - body[0]):
        body = None     # 横着的框不是站立全身像
    # 只有头像时模型仍会编出鞋袜，所以没有画出双脚就不采用服装描述
    parts = [x for x in _s(r.get("outfit"), 90).replace("；", "，").split("，") if x]
    # 小模型会编腰带、配件，只留主要衣物，其余交给参考图
    outfit = "，".join(x for x in parts if GARMENT.search(x) and not x.endswith(("未知", "无"))) if body else ""
    raw_face_box = norm_box(r.get("face_box"))
    hair_txt = ""
    if r["is_sheet"]:
        if on_progress:
            on_progress("读图：确认角色发型结构与辫子/发髻数量...")
        hair_txt = read_hair(path, vlm, raw_face_box)
    out = {"is_sheet": r["is_sheet"], "face_box": raw_face_box, "outfit": outfit, "eyes": _s(r.get("eyes"), 12), "hair": hair_txt,
           "head": "，".join(x for x in _s(r.get("head"), 60).replace("；", "，").split("，") if x and not x.startswith("无") and not HAIR.search(x))}
    if body:
        x1, y1, x2, y2 = body
        w, h = x2 - x1, y2 - y1
        body = [max(0, x1 - w * 0.04), max(0, y1 - h * 0.12), min(1000, x2 + w * 0.04), min(1000, y2 + h * 0.03)]
    out["body_box"] = body
    if out["face_box"]:
        if on_progress:
            on_progress("读图：放大确认角色眼神与神态（单次合并识别）...")
        out["eye_state"], out["expression"] = read_face_detail(path, out["face_box"], vlm)
        x1, y1, x2, y2 = out["face_box"]
        w, h = x2 - x1, y2 - y1
        # 全身视图上方留白多，向上多裁一些，避免切掉头顶的特征；头像表格要少扩，免得裁到相邻格子
        up, side = (0.7, 0.12) if outfit else (0.12, 0.06)
        out["face_box"] = [max(0, x1 - w * side), max(0, y1 - h * up), min(1000, x2 + w * side), min(1000, y2 + h * 0.06)]
    return out


def plan_keys(img1, img2, raw_text):
    text = hashlib.sha1((raw_text or "").encode("utf-8")).hexdigest()[:12]
    return f"pose{PLAN_VERSION}:{file_sha(img1)}:{text}", f"char{PLAN_VERSION}:{file_sha(img2)}"


def is_planned(img1, img2, raw_text, cache_path):
    """两张图都读过时不需要再启动视觉模型。"""
    data = _cache_load(cache_path)
    return all(k in data for k in plan_keys(img1, img2, raw_text))


def cached_swap_parts(img1, img2, raw_text, cache_path):
    """Keep the usable half of a previous plan if the vision service is offline."""
    data = _cache_load(cache_path)
    pose_key, char_key = plan_keys(img1, img2, raw_text)
    return data.get(pose_key), data.get(char_key)


def plan_swap(img1, img2, raw_text, vlm, cache_path, on_progress=None):
    """分别读底图和角色图，返回 (pose, char, notes)。任一失败时对应项为 None，notes 写明原因。"""
    notes = []
    pose = char = None
    pose_key, char_key = plan_keys(img1, img2, raw_text)
    try:
        pose = cached(cache_path, pose_key, lambda: read_pose(img1, raw_text, vlm, on_progress=on_progress))
        if not pose:
            notes.append("底图未读懂")
    except Exception as e:
        notes.append(f"底图读取失败：{str(e)[:60]}")
    try:
        char = cached(cache_path, char_key, lambda: read_character(img2, vlm, on_progress=on_progress))
        if not char:
            notes.append("角色图未读懂")
    except Exception as e:
        notes.append(f"角色图读取失败：{str(e)[:60]}")
    return pose, char, notes


def pick_reference(char, scope):
    """决定第三张参考图裁哪里：换整个人用单个全身像，带得动服装和发长；其余情况用脸部特写。返回 (类型, 框)。"""
    if not char or not char.get("is_sheet"):
        return "", None
    if scope == "full" and char.get("body_box"):
        return "body", char["body_box"]
    return ("face", char["face_box"]) if char.get("face_box") else ("", None)


def crop_reference(img2, box, out_path):
    """从设定图里裁出一格作为第三张参考图。裁不出可靠区域就返回 None。"""
    with Image.open(img2) as im:
        im = im.convert("RGB")
        w, h = im.size
        px = (int(box[0] * w / 1000), int(box[1] * h / 1000), int(box[2] * w / 1000), int(box[3] * h / 1000))
        bw, bh = px[2] - px[0], px[3] - px[1]
        # 太小没有细节，太大说明没有裁到单个形象
        if min(bw, bh) < 96 or bw * bh > w * h * 0.6 or not 0.15 < bw / bh < 2.5:
            return None
        im.crop(px).save(out_path)
    return out_path


# ---------------------------------------------------------------- 提示词

STYLE = {
    "real": "整体统一为真人写实摄影与真实 Cosplay 面料质感，受光与场景一致。",
    "anime": "整体统一为日系二次元插画画风，线条与光影一致。",
    "scene": "画风、线条与光影沿用<image1>。",
}


def _expr_rule(char, pose, expr):
    pose, char = pose or {}, char or {}
    if expr == "scene" or pose.get("eyes") == HIDDEN_EYES:
        return "视线、眉毛和嘴的表情都与<image1>一致。" + (f"{pose['eyes']}。" if pose.get("eyes") else "")
    look = "，".join(x for x in (char.get("eye_state"), char.get("expression")) if x and x != HIDDEN_EYES)
    return f"表情和神态换成<image2>这个角色自己的{'（' + look + '）' if look else ''}，不保留<image1>那个人的眨眼、笑容、皱眉等表情。"


def _eye_rule(char, pose=None):
    if (pose or {}).get("eyes") == HIDDEN_EYES:
        return ""       # 一提瞳色，模型就会把挡住的眼睛画出来
    eyes = (char or {}).get("eyes")
    return f"睁开的眼睛虹膜必须是{eyes}，不能是原来的颜色。" if eyes else "睁开的眼睛瞳色按<image2>，不能是原来的颜色。"


def build_head_prompt(raw_text="", pose=None, char=None, extra_ref="", scope="outfit", whole=False, expr="char"):
    """只重画头部时的提示词；whole 为假时 <image1> 是底图里以头为中心的局部。"""
    pose, char = pose or {}, char or {}
    who = "这个人" if pose.get("people") == 1 else f"这个人（{pose.get('target') or '主体人物'}）"
    neck = "" if scope == "face" else "和颈部配饰"
    parts = [
        f"编辑<image1>{'' if whole else '（这是画面的局部）'}：只把{who}的头换成<image2>的角色，五官、眼型、发色、发型、发长、头饰{neck}都按<image2>。",
        "原来的眼睛、头发和头饰完全去掉，披在背上的、垂下来的旧发丝和发梢一根都不留，新头发只有<image2>那么长，露出的地方用后面的背景和身体自然补上。",
        "头的位置、大小、朝向、低头和歪头的角度都与<image1>一致，头发飘动的程度也一样；" + _expr_rule(char, pose, expr), _eye_rule(char, pose),
        "原来看不清脸的，换完也不要把脸转过来。手、手臂、脖子以下的衣服、背景和其他人一律不动，不要带入<image2>的衣服。成图里这个角色只出现一次，不要分格排版和文字。",
    ]
    if char.get("hair"):
        parts.append(f"发型结构按<image2>：{char['hair']}。")
    if char.get("head"):
        parts.append(f"该角色头上必须有：{char['head']}，形状、颜色和花纹照参考图。")
    if extra_ref == "face":
        parts.append("<image3>是该角色的脸部特写，五官以它为准；后面扎起来或垂下的头发、颈部配饰要看<image2>的侧面和背面，不能漏掉。")
    if extra_ref == "body":
        parts.append("<image3>是该角色单独的正面全身像，只看五官和头发，头发有多长以它为准；后面扎起来的头发要看<image2>的侧面和背面。")
    parts.append("线条粗细、上色方式和光影沿用<image1>。")
    if raw_text:
        parts.append(f"用户要求（与上面冲突时以此为准）：{raw_text}。")
    return "".join(parts)


_EN_COLOR = {"金": "bright golden-yellow", "黄": "yellow", "红": "red", "绿": "green", "蓝": "blue", "紫": "purple", "粉": "pink", "橙": "orange", "棕": "brown", "褐": "brown", "灰": "grey", "银": "silver", "黑": "black", "青": "cyan"}


def _h3_eyes(eyes):
    """把 read_eyes 的结论换成 H3 换角色模型的英文说法。"""
    if eyes.startswith("只眨画面左边"):
        return "Keep the wink: the eye on the left side of the picture is closed, the eye on the right side is open."
    if eyes.startswith("只眨画面右边"):
        return "Keep the wink: the eye on the right side of the picture is closed, the eye on the left side is open."
    if "都闭" in eyes:
        return "Both eyes are closed."
    if "半睁" in eyes:
        return "Both eyes are half open."
    if "都睁" in eyes:
        return "No wink."
    return ""


def build_h3_prompt(scope, style, raw_text="", pose=None, char=None, expr="char", closeup=False):
    """MiniMax-H3-Image 角色替换 LoRA（akatz-ai）的提示词：主体用作者给的训练句式，后面补上读图确认过的细节。"""
    pose, char = pose or {}, char or {}
    who = f"the person described as “{pose['target']}”" if pose.get("target") else "the main person"
    parts = []
    if scope == "full":
        parts.append(f"Swap only {who} in <Picture 1> with the character from <Picture 2>. Keep the original scene, framing, other people, and the target’s placement and action. "
                     "Preserve the reference character’s appearance, anatomy, proportions, and rendering style, adapting the pose to the source action and matching the scene lighting.")
        parts.append("Replace the whole outfit as well, from collar and sleeves to legwear and shoes: the character wears the complete costume of <Picture 2>"
                     + (f" ({char['outfit']})" if char.get("outfit") else "")
                     + ". The clothing list may be incomplete: every garment and accessory visible in <Picture 2> is worn, and hands are gloved only if they are gloved in <Picture 2>, with the same glove colour"
                     + ". Replace only garments WORN by the target. Preserve foreground objects in <Picture 1>, including any clothes held up in the hands and their hangers. "
                     "Keep their markings, colours, grip points and occlusion in front of the new outfit. Other people and animals stay.")
    else:
        what = "face" if scope == "face" else "head"
        parts.append(f"Swap only the {what} of {who} in <Picture 1> with the {what} of the character from <Picture 2>. "
                     f"Keep the clothes, body, hands, pose{' and head angle' if expr == 'char' else ', head angle and facial expression'} of <Picture 1>, and keep the original scene, framing and other people unchanged. "
                     "Preserve the reference character’s face, eyes and hairstyle.")
    if pose.get("people") == 1 and pose.get("action"):
        parts.append(f"Keep the exact action from <Picture 1>: {pose['action']}. Preserve hand contact with the same objects.")
    parts.append("If the reference shows several views, they depict the same character."
                 + ((" <Picture 3> is a close-up of the same character's head: copy the face" + (", expression" if expr == "char" else "") + " and hair arrangement from it.") if closeup else "")
                 + " Produce one edited scene.")
    if char.get("hair"):
        parts.append(f"Hairstyle seen from the side and back of <Picture 2>: {char['hair'].replace('<image2>', '<Picture 2>')}." + (" Exactly one braid in total, never a second." if "1条麻花辫" in char["hair"] else ""))
    color = next((en for zh, en in _EN_COLOR.items() if zh in (char.get("eyes") or "")), "")
    hidden = pose.get("eyes") == HIDDEN_EYES
    if not hidden:
        parts.append(f"Any open eye must have {color} irises like <Picture 2>; the original eye colour must be gone." if color else "Eye colour follows <Picture 2>.")
    own = expr == "char" and not hidden
    eyes = _h3_eyes((char.get("eye_state") if own and pose.get("eyes") else pose.get("eyes")) or "")
    if eyes:
        parts.append(eyes)
    elif pose and not (own and pose.get("eyes")):
        parts.append("The face in <Picture 1> is hidden or hard to see; keep the same head direction and do not turn the face toward the viewer."
                     + (" The eyes are covered by the hair in <Picture 1> and stay covered: draw no visible eye, only the ear, cheek, nose and mouth that <Picture 1> shows." if hidden else ""))
    if own:
        look = char.get("expression") or ""
        parts.append(f"Redraw the whole face as the face in <Picture 2>: same eye shape and eyelid line, same iris pattern, same eyebrow angle, same mouth, same personality{' (' + look + ')' if look else ''}. "
                     "Do not reuse the eyes, eyebrows, wink, smile or mood of the person in <Picture 1>; only the head direction stays.")
    else:
        parts.append("Keep the mouth and emotion of <Picture 1>.")
    parts.append("None of the original person's hair, loose strands on the shoulders and back, hair clips or hairband remains.")
    if char.get("head"):
        pair = re.match(r"[^，]{0,8}(两|二|2|一对)", char["head"])
        parts.append(f"The character keeps the head features of <Picture 2>: {char['head']}." + (" Exactly two in total, one on each side, never a third." if pair else ""))
    if scope != "face":
        parts.append("Include the choker or neck accessories of <Picture 2> if there are any.")
    parts.append({"real": "Render the whole picture as a realistic live-action cosplay photo.",
                  "anime": "Render the whole picture in a consistent clean anime illustration style."}.get(style, "Keep the line art, colouring and brush texture of <Picture 1>."))
    if raw_text:
        parts.append(f"User request, which takes priority over everything above: {raw_text}")
    return " ".join(parts)


_ADULT = re.compile(
    r"全裸|裸体|赤裸|裸露|没穿(?:衣服|内裤)|私处|阴(?:道|毛|茎|唇|部)|鸡巴|[舔插操].{0,10}[逼穴]|露点|乳头|做爱|性交|口交|肛交|足交|自慰|色情"
    r"|\b(?:nsfw|nude|naked|pussy|nipples?|explicit|hentai|porn|sex|blowjob)\b", re.I)
_NUM = {"一": 1, "两": 2, "二": 2, "三": 3, "四": 4, "五": 5}


def is_adult(text):
    return bool(_ADULT.search(text or ""))


def people_count(text):
    """从描述里数出画面该有几个人；说不准就返回 0。"""
    t = text or ""
    if re.search(r"人群|路人|一群|很多人|许多人|好多人|观众|同学们", t):
        return 0
    m = re.search(r"([两二三四五2-5])\s*(?:个|位|名)?(?:人|女孩|男孩|女生|男生|少女|角色)(?!行道)", t)
    if m:
        return _NUM.get(m.group(1)) or int(m.group(1))
    others = re.findall(r"(?:和|跟|与|还有|以及|旁边有|身边有|对面坐着|对面是)[^，。,；;和跟与]{0,4}?一(?:个|位|名)(?!人(?:$|[，。,在]))"
                        r"(?=[^，。,]{0,12}?(?:人|女|男|孩|少年|朋友|同学|老师|骑士|角色))", t)
    if others and re.search(r"、[^，。]{0,4}一(?:个|位|名)", t):
        return 0
    if others:
        return 1 + len(others)
    return 1 if re.search(r"独自|一个人(?:$|[，。,在站坐走])|单人", t) else 0


def build_ref_prompt(raw_text, keep="person", qwen=False):
    """参考图只说明“这个人长什么样”，画面按描述重新画。"""
    text = (raw_text or "").strip()
    n = people_count(text)
    if qwen:
        what = "脸、发型、发色和发饰" + ("" if keep == "face" else "、衣服（描述里另外说了穿什么就按描述）")
        count = f"画面里一共{n}个人。" if n else ""
        return (f"全新创作一张图片，<image1>只是人物参考，不要沿用它的姿势、构图和背景；如果它画了同一个人的多个角度，那也只是一个人。画面内容：{text}。"
                f"描述里的“这个人、这个角色、图中的人”就是<image1>里的人，没有点名时就是主角；保持这个人的{what}，在画面里只出现一次。"
                f"{count}描述里的其他人是另外的人物，长相、发型和衣服都和<image1>不同；没有提到的人不要画。")
    clothes = ("Take only the face and hair from the reference; do not copy its clothes, and dress the character to suit the scene."
               if keep == "face" else
               "Keep the character's own outfit too, unless the scene gives this character different clothes.")
    count = {0: "Draw only the people the scene mentions; do not add anyone else.",
             1: "There is exactly one person in the whole picture."}.get(
                 n, f"There are exactly {n} people in the whole picture, counting this character; do not add anyone else.")
    others = "" if n == 1 else " Every other person is someone else, with a different face, hairstyle and clothes."
    return ("Create a completely new picture from the scene description. <Picture 1> is only a character reference, not a picture to edit: "
            "take only identity from it. Its pose, gesture, hand signs, facial expression, body angle, framing, background and text must NOT appear in the new picture. If it shows several views, they are all the same single character.\n"
            f"Scene: {text}\n"
            "The character from <Picture 1> is whoever the scene calls 这个人, 这个角色, 图中的人 or similar; if nobody is named that way, it is the main person. "
            "Keep this character clearly recognisable: same face, eye colour, hair colour, hairstyle and hair accessories. "
            f"{clothes} Draw this character exactly once. {count}{others}\n"
            "Follow the action, place, camera and clothes in the scene. Keep the drawing style of <Picture 1> unless the scene asks for another style. "
            "Natural anatomy, correct hands, no text.\n"
            # 描述里没写动作时，模型会照抄参考图的姿势（2027-01-02 实测），这段必须保留
            "The character has a completely new pose and expression that fit the scene and the other people: body, arms, hands, legs and gaze all differ from <Picture 1>. "
            "If the scene does not say what the character does, show a natural relaxed pose, joining in what the others are doing.")


def build_wear_prompt(char=None):
    """换整个人的第二步：头已经换好，只换衣服。<image2> 是单个全身像。"""
    wear = (char or {}).get("outfit")
    return (f"把<image1>里这个人身上的衣服全部换成<image2>里那一整套，从领口、袖子到手套、腿部、袜子和鞋都换，剪裁、层次、颜色和配件照<image2>{'，大致是：' + wear if wear else ''}。"
            "原来的外套、裙子、袜子和鞋一件不留。脸、表情、头发、头饰、姿势、两手的动作、腿的位置、画面里的其他人和动物、背景和取景都不变。"
            "<image2>只用来看衣服，不要照搬它的站姿。成图里这个角色只出现一次。上色方式、线条和光影沿用<image1>。")


def build_swap_prompt(scope, style, raw_text="", pose=None, char=None, extra_ref="", expr="char"):
    pose = pose or {}
    target = pose.get("target") or "主体人物"
    if scope == "full":
        wear = (char or {}).get("outfit")
        parts = [
            # 只有一个人时不描述他，否则描述里的旧衣服会被画回来
            f"让<image2>的角色出现在<image1>里，取代{'原来的人' if pose.get('people') == 1 else target}。",
            f"这个角色的五官、发色、发型、发长、头上的标志特征和全身服装都来自<image2>。",
            f"衣服必须更换，全身改穿{'<image3>' if extra_ref == 'body' else '<image2>'}里那一整套，剪裁、层次、袖子和配件都照图，大致是：{wear}。" if wear else "",
            # 不能写"去掉原来的衣服和鞋"，实测会把腿一起抹掉
            "<image1>里那个人原来的发型和衣服款式都不再出现，身体和双腿保持完整。",
        ]
    else:
        parts = [f"编辑<image1>：把其中的一个人（{target}）换成<image2>的角色。"]
    if scope == "face":
        parts.append("只换脸和头发，五官、发色、发型和发长都按<image2>；身体、服装和其余画面不变。")
    elif scope == "outfit":
        parts.append("五官、发色、发型、发长和头上的标志特征都按<image2>，不保留原来的头发。")
        parts.append("这个人身上的整套衣服、手套、袜子和鞋仍是<image1>里的原样，款式、颜色和图案不变，不要带入<image2>的衣服。")
    if (char or {}).get("hair"):
        parts.append(f"发型结构按<image2>：{char['hair']}。")
    if (char or {}).get("head"):
        parts.append(f"该角色头上必须有：{char['head']}，形状、颜色和花纹照参考图。")
    parts.append(("除了人物和服装，" if scope == "full" else "") + "姿势、两只手臂各自的位置、镜头角度、裁切、道具和背景与<image1>完全一致。")
    # 多人互动时小模型会编出不存在的道具，所以只在单人图里写动作
    if scope == "full" and pose.get("people") == 1 and pose.get("action"):
        parts.append(f"动作必须照<image1>：{pose['action']}。")
    if pose.get("others"):
        parts.append(f"画面中的其他人物和动物（{pose['others']}）原样保留，衣着、位置和接触关系都不变。")
    elif pose.get("people", 0) != 1:
        parts.append("画面中如果还有其他人物或动物，全部原样保留。")
    parts.append("<image2>是同一个角色的参考，成图里这个角色只出现一次，不要分格排版和文字。")
    if extra_ref == "body":
        parts.append("<image3>是该角色单独的正面全身像，五官、瞳色和整套穿着都以它为准，但不要照搬它的站姿和朝向；正面看不到的后面头发，要看<image2>的侧面和背面。")
    elif extra_ref == "face":
        # 全身设定图里头像很小，特写只管脸；头像表格的特写已包含完整发型
        parts.append("<image3>是该角色的脸部特写，五官和发型以它为准，后方的扎发和颈部配饰参考<image2>，不能缺少。" if not (char or {}).get("outfit") else
                     "<image3>是该角色的脸部特写，只用来对准五官和瞳色；头发的完整长度、发型和头上的全部标志特征以<image2>为准，不能缺少。")
    if scope == "full":
        parts.append(_expr_rule(char, pose, expr) + _eye_rule(char, pose) +
                     "身体倾斜的方向和幅度、低头的角度、膝盖的高度、两脚的位置和手的握法都与<image1>重合，头发飘动的程度也与<image1>相同。"
                     "<image1>那个人的发夹、发箍等头饰不要留下。")
    parts.append(STYLE.get(style, STYLE["scene"]))
    if scope == "full" and style not in ("real", "anime"):
        parts.append("线条粗细、上色厚薄和高光都与<image1>相同，不要变成<image2>的画风，也不要比<image1>更潦草。")
    if raw_text:
        parts.append(f"用户要求（与上面冲突时以此为准）：{raw_text}。")
    return "".join(parts)


def swap_negative():
    return f"{NEG_ANATOMY}，{NEG_SHEET}"


# ---------------------------------------------------------------- 质检

# 两步检查。第一步只负责提名疑点：直接问"有没有问题"时 8B 模型几乎总答没有，连贴上去的断臂都会漏掉。
# 第二步放大复核时不告诉模型在怀疑什么，否则它会顺着说"有问题"，把正常的手也判成畸形。
SUSPECT_SYSTEM = """你负责检查 AI 成品图。先数清楚再找疑点。只输出 JSON：
{
 "heads": 画面里人的头的总数（整数，包括残缺的），
 "arms": 画面里人的手臂总数（整数，包括残缺的），
 "suspects": [{"what": "最不自然的地方是什么", "box": [x1,y1,x2,y2], "fix": "应改成什么样"}]
}
suspects 按可疑程度列出 1 到 3 处，优先看手指、多余或断开的肢体、拼接痕迹、五官和道具。坐标范围 0 到 1000，框要紧贴疑点。"""

CLOSEUP_SYSTEM = """这是一张插画的局部放大图。只写看得见的内容。画面四周被裁掉的部分不算问题。只输出 JSON：{"see": "看到的内容，有手就数出手指", "faces": 能看到的人脸总数（整数，露出一半也算一张）, "pasted": 画面内部是否有笔直的硬边，像把另一张图贴了上去（true/false）, "error": 是否有明确的绘制错误（true/false）, "problem": "错误是什么，没有就写无"}"""
PASTED = "有一块多余的画面像是贴上去的"


def _same_place(a, b):
    """两个框重叠过半就算同一处，避免同一个问题查两遍、修两遍。"""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return w > 0 and h > 0 and w * h > 0.5 * (area(a) + area(b) - w * h)


def read_suspects(raw):
    """整理疑点清单。返回 (疑点, 原因)；疑点为 None 表示报告不可用，不能当作检查通过。"""
    if not isinstance(raw, dict) or not raw.get("ok"):
        return None, (raw or {}).get("error") or "没有拿到有效报告"
    items = raw.get("suspects")
    if not isinstance(items, list):
        return None, "报告缺少必要字段"
    good = []
    for d in items:
        if not isinstance(d, dict):
            continue
        box, what, fix = norm_box(d.get("box")), _s(d.get("what"), 60), _s(d.get("fix"), 120)
        # 占画面四成以上的框说明没有定位到具体位置
        if box and what and (box[2] - box[0]) * (box[3] - box[1]) <= 400_000 and not any(_same_place(box, g["box"]) for g in good):
            good.append({"what": what, "box": box, "fix": fix})
    if items and not good:
        return None, "指出了疑点但没有给出可靠位置"
    return good[:3], ""


def closeup_error(path, vlm):
    """放大复核一处局部。返回错误描述；画得正常返回空串；没有得到结论返回 None。"""
    r = vlm([path], CLOSEUP_SYSTEM, "查看这个局部，输出 JSON。", 896, 220) or {}
    if not r.get("ok") or not isinstance(r.get("error"), bool):
        return None
    if r.get("pasted") is True:
        return PASTED
    return (_s(r.get("problem"), 80) or None) if r["error"] else ""


def inspect_image(path, vlm, tmp_dir):
    """返回 (状态, 缺陷, 原因)，状态为 pass / repair / unsure。"""
    suspects, why = read_suspects(vlm([path], SUSPECT_SYSTEM, "检查这张图，输出 JSON。", 1280, 360))
    if suspects is None:
        return "unsure", [], why
    confirmed, unclear = [], 0
    with Image.open(path) as im:
        im = im.convert("RGB")
        for i, d in enumerate(suspects):
            p = os.path.join(tmp_dir, f"studio_fix_check_{os.getpid()}_{threading.get_ident()}_{i}.png")
            try:
                im.crop(expand_box(d["box"], im.size)).save(p)
                err = closeup_error(p, vlm)
            finally:
                if os.path.exists(p):
                    os.remove(p)
            if err:
                box = d["box"]
                if err == PASTED:
                    gx, gy = (box[2] - box[0]) * 0.15, (box[3] - box[1]) * 0.15
                    box = [max(0, box[0] - gx), max(0, box[1] - gy), min(1000, box[2] + gx), min(1000, box[3] + gy)]
                confirmed.append({"what": err, "box": box, "fix": d["fix"] or "改成结构正确、自然的样子"})
            elif err is None:
                unclear += 1
    if confirmed:
        return "repair", confirmed, ""
    if unclear:
        return "unsure", [], "有疑点没能看清：" + "；".join(d["what"] for d in suspects)
    return "pass", [], ""


# ---------------------------------------------------------------- 只重画头部

def head_crop_box(head_box, size):
    """头部重画时的取景框：头和头发占一半左右，给模型留出脖子、手和背景。头太大时返回 None，改走整图。"""
    if not head_box or (head_box[2] - head_box[0]) * (head_box[3] - head_box[1]) > 450_000:
        return None
    return expand_box(head_box, size, scale=1.9)


def fit_pixels(im, megapixels):
    """缩放到指定像素数，边长取 32 的倍数。参考图缩小后省下的显存留给成图，速度也快得多。"""
    im = im.convert("RGB")
    r = (megapixels * 1e6 / (im.width * im.height)) ** 0.5
    return im.resize((max(32, round(im.width * r / 32) * 32), max(32, round(im.height * r / 32) * 32)), Image.Resampling.LANCZOS)


def merge_changed(original, edited):
    """整图重画后，把没有变化的地方换回原图，避免背景和其他角色跟着变旧、偏色。成图尺寸跟随重画结果。"""
    base = original.convert("RGB").resize(edited.size, Image.Resampling.LANCZOS)
    return merge_head(base, edited, (0, 0, *edited.size), [0, 0, 1000, 1000])


def merge_head(original, edited, crop_box, head_box, threshold=40):
    """把重画的头贴回原图。只取和头相连、确实变了的区域，其余像素与原图逐一相同。返回 (新图, 蒙版)。"""
    original = original.convert("RGB")
    w, h = original.size
    cw, ch = crop_box[2] - crop_box[0], crop_box[3] - crop_box[1]
    old = original.crop(crop_box)
    new = edited.convert("RGB").resize((cw, ch), Image.Resampling.LANCZOS)
    core = Image.new("L", (cw, ch), 0)
    ImageDraw.Draw(core).rectangle([head_box[0] * w / 1000 - crop_box[0], head_box[1] * h / 1000 - crop_box[1],
                                    head_box[2] * w / 1000 - crop_box[0], head_box[3] * h / 1000 - crop_box[1]], fill=255)
    # 用两张图里本来就接近的部分校正整体偏色
    r, g, b = ImageChops.difference(old, new).split()
    ring = ImageChops.lighter(ImageChops.lighter(r, g), b).point(lambda v: 255 if v < 16 else 0)
    if ring.getbbox():
        a, b = ImageStat.Stat(old, ring).median, ImageStat.Stat(new, ring).median
        shift = [max(-10, min(10, x - y)) for x, y in zip(a, b)]
        new = Image.merge("RGB", [c.point(lambda v, s=s: max(0, min(255, round(v + s)))) for c, s in zip(new.split(), shift)])
    # 以长边的 1/160 为一格判断差异，取格内最大值，细发丝也不会漏
    u = max(4, round(max(cw, ch) / 160))
    r, g, b = ImageChops.difference(old.filter(ImageFilter.GaussianBlur(u / 5)), new.filter(ImageFilter.GaussianBlur(u / 5))).split()
    diff = ImageChops.lighter(ImageChops.lighter(r, g), b).filter(ImageFilter.MaxFilter(u | 1))
    small = diff.resize((max(1, cw // u), max(1, ch // u)), Image.Resampling.NEAREST).point(lambda v: 255 if v > threshold else 0).filter(ImageFilter.MaxFilter(3))
    grown = ImageChops.darker(core.resize(small.size, Image.Resampling.NEAREST), small)
    while True:             # 从头部向外连通，衣服上零星的误差不算
        nxt = ImageChops.darker(grown.filter(ImageFilter.MaxFilter(3)), small)
        if ImageChops.difference(nxt, grown).getbbox() is None:
            break
        grown = nxt
    soft = grown.filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.MinFilter(3)).resize((cw, ch), Image.Resampling.BICUBIC).filter(ImageFilter.GaussianBlur(u * 0.8))
    edge = Image.new("L", (cw, ch), 0)
    k = u * 2
    ImageDraw.Draw(edge).rectangle([0 if crop_box[0] <= 0 else k, 0 if crop_box[1] <= 0 else k,
                                    cw if crop_box[2] >= w else cw - k - 1, ch if crop_box[3] >= h else ch - k - 1], fill=255)
    soft = ImageChops.darker(soft, ImageChops.darker(edge.filter(ImageFilter.GaussianBlur(u * 0.7)), edge))
    # 蒙版里前后几乎一样的地方（多半是背景）也用原图，人物周围才不会有一圈脏底色
    near = diff.point(lambda v: max(0, min(255, (v - 8) * 16))).filter(ImageFilter.MaxFilter(2 * u + 1)).filter(ImageFilter.GaussianBlur(u * 0.5))
    soft = ImageChops.darker(soft, near)
    out = original.copy()
    out.paste(Image.composite(new, old, soft), crop_box[:2])
    mask = Image.new("L", (w, h), 0)
    mask.paste(soft, crop_box[:2])
    return out, mask


# ---------------------------------------------------------------- 局部修复合成

def repair_input(image, defect):
    """返回 (待编辑的图, 指令)。多余的画面先涂灰再补全，否则模型只会把边缘抹平，多出来的内容还在。"""
    if defect["what"] != PASTED:
        return image, f"编辑<image1>：修正这个问题：{defect['what']}。{defect['fix']}。只改这一处，其余内容、线条、颜色和画风完全不变。"
    w, h = image.size
    x1, y1, x2, y2 = defect["box"]
    blank = image.copy()
    ImageDraw.Draw(blank).rectangle([x1 * w / 1000, y1 * h / 1000, x2 * w / 1000, y2 * h / 1000], fill=(128, 128, 128))
    return blank, "编辑<image1>：图中的灰色方块是缺失的画面，把它全部补上，只延续周围的背景和相邻物体，不要画新的人、头或手臂。灰色方块以外的内容、线条、颜色和画风完全不变。"


def paste_repair(original, edited_crop, crop_box, defect_box, feather=14):
    """把修好的局部贴回原图。蒙版外的像素与原图逐一相同。返回 (新图, 蒙版)。"""
    original = original.convert("RGB")
    cw, ch = crop_box[2] - crop_box[0], crop_box[3] - crop_box[1]
    old = original.crop(crop_box)
    new = edited_crop.convert("RGB").resize((cw, ch), Image.Resampling.LANCZOS)

    w, h = original.size
    pad = 12
    inner = [max(0, defect_box[0] * w / 1000 - crop_box[0] - pad), max(0, defect_box[1] * h / 1000 - crop_box[1] - pad),
             min(cw, defect_box[2] * w / 1000 - crop_box[0] + pad), min(ch, defect_box[3] * h / 1000 - crop_box[1] + pad)]
    hard = Image.new("L", (cw, ch), 0)
    ImageDraw.Draw(hard).rectangle(inner, fill=255)
    # 用缺陷框以外的上下文校正整体偏色
    ring = ImageChops.invert(hard)
    if ring.getbbox():
        a, b = ImageStat.Stat(old, ring).mean, ImageStat.Stat(new, ring).mean
        shift = [max(-12, min(12, x - y)) for x, y in zip(a, b)]
        new = Image.merge("RGB", [c.point(lambda v, s=s: max(0, min(255, round(v + s)))) for c, s in zip(new.split(), shift)])

    grow = [inner[0] - feather, inner[1] - feather, inner[2] + feather, inner[3] + feather]
    soft = Image.new("L", (cw, ch), 0)
    ImageDraw.Draw(soft).rectangle(grow, fill=255)
    soft = soft.filter(ImageFilter.GaussianBlur(feather / 2))
    # 裁切边上强制归零，避免出现接缝；贴着整图边缘的一侧不需要
    edge = Image.new("L", (cw, ch), 0)
    m = feather
    ImageDraw.Draw(edge).rectangle([
        0 if crop_box[0] <= 0 else m, 0 if crop_box[1] <= 0 else m,
        cw if crop_box[2] >= w else cw - m - 1, ch if crop_box[3] >= h else ch - m - 1], fill=255)
    soft = ImageChops.darker(soft, edge.filter(ImageFilter.GaussianBlur(m / 3)))
    soft = ImageChops.darker(soft, edge)

    out = original.copy()
    out.paste(Image.composite(new, old, soft), crop_box[:2])
    mask = Image.new("L", original.size, 0)
    mask.paste(soft, crop_box[:2])
    return out, mask
