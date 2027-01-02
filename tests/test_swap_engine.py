# -*- coding: utf-8 -*-
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

from PIL import Image, ImageChops

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import prompt_harness as ph
import simple_studio as ss
import swap_engine as se


def setUpModule():
    tmp = tempfile.TemporaryDirectory()
    unittest.addModuleCleanup(tmp.cleanup)
    output = mock.patch.object(ss, "OUT_DIR", tmp.name)
    output.start()
    unittest.addModuleCleanup(output.stop)

D = {"what": "右手六指", "box": [400, 400, 500, 500], "fix": "改成五指"}


class Critique(unittest.TestCase):
    def test_unusable_reports(self):
        for raw in (None, {"ok": False}, {"ok": True}, {"ok": True, "suspects": [{**D, "box": [0, 0, 1200, 10]}]},
                    {"ok": True, "suspects": [{**D, "box": [0, 0, 1000, 1000]}]}):
            self.assertIsNone(se.read_suspects(raw)[0], raw)

    def test_same_place_is_checked_once(self):
        near = {**D, "box": [405, 400, 505, 500]}
        far = {**D, "box": [700, 700, 800, 800]}
        self.assertEqual(len(se.read_suspects({"ok": True, "suspects": [D, near, far]})[0]), 2)

    def test_suspect_needs_closeup_confirmation(self):
        p = os.path.join(tempfile.mkdtemp(), "a.png")
        Image.new("RGB", (600, 800), "white").save(p)
        for close, want in (({"ok": True, "error": False}, "pass"), ({"ok": True, "error": True, "problem": "六指"}, "repair"), ({"ok": True, "error": False, "pasted": True}, "repair"), ({"ok": False}, "unsure")):
            vlm = lambda paths, system, *a: {"ok": True, "suspects": [D]} if system == se.SUSPECT_SYSTEM else close
            self.assertEqual(se.inspect_image(p, vlm, os.path.dirname(p))[0], want)
        self.assertEqual(os.listdir(os.path.dirname(p)), ["a.png"])


class Paste(unittest.TestCase):
    def test_outside_mask_is_untouched(self):
        im = Image.effect_noise((900, 1200), 80).convert("RGB")
        for box in ([400, 400, 500, 500], [0, 0, 90, 60], [930, 950, 1000, 1000]):
            crop = se.expand_box(box, im.size)
            out, mask = se.paste_repair(im, Image.new("RGB", (1024, 1024), "red"), crop, box)
            outside = mask.point(lambda v: 255 if v == 0 else 0)
            diff = ImageChops.difference(im, out)
            self.assertIsNone(Image.composite(diff, Image.new("RGB", im.size), outside).getbbox())
            self.assertIsNotNone(diff.getbbox())


class Head(unittest.TestCase):
    def test_only_connected_change_is_pasted(self):
        im = Image.new("RGB", (800, 1200), "white")
        head = [400, 100, 600, 250]
        box = se.head_crop_box(head, im.size)
        part = im.crop(box)
        new = part.copy()
        new.paste("red", (int(330 - box[0]), int(130 - box[1]), int(470 - box[0]), int(290 - box[1])))
        new.paste("blue", (4, new.height - 60, 40, new.height - 30))    # 与头不相连的误差
        out, mask = se.merge_head(im, se.fit_pixels(new, 1.0), box, head)
        self.assertGreater(out.getpixel((400, 200))[0], 240)
        self.assertLess(out.getpixel((400, 200))[1], 20)
        self.assertEqual(out.getpixel((box[0] + 20, box[3] - 45)), (255, 255, 255))
        outside = mask.point(lambda v: 255 if v == 0 else 0)
        self.assertIsNone(Image.composite(ImageChops.difference(im, out), Image.new("RGB", im.size), outside).getbbox())

    def test_no_head_box_falls_back(self):
        self.assertIsNone(se.head_crop_box(None, (100, 100)))
        self.assertIsNone(se.head_crop_box([0, 0, 900, 900], (100, 100)))

    def test_h3_prompt(self):
        pose = {"target": "左边的短发女孩", "eyes": "只眨画面右边的眼睛，左边的睁开"}
        char = {"eyes": "金色", "hair": "后面的头发扎在脑后，照<image2>的背面"}
        full = se.build_h3_prompt("full", "scene", "换成她", pose, char, "scene")
        for want in ("左边的短发女孩", "golden-yellow irises", "the eye on the right side of the picture is closed", "<Picture 1>", "照<Picture 2>的背面", "换成她"):
            self.assertIn(want, full)
        self.assertNotIn("<image", full)
        self.assertIn("Swap only the head", se.build_h3_prompt("outfit", "scene", "", pose, char))
        self.assertIn("Swap only the face", se.build_h3_prompt("face", "scene"))
        self.assertIn("cosplay photo", se.build_h3_prompt("full", "real"))

    def test_expression_follows_new_character(self):
        pose = {"people": 1, "eyes": "只眨画面右边的眼睛，左边的睁开"}
        char = {"eyes": "金色", "eye_state": "两只眼睛都睁开，不要眨眼", "expression": "嘴角微微上扬，冷淡"}
        for text in (se.build_h3_prompt("full", "scene", "换成她", pose, char), se.build_head_prompt("换成她", pose, char), se.build_swap_prompt("full", "scene", "换成她", pose, char)):
            self.assertIn("嘴角微微上扬，冷淡", text)
            self.assertNotIn("只眨", text)
            self.assertNotIn("eye on the right side", text)
        self.assertIn("<Picture 3>", se.build_h3_prompt("full", "scene", "", pose, {**char, "head": "两只黑色角"}, closeup=True))
        self.assertIn("两只黑色角", se.build_h3_prompt("full", "scene", "", pose, {**char, "head": "两只黑色角"}))
        self.assertIn("No wink", se.build_h3_prompt("full", "scene", "换成她", pose, char))
        self.assertEqual([se.expr_mode(t) for t in ("换成她", "换成她，保留原表情", "换成她，表情不变", "换成她，表情开心一点")], ["char", "scene", "scene", "char"])
        self.assertEqual(se.expr_mode("换成她", "scene"), "scene")

    def test_counts_are_exact(self):
        p = se.build_h3_prompt("full", "scene", "", {"people": 1}, {"head": "头顶有两根黑色带黄色尖端的角", "hair": "后面的头发编成1条麻花辫"})
        self.assertIn("never a third", p)
        self.assertIn("never a second", p)
        self.assertNotIn("never", se.build_h3_prompt("full", "scene", "", {"people": 1}, {"head": "黑色蝴蝶结", "hair": ""}))

    def test_bun_level_from_boxes(self):
        p = os.path.join(tempfile.mkdtemp(), "a.png")
        Image.new("RGB", (600, 800), "white").save(p)
        got = lambda y: se.read_bun_level(p, [300, 100, 600, 300], lambda *a: {"buns": [[280, y, 400, y + 180]], "eyes": [[400, 656, 483, 720]], "head": [283, 340, 777, 870]})
        self.assertEqual([got(683), got(590), got(250)], ["low", "side", "top"])
        self.assertEqual(se.read_bun_level(p, [300, 100, 600, 300], lambda *a: {}), "")
        self.assertIn("behind each ear", se._bun_text(2, "low"))
        self.assertIn("照<image2>", se._bun_text(2, ""))

    def test_eye_state(self):
        p = os.path.join(tempfile.mkdtemp(), "a.png")
        Image.new("RGB", (600, 800), "white").save(p)
        for l, r, want in (("睁开", "闭上", "只眨画面右边"), ("半闭", "半闭", "都半睁"), ("看不见", "看不见", "都看不见"), ("睁开", "看不见", "")):
            got = se.read_eyes(p, [300, 100, 600, 300], lambda *a: {"left_eye": l, "right_eye": r})
            self.assertTrue(got.startswith(want) if want == "" else want in got, got)
        self.assertEqual(se.read_eyes(p, [300, 100, 600, 300], lambda *a: {}), "")

    def test_hidden_eyes_drop_eye_colour(self):
        pose, char = {"people": 1, "eyes": se.HIDDEN_EYES}, {"eyes": "蓝色"}
        h3 = se.build_h3_prompt("full", "scene", "", pose, char)
        self.assertIn("draw no visible eye", h3)
        self.assertNotIn("irises", h3)
        self.assertNotIn("虹膜", se.build_head_prompt("", pose, char))
        unsure = se.build_h3_prompt("full", "scene", "", {"people": 1, "eyes": ""}, char)
        self.assertIn("blue irises", unsure)
        self.assertNotIn("draw no visible eye", unsure)

    def test_prompt_eye_colour(self):
        self.assertIn("虹膜必须是绿色", se.build_head_prompt("换成她", {"people": 1}, {"eyes": "绿色"}))


class Prompt(unittest.TestCase):
    def test_reader_prompts_have_no_concrete_examples(self):
        for text in (se.POSE_SYSTEM, se.CHAR_SYSTEM):
            for word in ("例如", "比如", "衣架", "T恤", "拉环", "丸子头"):
                self.assertNotIn(word, text)

    def test_multi_person_keeps_others(self):
        pose = {"people": 2, "target": "左侧被抱着的人", "others": "右侧站着的抱人者"}
        p = se.build_swap_prompt("outfit", "scene", "换成她", pose)
        self.assertIn("右侧站着的抱人者", p)
        self.assertIn("原样保留", p)
        self.assertNotIn("单人", p)

    def test_outfit_text_only_when_changing_clothes(self):
        char = {"outfit": "白衬衫黑长裤"}
        self.assertIn("白衬衫黑长裤", se.build_swap_prompt("full", "scene", char=char))
        self.assertNotIn("白衬衫黑长裤", se.build_swap_prompt("outfit", "scene", char=char))

    def test_character_reading_is_cleaned(self):
        self.pic = os.path.join(tempfile.mkdtemp(), "c.png")
        Image.new("RGB", (600, 800), "white").save(self.pic)
        base = {"ok": True, "is_sheet": True, "face_box": [100, 100, 250, 250], "head": "无"}
        body = se.read_character(self.pic, lambda *a: {**base, "body_box": [80, 80, 260, 950], "outfit": "白衬衫；腰部系黄色腰带；袜子：未知；帽子：无", "head": "红色长发，单马尾"})
        head = se.read_character(self.pic, lambda *a: {**base, "body_box": None, "outfit": "黑鞋"})
        self.assertEqual((body["outfit"], body["head"], head["outfit"]), ("白衬衫", "", ""))
        self.assertEqual((se.pick_reference(body, "full")[0], se.pick_reference(body, "outfit")[0], se.pick_reference(head, "full")[0]), ("body", "face", "face"))
        self.assertLess(body["face_box"][1], 10)
        self.assertGreater(head["face_box"][1], 75)

    def test_action_and_reference_wording(self):
        pose, char = {"people": 1, "target": "x", "action": "骑着猫举拳"}, {"outfit": "白衬衫"}
        full = se.build_swap_prompt("full", "scene", "", pose, char, "body")
        self.assertIn("动作必须照<image1>：骑着猫举拳", full)
        self.assertIn("全身改穿<image3>", full)
        self.assertNotIn("骑着猫举拳", se.build_swap_prompt("outfit", "scene", "", pose, char, "face"))

    def test_plan_failure_still_builds(self):
        self.assertIn("<image2>", se.build_swap_prompt("full", "scene"))


class Repair(unittest.TestCase):
    def run_check(self, reply):
        fn = "t.png"
        Image.new("RGB", (600, 800), "white").save(os.path.join(ss.OUT_DIR, fn))
        before = se.file_sha(os.path.join(ss.OUT_DIR, fn))
        with mock.patch.object(ss, "_ensure_vlm", return_value=True), mock.patch.object(ss, "COMFY_DIR", tempfile.mkdtemp()) as cd, \
                mock.patch.object(ss, "_vlm_caller", return_value=lambda *a: reply), mock.patch.object(ss, "comfy_request") as cr, \
                mock.patch.object(ss, "ensure_comfy_started") as start:
            os.makedirs(os.path.join(ss.COMFY_DIR, "input"))
            ss.run_vision_repair_existing(fn)
            cr.assert_not_called()
            start.assert_not_called()
        self.assertEqual(before, se.file_sha(os.path.join(ss.OUT_DIR, fn)))
        self.assertFalse(ss.STATE["busy"])
        return ss.STATE["check"]["status"], ss.STATE["last_file"]

    def test_perfect_image_never_calls_engine(self):
        self.assertEqual(self.run_check({"ok": True, "suspects": []}), ("pass", "t.png"))

    def test_bad_report_is_not_pass(self):
        self.assertEqual(self.run_check({"ok": True})[0], "unsure")


class Pipeline(unittest.TestCase):
    def test_empty_output_is_error(self):
        with self.assertRaises(RuntimeError):
            ss._first_output({"outputs": {}})

    def test_missing_reference_is_error(self):
        with mock.patch.object(ss, "ensure_comfy_started", return_value=True):
            with self.assertRaises(RuntimeError):
                ss._run_comfy_batch("qwen_omni", "p", "", "sq", 1, 0, ref_rel="没有.png")

    def test_job_is_json_safe_workflow_has_three_refs(self):
        wf = ss.build_workflow("qwen_omni", "p", "n", 1024, 1024, 1, 26, 4.0, ref_input_name="a.png", char_input_name="b.png", extra_input_name="c.png")
        json.dumps(wf)
        self.assertEqual(wf["8"]["inputs"]["images.image_3"], ["22", 0])


class HeldProps(unittest.TestCase):
    def test_partial_cache_distinguishes_pose_instruction(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "pose.png")
            Image.new("RGB", (8, 8)).save(path)
            cache = os.path.join(folder, "cache.json")
            key, _ = se.plan_keys(path, path, "left")
            pose = {"action": "举着衣架"}
            se.cached(cache, key, lambda: pose)
            self.assertEqual(se.cached_swap_parts(path, path, "left", cache), (pose, None))
            self.assertEqual(se.cached_swap_parts(path, path, "right", cache), (None, None))

    def test_character_sheet_timeout(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(ss.prompt_harness, "_urlopen", side_effect=TimeoutError) as op:
            path = os.path.join(folder, "sheet.png")
            Image.new("RGB", (8, 8)).save(path)
            for side, expected in [(1280, 240), (640, 120)]:
                with self.assertRaises(TimeoutError):
                    ss.prompt_harness._call_local_vlm_json([path], "s", "u", max_side=side)
                self.assertEqual(op.call_args.kwargs["timeout"], expected)

    def test_progress_uses_real_h3_input_instead_of_square_preset(self):
        with mock.patch.multiple(ss, ensure_comfy_started=lambda: True,
                                 _h3_swap_files=lambda: {"ok": True},
                                 _stage_swap_inputs=lambda *a, **kw: ("a", "b", None, None, None),
                                 _resolve_ref_abs_path=lambda name: None,
                                 _input_size=lambda name: (1088, 1856),
                                 build_h3_swap_workflow=lambda *a: {},
                                 comfy_request=lambda *a, **kw: {},
                                 STATE=ss.STATE.copy()):
            with self.assertRaisesRegex(RuntimeError, "提交失败"):
                ss._run_comfy_batch("qwen_omni", "p", "", "sq", 1, 0,
                                    ref_rel="a", char_ref_rel="b", ref_mode="swap_char",
                                    route_meta={"reason": "按通用要求生成"}, h3_swap=True)
            self.assertIn("1088×1856", ss.STATE["route_info"]["size_label"])
            self.assertIn("H3", ss.STATE["route_info"]["target_name"])
            self.assertIn("读图不完整", ss.STATE["msg"])

    def test_h3_outfit_does_not_remove_held_clothing(self):
        action = "双手举着带衣架的短袖"
        prompt = se.build_h3_prompt("full", "scene", pose={"people": 1, "action": action})
        self.assertIn(action, prompt)
        self.assertIn("garments WORN", prompt)
        self.assertIn("hangers", prompt)

    def test_h3_avoids_uncertain_action_in_group(self):
        prompt = se.build_h3_prompt("full", "scene", pose={"people": 2, "action": "手持未知物品"})
        self.assertNotIn("手持未知物品", prompt)


class EngineStart(unittest.TestCase):
    def test_slow_vision_start(self):
        proc = mock.Mock()
        proc.poll.return_value = None
        with mock.patch.object(ss, "_LLM_PROC", None), \
             mock.patch.object(ss.os.path, "isfile", return_value=True), \
             mock.patch.object(ss.subprocess, "Popen", return_value=proc), \
             mock.patch.object(ss.time, "sleep"), \
             mock.patch.object(ss, "CANCEL_EVENT", mock.Mock(is_set=lambda: False)), \
             mock.patch.object(ss.prompt_harness, "list_local_models", side_effect=[{"ok": False}] * 50 + [{"ok": True}]):
            self.assertTrue(ss.ensure_local_llm_started(None))

    def test_vision_process_exited(self):
        proc = mock.Mock()
        proc.poll.return_value = 1
        with mock.patch.object(ss, "_LLM_PROC", None), \
             mock.patch.object(ss.os.path, "isfile", return_value=True), \
             mock.patch.object(ss.subprocess, "Popen", return_value=proc), \
             mock.patch.object(ss.time, "sleep") as sleep, \
             mock.patch.object(ss.prompt_harness, "list_local_models", return_value={"ok": False}):
            self.assertFalse(ss.ensure_local_llm_started(None))
            sleep.assert_not_called()

    def test_backend_never_opens_a_browser(self):
        with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "simple_studio.py"), encoding="utf-8") as f:
            src = f.read()
        self.assertIn('"--disable-auto-launch"', src)


class ReferenceOnly(unittest.TestCase):
    def test_people_count(self):
        for text, n in (("这个女孩和一个银发女孩在咖啡馆聊天", 2), ("她和一个骑士、一个法师一起打怪", 0), ("三个人在海边", 3),
                        ("她一个人坐在窗边", 1), ("这个人走在人群里", 0), ("穿红色礼服站在雨夜街头", 0), ("这个角色跟一位老人下棋", 2), ("她和一个杯子合影", 0)):
            with self.subTest(text=text):
                self.assertEqual(se.people_count(text), n)

    def test_adult_text(self):
        self.assertTrue(se.is_adult("她全裸站着"))
        for text in ("两个人在咖啡馆聊天", "穿着泳装在海边跑步", "小猫舔牛奶", "Sussex 的海边"):
            self.assertFalse(se.is_adult(text), text)

    def test_prompt(self):
        p = se.build_ref_prompt("这个女孩和一个银发女孩在咖啡馆聊天")
        self.assertIn("exactly 2 people", p)
        self.assertIn("not a picture to edit", p)
        self.assertIn("completely new pose", p)
        self.assertIn("do not copy its clothes", se.build_ref_prompt("站在海边", "face"))

    def test_h3_workflow_is_a_new_picture(self):
        files = {"diffusion_models": "d", "text_encoders": "t", "vae": "v", "loras": "l"}
        wf = ss.build_h3_ref_workflow(files, "p", "a.png", 1664, 1152, 5)
        self.assertEqual((wf["7"]["inputs"]["width"], wf["7"]["inputs"]["height"]), (1664, 1152))
        self.assertNotIn("images.image_2", wf["7"]["inputs"])
        self.assertNotIn("LoraLoaderModelOnly", [n["class_type"] for n in wf.values()])
        for node in wf.values():
            for v in node["inputs"].values():
                if isinstance(v, list):
                    self.assertIn(v[0], wf)

    def test_qwen_fallback_uses_its_own_canvas(self):
        wf = ss.build_workflow("qwen21", "p", "", 1216, 832, 5, 26, 4.0, ref_input_name="a.png", ref_mode="ref_new")
        src = wf[wf["9"]["inputs"]["latent_image"][0]]
        self.assertEqual(src["class_type"], "EmptyLatentImage")
        self.assertIn("images.image_1", wf["8"]["inputs"])

    def test_busy_engine_is_not_a_failure(self):
        with mock.patch.object(ss, "comfy_request", side_effect=[TimeoutError("timed out"), {"x": 1}]):
            self.assertEqual(ss.poll_history("x"), {})
            self.assertEqual(ss.poll_history("x"), {"x": 1})
        with mock.patch.object(ss, "comfy_request", side_effect=TimeoutError("timed out")), \
             mock.patch.object(ss.time, "time", side_effect=[0, 0, 5, 700]):
            ss.poll_history("y")
            with self.assertRaises(RuntimeError):
                ss.poll_history("y")

    def test_h3_ref_works_without_swap_lora(self):
        base_only = {"diffusion_models": "d", "text_encoders": "t", "vae": "v"}
        wf = ss.build_h3_ref_workflow(base_only, "p", "a.png", 1024, 1536, 7)
        self.assertEqual(wf["9"]["inputs"]["model"], ["3", 0])
        self.assertNotIn("LoraLoaderModelOnly", [n["class_type"] for n in wf.values()])
        with tempfile.TemporaryDirectory() as d:
            for sub, fn in (("diffusion_models", "minimax_h3_image_pruned_w4a8.safetensors"),
                            ("text_encoders", "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"),
                            ("vae", "minimax_h3_image_vae_fp16.safetensors")):
                os.makedirs(os.path.join(d, "models", sub), exist_ok=True)
                open(os.path.join(d, "models", sub, fn), "wb").close()
            with mock.patch.object(ss, "COMFY_DIR", d):
                self.assertIsNotNone(ss._h3_base_files())
                self.assertIsNone(ss._h3_swap_files())

    def test_ref_new_adult_falls_back_to_qwen_omni(self):
        ref_path = os.path.join(ss.OUT_DIR, "ref_person.png")
        Image.new("RGB", (512, 512), "white").save(ref_path)
        captured = {}
        def fake_batch(target, prompt, neg, size_id, batch, t0, **kw):
            captured.update({"target": target, "prompt": prompt, **kw})
        with mock.patch.object(ss, "_has_qwen_omni_stack", return_value=True), \
             mock.patch.object(ss, "_h3_base_files", return_value={"diffusion_models": "d", "text_encoders": "t", "vae": "v"}), \
             mock.patch.object(ss, "scan_local_loras", return_value=[]), \
             mock.patch.object(ss, "_run_comfy_batch", side_effect=fake_batch):
            ss.run_smart_job({
                "prompt": "她全裸站在窗边",
                "ref_file": "ref_person.png",
                "ref_mode": "ref_new",
                "llm_provider": "direct",
                "model": "auto",
            })
        self.assertFalse(captured["h3_swap"])
        self.assertTrue(captured["use_omni_lora"])
        self.assertEqual(captured["target"], "qwen_omni")
        self.assertIn("本地无限制链路", captured["route_meta"]["reason"])


class V133Upgrades(unittest.TestCase):
    def test_read_character_merges_eyes_and_expression_once(self):
        p = os.path.join(tempfile.mkdtemp(), "sheet.png")
        Image.new("RGB", (600, 800), "white").save(p)
        calls = []
        progress = []
        def vlm(paths, system, *a):
            calls.append(system)
            if system == se.CHAR_SYSTEM:
                return {"ok": True, "is_sheet": False, "face_box": [100, 100, 300, 300], "eyes": "蓝色", "head": "无", "outfit": ""}
            if system == se.FACE_DETAIL_SYSTEM:
                return {"left_eye": "睁开", "right_eye": "睁开", "mouth": "嘴角微微上扬", "mood": "温柔"}
            return {}
        out = se.read_character(p, vlm, on_progress=progress.append)
        self.assertEqual(calls, [se.CHAR_SYSTEM, se.FACE_DETAIL_SYSTEM])
        self.assertIn("都睁开", out["eye_state"])
        self.assertEqual(out["expression"], "嘴角微微上扬，温柔")
        self.assertGreaterEqual(len(progress), 2)

    def test_health_report_includes_h3_and_version_13_3(self):
        with mock.patch.object(ss, "comfy_alive", return_value=False), \
             mock.patch.object(ss.prompt_harness, "list_local_models", return_value={"ok": False}), \
             mock.patch.object(ss, "_h3_base_files", return_value={"diffusion_models": "d", "text_encoders": "t", "vae": "v"}), \
             mock.patch.object(ss, "_h3_swap_files", return_value=None):
            rep = ss.get_health_report()
        self.assertEqual(rep["version"], "13.3")
        self.assertTrue(rep["h3_base_ready"])
        self.assertFalse(rep["h3_swap_ready"])
        h3_tool = next(t for t in rep["tools"] if t["id"] == "h3_image")
        self.assertTrue(h3_tool["ready"])
        self.assertIn("只当参考可用", h3_tool["note"])

    def test_candid_realism_still_and_video(self):
        # 1) 静图中文：注入冷暖反差与反影棚精修，绝不含视频糊图词
        p_zh, n_zh = ph.apply_candid_realism("夜晚街头的年轻女孩", "", target="qwen_omni", user_text="夜晚街头的年轻女孩", enabled=True)
        self.assertIn("冷暖色温反差", p_zh)
        self.assertIn("过度磨皮", n_zh)
        for bad in ("720p", "滚动快门", "压缩块", "动态拖影", "失焦"):
            self.assertNotIn(bad, p_zh)
        # 2) 静图英文：注入光学抓拍，不注入视频词
        p_en, n_en = ph.apply_candid_realism("young woman on a night street", "", target="realvisxl", user_text="夜晚街头的女孩", enabled=True)
        self.assertIn("warm-cool shadow contrast", p_en)
        self.assertIn("glossy HDR", n_en)
        self.assertNotIn("rolling shutter", p_en.lower())
        # 3) 二次元模型与二次元提示词自动跳过
        p_ani, _ = ph.apply_candid_realism("1girl, silver hair", "", target="wai_il", user_text="银发女孩", enabled=True)
        self.assertEqual(p_ani, "1girl, silver hair")
        p_ani2, _ = ph.apply_candid_realism("二次元银发少女站在樱花树下", "", target="qwen_omni", user_text="二次元银发少女", enabled=True)
        self.assertEqual(p_ani2, "二次元银发少女站在樱花树下")
        # 4) H3 视频系统词包含反影棚精修与防乱码音频约束
        h3_sys = ph._system_prompt_for("h3_video")
        self.assertIn("focus breathing", h3_sys)
        self.assertIn("no gibberish speech", h3_sys)


if __name__ == "__main__":
    unittest.main()
