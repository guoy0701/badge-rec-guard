import datetime as dt
import json
import os
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import badge_rec_guard as b  # noqa: E402

EX = os.path.join(ROOT, "examples")

# 测试用号码在运行时拼出来，仓库里不出现完整的连续号码
PHONE = "139" + "1234" + "5678"
ID_BASE = "990000" + "19900101" + "001"
ID_NO = ID_BASE + [c for c in "0123456789X" if b.id_checksum_ok(ID_BASE + c)][0]
CARD = "6222" + "0200" + "0000" + "0007"


def read(p):
    with open(p, encoding="utf-8") as f:
        return f.read()


def red(text, **kw):
    return b.Redactor(**kw).redact(text)[0]


class RedactTest(unittest.TestCase):
    def test_phone_plain_and_spaced(self):
        self.assertEqual(red("电话" + PHONE), "电话[手机号]")
        self.assertEqual(red("电话 %s %s %s 谢谢" % (PHONE[:3], PHONE[3:7], PHONE[7:])), "电话 [手机号] 谢谢")
        self.assertEqual(red("+86 " + PHONE), "[手机号]")

    def test_phone_spoken_chinese(self):
        spoken = "".join("零幺二三四五六七八九"[int(c)] for c in PHONE)
        self.assertEqual(red("号码是" + spoken), "号码是[手机号]")

    def test_id_and_card(self):
        self.assertEqual(red("身份证" + ID_NO), "身份证[身份证]")
        self.assertEqual(red("卡号 %s %s %s %s" % (CARD[:4], CARD[4:8], CARD[8:12], CARD[12:])), "卡号 [银行卡]")

    def test_id_checksum(self):
        self.assertTrue(b.id_checksum_ok(ID_NO))
        bad = ID_NO[:-1] + ("0" if ID_NO[-1] != "0" else "1")
        self.assertFalse(b.id_checksum_ok(bad))
        self.assertEqual(red(bad), "[证件号]")

    def test_plate_email_wechat(self):
        self.assertEqual(red("车牌粤B·D12345"), "车牌[车牌]")
        self.assertEqual(red("京A88K66的车"), "[车牌]的车")
        self.assertEqual(red("发到 a.b@example.com"), "发到 [邮箱]")
        self.assertEqual(red("微信号是 abc_driver88"), "微信号是 [社交账号]")
        self.assertEqual(red("加我vx：tea_lover1"), "加我vx：[社交账号]")

    def test_address_and_name(self):
        self.assertEqual(red("送到3号楼2单元501"), "送到[门牌]")
        self.assertEqual(red("我住在海滨路88号，周末来"), "我住在[门牌]，周末来")
        self.assertEqual(red("我叫王小明。"), "我叫[姓名]。")
        self.assertEqual(red("生日是5月20日"), "生日是[生日]")

    def test_short_numbers_kept(self):
        self.assertEqual(red("两杯，三分糖，30元，第2杯半价"), "两杯，三分糖，30元，第2杯半价")
        self.assertEqual(red("订单号 20261210001"), "订单号 [长数字]")
        self.assertEqual(red("订单号 20261210001", keep_long_numbers=True), "订单号 20261210001")

    def test_sensitive_flag_and_mask(self):
        t, topics = b.Redactor().redact("我老婆怀孕了")
        self.assertEqual(t, "我老婆怀孕了")
        self.assertEqual(topics, ["医疗健康"])
        self.assertTrue(red("我老婆怀孕了", mask_sensitive=True).startswith("[敏感话题已隐去"))

    def test_counts_no_original(self):
        rd = b.Redactor()
        rd.redact("电话" + PHONE + "，我叫王小明")
        self.assertEqual(rd.counts, {"手机号": 1, "姓名": 1})
        self.assertNotIn(PHONE, json.dumps(rd.counts, ensure_ascii=False))


class LoadTest(unittest.TestCase):
    def test_txt(self):
        segs = b.load_transcript(os.path.join(EX, "milktea_ok.txt"))
        self.assertEqual(len(segs), 9)
        self.assertEqual(segs[0]["spk"], "店员")
        self.assertEqual(segs[2]["start"], 7.0)

    def test_srt(self):
        segs = b.load_transcript(os.path.join(EX, "milktea_refuse.srt"))
        self.assertEqual(len(segs), 6)
        self.assertEqual(segs[1]["spk"], "顾客")
        self.assertAlmostEqual(segs[1]["start"], 3.5)

    def test_funasr_ms(self):
        segs = b.load_transcript(os.path.join(EX, "car4s_funasr.json"))
        self.assertEqual(len(segs), 9)
        self.assertAlmostEqual(segs[1]["start"], 3.6)

    def test_csv_gbk(self):
        d = tempfile.mkdtemp()
        try:
            p = os.path.join(d, "a.csv")
            with open(p, "w", encoding="gb18030", newline="") as f:
                f.write("角色,开始,内容\n店员,0,您好欢迎光临\n顾客,2,来一杯\n")
            segs = b.load_transcript(p)
            self.assertEqual([s["spk"] for s in segs], ["店员", "顾客"])
        finally:
            shutil.rmtree(d)

    def test_auto_roles(self):
        segs = b.load_transcript(os.path.join(EX, "car4s_funasr.json"))
        how = b.assign_roles(segs)
        self.assertIn("说话人 0", how)
        self.assertEqual(segs[0]["role"], "staff")
        self.assertEqual(segs[1]["role"], "customer")


class OptoutTest(unittest.TestCase):
    def _segs(self, lines):
        segs = [b._seg(spk, t) for spk, t in lines]
        for i, s in enumerate(segs):
            s["i"] = i
        b.assign_roles(segs)
        return segs

    def test_refuse_all(self):
        segs = b.load_transcript(os.path.join(EX, "milktea_refuse.srt"))
        b.assign_roles(segs)
        o = b.detect_optout(segs)
        self.assertEqual(o["refusals"], [3])
        self.assertEqual(o["queries"], [1])
        self.assertEqual(o["staff_turned_off"], [4])
        self.assertEqual(o["staff_notice"], [2])
        self.assertEqual(len(o["delete"]), 6)
        self.assertEqual(b.detect_optout(segs, "after")["delete"], [3, 4, 5])

    def test_variants(self):
        for t in ["别给我录", "把录音关掉", "删了刚才的录音", "谁让你录的", "不要录音好吗", "关一下你的工牌"]:
            segs = self._segs([("店员", "您好"), ("顾客", t)])
            self.assertEqual(b.detect_optout(segs)["refusals"], [1], t)

    def test_no_false_alarm(self):
        segs = self._segs([("店员", "您好，关于会员活动给您介绍一下"), ("顾客", "录取通知书下来了，来杯庆祝一下"),
                           ("顾客", "我不要冰")])
        o = b.detect_optout(segs)
        self.assertEqual(o["refusals"], [])
        self.assertEqual(o["queries"], [])


class ScoreTest(unittest.TestCase):
    def test_default_rules(self):
        segs = b.load_transcript(os.path.join(EX, "car4s_funasr.json"))
        b.assign_roles(segs)
        rsegs, _ = b.redact_segments(segs)
        total, full, detail = b.score_segments(rsegs, b.DEFAULT_RULES)
        self.assertEqual(full, 100)
        d = {x["id"]: x for x in detail}
        self.assertFalse(d["notice"]["ok"])
        self.assertFalse(d["forbid"]["ok"])
        self.assertEqual(d["forbid"]["evidence"][0]["i"], 2)
        self.assertTrue(d["need"]["ok"])
        self.assertEqual(total, 75)

    def test_custom_rules(self):
        segs = b.load_transcript(os.path.join(EX, "milktea_ok.txt"))
        b.assign_roles(segs)
        rules = b.load_rules(os.path.join(EX, "rules_milktea.json"))
        total, full, detail = b.score_segments(segs, rules)
        self.assertEqual((total, full), (100, 100))

    def test_within_first(self):
        segs = [b._seg("店员", t) for t in ["来一杯", "嗯", "好", "嗯", "您好"]]
        for i, s in enumerate(segs):
            s["i"] = i
        b.assign_roles(segs)
        rules = {"items": [{"id": "g", "name": "问候", "who": "staff", "any": ["您好"], "within_first": 3, "weight": 10}]}
        self.assertEqual(b.score_segments(segs, rules)[0], 0)


class CliTest(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.d)

    def test_run_outputs(self):
        out = os.path.join(self.d, "o")
        rc = b.main(["run", EX, "--out-dir", out])
        self.assertEqual(rc, 2)  # 有顾客拒绝录音
        names = sorted(os.listdir(out))
        self.assertIn("summary.csv", names)
        self.assertIn("milktea_ok.llm_prompt.txt", names)
        self.assertNotIn("milktea_refuse.llm_prompt.txt", names)
        rep = read(os.path.join(out, "milktea_refuse.report.md"))
        self.assertIn("不质检", rep)
        self.assertNotIn("杨枝甘露", rep)
        with open(os.path.join(out, "milktea_refuse.redacted.json"), encoding="utf-8") as f:
            self.assertEqual(json.load(f), [])
        prompt = read(os.path.join(out, "car4s_funasr.llm_prompt.txt"))
        self.assertNotIn("abc_driver88", prompt)
        self.assertNotIn("example.com", prompt)

    def test_kit(self):
        p = os.path.join(self.d, "kit.md")
        b.main(["kit", "--store", "示例店", "--voiceprint", "yes", "--minors", "--retention", "365", "-o", p])
        t = read(p)
        for k in ["附录E", "第二十九条", "第三十一条", "180 天", "GB/T 45574", "劳动合同法第四条"]:
            self.assertIn(k, t)
        p2 = os.path.join(self.d, "kit2.md")
        b.main(["kit", "--store", "示例店", "-o", p2])
        self.assertNotIn("第二十九条、第五十五条", read(p2))

    def test_purge(self):
        today = dt.date(2026, 12, 10)
        for n in ["rec_20261101_a.wav", "rec_2026-12-05.json", "notes.docx"]:
            open(os.path.join(self.d, n), "w").close()
        old = os.path.join(self.d, "nodate.mp3")
        open(old, "w").close()
        ts = dt.datetime(2026, 9, 1).timestamp()
        os.utime(old, (ts, ts))
        rows = b.find_expired(self.d, 30, today)
        got = sorted(os.path.basename(r["path"]) for r in rows)
        self.assertEqual(got, ["nodate.mp3", "rec_20261101_a.wav"])


if __name__ == "__main__":
    unittest.main()
