#!/usr/bin/env python3
"""badge-rec-guard：门店 AI 录音工牌转写稿“先脱敏、再质检”的小工具。

子命令：
  redact  转写稿脱敏（手机号、身份证、银行卡、车牌、邮箱、微信/QQ、门牌、姓名、生日），敏感话题打标
  optout  找出顾客拒绝录音/质疑录音的地方，列出要删除的片段
  score   按话术清单打分，每一项都给出原句证据（已脱敏）
  run     redact + optout + score 一次做完，出 Markdown 报告和可直接交给大模型的脱敏稿
  kit     生成告知牌文案、店员告知书、合规自查清单（依据 GB/T 42574-2023 附录E、GB/T 45574-2025 等）
  purge   按保存期限列出（可选删除）过期的录音/转写文件

纯标准库，Python 3.9+，不联网、不调用任何模型或厂商接口。
"""
import argparse
import csv
import datetime as _dt
import io
import json
import os
import re
import sys

__version__ = "0.1.0"

# ---------------------------------------------------------------- 读转写稿

_TS = r"(\d{1,2}:)?\d{1,2}:\d{2}(?:[.,]\d{1,3})?"
_ROLE_PREFIX = re.compile(r"^\s*(?:\[(?P<ts>[^\]]+)\]\s*)?(?P<spk>[^\s:：\[\]]{1,12})\s*[:：]\s*(?P<text>.*)$")


def _parse_ts(s):
    """'00:01:02,500' / '1:02' / '62.5' / 62500(ms) -> 秒(float)，失败返回 None。"""
    if s is None or s == "":
        return None
    if isinstance(s, (int, float)):
        return float(s)
    s = str(s).strip().replace(",", ".")
    if re.fullmatch(r"\d+(\.\d+)?", s):
        return float(s)
    parts = s.split(":")
    try:
        parts = [float(p) for p in parts]
    except ValueError:
        return None
    sec = 0.0
    for p in parts:
        sec = sec * 60 + p
    return sec


def _seg(spk, text, start=None, end=None):
    return {"spk": "" if spk is None else str(spk).strip(), "text": (text or "").strip(),
            "start": start, "end": end}


def _from_json(obj):
    """支持：段落列表；FunASR 的 sentence_info；[{key, sentence_info}]；{segments:[...]}（Whisper 风格）。"""
    if isinstance(obj, dict):
        for k in ("sentence_info", "segments", "sentences", "utterances", "data"):
            if isinstance(obj.get(k), list):
                return _from_json(obj[k])
        if "text" in obj:
            return [_seg(obj.get("spk"), obj["text"])]
        return []
    out = []
    ms = False
    for it in obj:
        if isinstance(it, dict) and isinstance(it.get("sentence_info"), list):
            out.extend(_from_json(it["sentence_info"]))
            continue
        if not isinstance(it, dict):
            continue
        st = it.get("start", it.get("begin", it.get("start_time")))
        en = it.get("end", it.get("end_time"))
        out.append(_seg(it.get("spk", it.get("speaker", it.get("role", it.get("角色")))),
                        it.get("text", it.get("sentence", it.get("内容", ""))),
                        _parse_ts(st), _parse_ts(en)))
    # FunASR 的 start/end 是毫秒；整段都是大整数时按毫秒换算
    ends = [s["end"] for s in out if s["end"] is not None]
    if ends and max(ends) > 20000 and all(float(e).is_integer() for e in ends):
        ms = True
    if ms:
        for s in out:
            if s["start"] is not None:
                s["start"] /= 1000.0
            if s["end"] is not None:
                s["end"] /= 1000.0
    return out


def _from_srt(txt):
    out = []
    for block in re.split(r"\n\s*\n", txt.strip()):
        lines = [l for l in block.splitlines() if l.strip()]
        if not lines:
            continue
        if re.fullmatch(r"\d+", lines[0].strip()):
            lines = lines[1:]
        if not lines:
            continue
        m = re.match(r"\s*(" + _TS + r")\s*-->\s*(" + _TS + r")", lines[0])
        st = en = None
        if m:
            st, en = _parse_ts(m.group(1)), _parse_ts(m.group(3))
            lines = lines[1:]
        text = " ".join(lines)
        rm = _ROLE_PREFIX.match(text)
        if rm:
            out.append(_seg(rm.group("spk"), rm.group("text"), st, en))
        else:
            out.append(_seg("", text, st, en))
    return out


def _from_txt(txt):
    out = []
    for line in txt.splitlines():
        if not line.strip():
            continue
        m = _ROLE_PREFIX.match(line)
        if m:
            out.append(_seg(m.group("spk"), m.group("text"), _parse_ts(m.group("ts"))))
        else:
            out.append(_seg("", line))
    return out


def _from_csv(txt):
    rd = csv.DictReader(io.StringIO(txt))
    out = []
    for r in rd:
        g = {k.strip().lower(): (v or "") for k, v in r.items() if k}
        spk = g.get("spk") or g.get("speaker") or g.get("role") or g.get("角色") or g.get("说话人") or ""
        text = g.get("text") or g.get("内容") or g.get("文本") or g.get("sentence") or ""
        out.append(_seg(spk, text, _parse_ts(g.get("start") or g.get("开始")),
                        _parse_ts(g.get("end") or g.get("结束"))))
    return out


def load_transcript(path):
    with open(path, "rb") as f:
        raw = f.read()
    for enc in ("utf-8-sig", "gb18030"):
        try:
            txt = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    ext = os.path.splitext(path)[1].lower()
    if ext == ".json":
        segs = _from_json(json.loads(txt))
    elif ext == ".jsonl":
        segs = _from_json([json.loads(l) for l in txt.splitlines() if l.strip()])
    elif ext == ".srt":
        segs = _from_srt(txt)
    elif ext == ".csv":
        segs = _from_csv(txt)
    else:
        segs = _from_txt(txt)
    segs = [s for s in segs if s["text"]]
    for i, s in enumerate(segs):
        s["i"] = i
    return segs


# ---------------------------------------------------------------- 店员/顾客

STAFF_HINTS = ["欢迎光临", "您好", "请问", "给您", "帮您", "您看", "我们这款", "我们家", "我们店", "需要什么",
               "扫码", "会员", "这边请", "稍等", "慢走", "活动", "优惠", "试驾", "点单", "要大杯", "加料"]
STAFF_NAMES = {"店员", "员工", "导购", "销售", "顾问", "staff", "agent", "seller", "坐席", "客服", "店长"}
CUSTOMER_NAMES = {"顾客", "客户", "客人", "customer", "client", "用户", "买家"}


def assign_roles(segs, staff_spk=None):
    """给每段加 role: staff / customer / unknown。staff_spk 指定店员的说话人标签（逗号分隔）。"""
    if staff_spk:
        staff = {x.strip() for x in str(staff_spk).split(",")}
        for s in segs:
            s["role"] = "staff" if s["spk"] in staff else ("customer" if s["spk"] else "unknown")
        return "指定"
    spks = {s["spk"] for s in segs}
    if spks <= {""}:
        for s in segs:
            s["role"] = "unknown"
        return "无说话人标签"
    named = False
    for s in segs:
        k = s["spk"].lower()
        if k in STAFF_NAMES or s["spk"] in STAFF_NAMES:
            s["role"] = "staff"; named = True
        elif k in CUSTOMER_NAMES or s["spk"] in CUSTOMER_NAMES:
            s["role"] = "customer"; named = True
        else:
            s["role"] = None
    if named:
        for s in segs:
            if s["role"] is None:
                s["role"] = "unknown"
        return "按标签名"
    # 说话人是 0/1/2 这类编号：店员口头禅最多、且说话段最多的那个算店员
    score = {}
    for s in segs:
        score.setdefault(s["spk"], [0, 0])
        score[s["spk"]][0] += sum(1 for h in STAFF_HINTS if h in s["text"])
        score[s["spk"]][1] += 1
    staff = max(score, key=lambda k: (score[k][0], score[k][1]))
    for s in segs:
        s["role"] = "staff" if s["spk"] == staff else "customer"
    return "自动判断（店员=说话人 %s）" % staff


# ---------------------------------------------------------------- 脱敏

CN_DIGITS = "零〇一二三四五六七八九幺两"
_CN2D = {"零": "0", "〇": "0", "一": "1", "幺": "1", "二": "2", "两": "2", "三": "3", "四": "4",
         "五": "5", "六": "6", "七": "7", "八": "8", "九": "9"}
PROV = "京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼"
SENSITIVE_TOPICS = {
    "医疗健康": ["怀孕", "孕妇", "备孕", "哺乳", "糖尿病", "高血压", "过敏", "抑郁", "住院", "手术", "吃药", "处方", "病历", "体检报告"],
    "金融账户": ["征信", "贷款", "欠款", "逾期", "工资卡", "存款", "负债"],
    "未成年人": ["小学", "初中", "几年级", "我才十", "未成年"],
    "宗教/特定身份": ["信佛", "信教", "残疾证", "残疾人"],
}


def _luhn_ok(num):
    total = 0
    for i, ch in enumerate(reversed(num)):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def id_checksum_ok(s):
    s = s.upper()
    if not re.fullmatch(r"\d{17}[\dX]", s):
        return False
    w = [7, 9, 10, 5, 8, 4, 2, 1, 6, 3, 7, 9, 10, 5, 8, 4, 2]
    total = sum(int(a) * b for a, b in zip(s[:17], w))
    return "10X98765432"[total % 11] == s[17]


class Redactor:
    """把文本里的个人信息换成 [类型]。只记录类型和次数，不保存原值。"""

    def __init__(self, keep_long_numbers=False, mask_sensitive=False):
        self.keep_long = keep_long_numbers
        self.mask_sensitive = mask_sensitive
        self.counts = {}

    def _hit(self, kind):
        self.counts[kind] = self.counts.get(kind, 0) + 1
        return "[%s]" % kind

    def _numbers(self, m):
        raw = m.group(0)
        digits = re.sub(r"[\s-]", "", raw)
        if digits.startswith("+86"):
            digits = digits[3:]
        elif digits.startswith("86") and len(digits) == 13:
            digits = digits[2:]
        n = len(digits)
        if n == 18 and id_checksum_ok(digits):
            return self._hit("身份证")
        if n == 11 and re.fullmatch(r"1[3-9]\d{9}", digits):
            return self._hit("手机号")
        if 16 <= n <= 19 and digits.isdigit() and _luhn_ok(digits):
            return self._hit("银行卡")
        if n == 18 and re.fullmatch(r"\d{17}[\dXx]", digits):
            return self._hit("证件号")
        if re.fullmatch(r"0\d{2,3}\d{7,8}", digits) and n in (10, 11, 12):
            return self._hit("座机")
        if n >= 8 and not self.keep_long:
            return self._hit("长数字")
        return raw

    def _cn_numbers(self, m):
        raw = m.group(0)
        digits = "".join(_CN2D.get(c, "") for c in raw)
        if len(digits) == 11 and digits[0] == "1":
            return self._hit("手机号")
        if len(digits) == 18:
            return self._hit("证件号")
        if len(digits) >= 8 and not self.keep_long:
            return self._hit("长数字")
        return raw

    def redact(self, text):
        t = text
        # 邮箱
        t = re.sub(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", lambda m: self._hit("邮箱"), t)
        # 微信号 / QQ 号（关键词后面的账号）
        t = re.sub(r"(微信号?|威信|vx|VX|Vx|wx|WX|v信|QQ号?|qq号?|扣扣)(\s*(?:号|是|为|:|：|加)?\s*)"
                   r"([A-Za-z][-_A-Za-z0-9]{5,19}|\d{5,12})",
                   lambda m: m.group(1) + m.group(2) + self._hit("社交账号"), t)
        # 车牌（普通、新能源）
        t = re.sub(r"[" + PROV + r"]\s?[A-HJ-NP-Z]\s?[·・]?\s?[A-HJ-NP-Z0-9]{4,5}[A-HJ-NP-Z0-9挂学警港澳]",
                   lambda m: self._hit("车牌"), t)
        # 阿拉伯数字串（手机号/身份证/银行卡/座机/长数字）
        t = re.sub(r"(?<![\dA-Za-z])(?:\+?86[\s-]?)?\d(?:[\s-]?\d){6,22}[Xx]?(?![\dA-Za-z])", self._numbers, t)
        # 中文念出来的数字串（转写常见：“幺三八……”）
        t = re.sub(r"[" + CN_DIGITS + r"](?:[\s，,]?[" + CN_DIGITS + r"]){7,}", self._cn_numbers, t)
        # 门牌：XX路123号、3号楼2单元501、5栋1203室
        t = re.sub(r"(我住在|我家在|住在|送到|寄到|地址是|就在|在|到)?[一-龥]{1,8}?(?:路|街|大道|巷|弄|胡同)\s?\d+\s?号(?:院)?",
                   lambda m: (m.group(1) or "") + self._hit("门牌"), t)
        t = re.sub(r"(?:\d+|[一二三四五六七八九十]+)\s?(?:号楼|栋|幢|座|号院)"
                   r"(?:\s?(?:\d+|[一二三四五六七八九十]+)\s?单元)?(?:\s?\d+\s?(?:室|号|层|楼)|\s?\d{3,4}(?!\d))?",
                   lambda m: self._hit("门牌"), t)
        t = re.sub(r"(?<![\d])\d{3,4}\s?室", lambda m: self._hit("门牌"), t)
        # 姓名：我叫XXX / 我姓X叫XX / 名字是XXX
        t = re.sub(r"(我叫|我的名字是|名字叫|名字是|叫我)([一-龥]{2,3})(?=[，。,.!！?？\s]|$|吧|啊|呀|哈)",
                   lambda m: m.group(1) + self._hit("姓名"), t)
        # 生日
        t = re.sub(r"((?:生日|出生)[^，。,.\d]{0,4})((?:\d{2,4}\s?年\s?)?\d{1,2}\s?月\s?\d{1,2}\s?[日号])",
                   lambda m: m.group(1) + self._hit("生日"), t)
        # 敏感话题：默认只打标，--mask-sensitive 时整句替换
        topics = [k for k, ws in SENSITIVE_TOPICS.items() if any(w in t for w in ws)]
        for k in topics:
            key = "敏感话题:" + k
            self.counts[key] = self.counts.get(key, 0) + 1
        if topics and self.mask_sensitive:
            t = "[敏感话题已隐去:%s]" % "/".join(topics)
        return t, topics


def redact_segments(segs, **kw):
    rd = Redactor(**kw)
    out = []
    for s in segs:
        t, topics = rd.redact(s["text"])
        n = dict(s)
        n["text"] = t
        if topics:
            n["sensitive"] = topics
        out.append(n)
    return out, rd.counts


# ---------------------------------------------------------------- 拒绝录音

OPTOUT_PATTERNS = [
    r"(别|不要|不许|不准|不让|别再|不想被)\s*(给我)?\s*录",
    r"(关|关掉|关了|关一下|停|停掉|停了)\s*(那个|你的|这个)?\s*(录音|工牌|录)",
    r"(把|给我把)?\s*(录音|刚才的录音)\s*(关|删|停|删掉|删了|关掉)",
    r"删(掉|了|除)?\s*(刚才的|我的)?\s*录音",
    r"不同意\s*(被)?\s*录",
    r"(凭什么|谁让你|谁同意)\s*(给我|你)?\s*录",
]
QUERY_PATTERNS = [
    r"(你|你们|这|那)\s*(是|是不是)?\s*在\s*录音",
    r"在\s*录音\s*(吗|嘛|么|啊|呀)",
    r"(录音|录着|录下来)\s*了?\s*(吗|嘛|么)",
    r"是不是\s*(在)?\s*录",
    r"(胸前|衣领|领口|身上|工牌).{0,6}(录音|录)",
    r"(能|会)\s*录音\s*(吗|嘛|么)",
]
STAFF_OFF_PATTERNS = [r"(已经|这就|马上|现在|好的?|行).{0,3}(关|停|删)(掉|了|啦)?(?!于|系|心|注)",
                      r"(关掉|关了|停了|删了|删掉|不录了|摘下来|摘了)"]
NOTICE_PATTERNS = [
    r"(本次|这次|我们|这边|全程|服务|对话|沟通)?.{0,6}(会|将|正在|有|进行)\s*(被)?\s*(全程)?\s*录音",
    r"(工牌|设备|胸牌).{0,6}(有|会|在)\s*录音",
    r"录音.{0,8}(用于|只用于|仅用于).{0,10}(服务|质量|培训)",
]


def detect_optout(segs, scope="all"):
    """返回 dict：拒绝/质疑出现的段、店员是否关停、店员是否口头告知、建议删除的段。"""
    refusals, queries, offs, notices = [], [], [], []
    for s in segs:
        role = s.get("role", "unknown")
        txt = s["text"]
        if role in ("customer", "unknown"):
            if any(re.search(p, txt) for p in OPTOUT_PATTERNS):
                refusals.append(s["i"])
                continue
            if any(re.search(p, txt) for p in QUERY_PATTERNS):
                queries.append(s["i"])
                continue
        if role in ("staff", "unknown"):
            if any(re.search(p, txt) for p in NOTICE_PATTERNS):
                notices.append(s["i"])
            if refusals and s["i"] > refusals[0] and any(re.search(p, txt) for p in STAFF_OFF_PATTERNS):
                offs.append(s["i"])
    delete = []
    if refusals:
        first = refusals[0]
        if scope == "all":
            delete = [s["i"] for s in segs]
        else:  # after：从拒绝那句起往后全删
            delete = [s["i"] for s in segs if s["i"] >= first]
    return {"refusals": refusals, "queries": queries, "staff_turned_off": offs,
            "staff_notice": notices, "delete": delete, "scope": scope}


# ---------------------------------------------------------------- 话术打分

DEFAULT_RULES = {
    "name": "门店销售通用话术（示例，按自己门店改）",
    "items": [
        {"id": "greet", "name": "开场问候", "who": "staff", "any": ["欢迎光临", "您好", "你好", "欢迎"],
         "within_first": 4, "weight": 10},
        {"id": "notice", "name": "口头告知录音", "who": "staff",
         "regex": NOTICE_PATTERNS, "weight": 15,
         "tip": "顾客端靠张贴告示+口头提示；建议开场一句“本次服务全程录音，仅用于服务质量检查”"},
        {"id": "need", "name": "询问需求", "who": "staff",
         "any": ["想看", "需要什么", "需要点什么", "想要什么", "有什么需求", "预算", "用途", "给谁", "平时", "喜欢什么",
                 "几个人", "想喝", "喝点什么", "吃点什么", "来看", "看点什么", "有什么可以帮"],
         "weight": 20},
        {"id": "intro", "name": "介绍卖点/活动", "who": "staff",
         "any": ["这款", "这个", "活动", "优惠", "新品", "推荐", "会员价", "满减", "第二杯"], "weight": 20},
        {"id": "close", "name": "促成/确认", "who": "staff",
         "any": ["要不要", "给您拿", "帮您下单", "扫码", "付款", "开单", "定下来", "试一下", "试驾"], "weight": 15},
        {"id": "bye", "name": "结束语", "who": "staff", "any": ["慢走", "再见", "欢迎再来", "下次见", "拿好"],
         "within_last": 4, "weight": 10},
        {"id": "forbid", "name": "没有说禁用语", "who": "staff", "forbid": [
            "保证赚", "稳赚", "包赚", "百分百有效", "100%有效", "绝对没问题", "全网最低", "全国最低",
            "不买就没了", "最后一台", "治好", "根治", "无副作用", "爱买不买", "你买不起"], "weight": 10},
    ],
}


def load_rules(path):
    if not path:
        return DEFAULT_RULES
    with open(path, "r", encoding="utf-8-sig") as f:
        return json.load(f)


def _fmt_t(sec):
    if sec is None:
        return ""
    sec = int(sec)
    return "%02d:%02d" % (sec // 60, sec % 60) if sec < 3600 else "%d:%02d:%02d" % (sec // 3600, sec % 3600 // 60, sec % 60)


def score_segments(segs, rules):
    """segs 应已脱敏。返回 (总分, 满分, 明细列表)。"""
    total = full = 0
    detail = []
    n = len(segs)
    for it in rules.get("items", []):
        w = it.get("weight", 10)
        full += w
        who = it.get("who", "any")
        pool = [s for s in segs if who == "any" or s.get("role") in (who, "unknown")]
        if it.get("within_first"):
            pool = [s for s in pool if s["i"] < it["within_first"]]
        if it.get("within_last"):
            pool = [s for s in pool if s["i"] >= n - it["within_last"]]
        if "forbid" in it:
            bad = [s for s in pool if any(k in s["text"] for k in it["forbid"])]
            got = 0 if bad else w
            ev = bad
            ok = not bad
        else:
            def hit(s):
                if any(k in s["text"] for k in it.get("any", [])):
                    return True
                if it.get("all") and all(k in s["text"] for k in it["all"]):
                    return True
                return any(re.search(p, s["text"]) for p in it.get("regex", []))
            ev = [s for s in pool if hit(s)]
            ok = bool(ev)
            got = w if ok else 0
        total += got
        detail.append({"id": it.get("id"), "name": it.get("name"), "ok": ok, "got": got, "weight": w,
                       "forbid": "forbid" in it, "tip": it.get("tip", ""),
                       "evidence": [{"i": s["i"], "t": _fmt_t(s.get("start")), "spk": s["spk"], "text": s["text"]}
                                    for s in ev[:3]]})
    return total, full, detail


# ---------------------------------------------------------------- 报告

LLM_PROMPT = """你是门店服务质检员。下面是一段已经脱敏的店员与顾客对话（[手机号][门牌]等是脱敏占位符，不要试图还原）。
请按清单逐项判断店员有没有做到，每一项都必须引用对话里的原句（写出段号 #n），引用不到就判“没做到”，不许编造。
另外单独列出：顾客有没有表示不愿被录音；店员有没有承诺“保证/绝对/最低价”这类话。
清单：
{items}

对话：
{dialog}
"""


def render_dialog(segs):
    lines = []
    for s in segs:
        role = {"staff": "店员", "customer": "顾客"}.get(s.get("role"), s["spk"] or "?")
        lines.append("#%d %s %s：%s" % (s["i"], _fmt_t(s.get("start")), role, s["text"]))
    return "\n".join(lines)


def report_md(name, segs, how, counts, opt, score, kept=None):
    total, full, detail = score
    L = ["# 录音质检报告：%s" % name, "",
         "- 段数：%d；说话人：%s" % (len(segs), how),
         "- 脱敏：" + ("，".join("%s %d 处" % (k, v) for k, v in sorted(counts.items())) if counts else "没发现个人信息"),
         ""]
    L.append("## 一、拒绝录音检查")
    if opt["refusals"]:
        L.append("- **顾客明确拒绝录音**：段 %s。建议删除：%s（%d 段）。"
                 % (", ".join("#%d" % i for i in opt["refusals"]),
                    "整段对话" if opt["scope"] == "all" else "从拒绝那句起往后", len(opt["delete"])))
        L.append("- 店员事后表示已关停：%s" % (", ".join("#%d" % i for i in opt["staff_turned_off"]) or "没有听到"))
    else:
        L.append("- 没有发现顾客明确拒绝录音。")
    if opt["queries"]:
        L.append("- 顾客问过“是不是在录音”：段 %s——店员应当如实回答并说明用途，顾客不愿意就关掉。"
                 % ", ".join("#%d" % i for i in opt["queries"]))
    L.append("- 店员口头告知录音：%s" % (", ".join("#%d" % i for i in opt["staff_notice"]) or "**没有**"))
    L.append("")
    if kept is not None and not kept:
        L.append("## 二、话术得分：不质检")
        L.append("")
        L.append("顾客拒绝录音，整段标记删除，不做话术打分、不生成大模型稿，也不在报告里引用对话内容。")
        L.append("")
        L.append("> 请在工牌后台删除这段原始录音，并把删除记录留档。")
        return "\n".join(L) + "\n"
    if kept is not None and len(kept) < len(segs):
        L.append("> 顾客拒绝之后的 %d 段已排除，下面只按拒绝前的对话打分。" % (len(segs) - len(kept)))
        L.append("")
    L.append("## 二、话术得分：%d / %d" % (total, full))
    L.append("")
    L.append("| 项目 | 结果 | 得分 | 证据（已脱敏） |")
    L.append("|---|---|---|---|")
    for d in detail:
        if d["forbid"]:
            res = "通过" if d["ok"] else "**说了禁用语**"
        else:
            res = "做到" if d["ok"] else "没做到"
        ev = "<br>".join("#%d %s %s" % (e["i"], e["t"], e["text"].replace("|", "｜")) for e in d["evidence"]) or "—"
        if not d["ok"] and d["tip"]:
            ev += "<br>提示：" + d["tip"]
        L.append("| %s | %s | %d/%d | %s |" % (d["name"], res, d["got"], d["weight"], ev))
    sens = [s for s in (segs if kept is None else kept) if s.get("sensitive")]
    if sens:
        L.append("")
        L.append("## 三、涉及敏感话题的段（按最小必要处理，别外传）")
        for s in sens[:20]:
            L.append("- #%d %s：%s" % (s["i"], "/".join(s["sensitive"]), s["text"]))
    L.append("")
    L.append("> 关键词规则只能做初筛；结论要人工复核。原始录音按门店公示的保存期限删除。")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- kit：告知牌 / 告知书 / 自查清单

def kit_md(a):
    store, vendor, days, purpose = a.store, a.vendor or "（工牌厂商名称）", a.retention, a.purpose
    contact = a.contact or "店长或扫描下方二维码"
    vp = a.voiceprint
    L = []
    L.append("# 门店录音工牌合规材料包：%s" % store)
    L.append("")
    L.append("> 由 badge-rec-guard v%s 生成。不是法律意见；条文以官方原文为准。" % __version__)
    L.append("")
    L.append("## 1. 门口/收银台告知牌（短版，A5 以上、醒目位置）")
    L.append("")
    L.append("```")
    L.append("【录音提示】本店员工佩戴的工牌具有录音功能，")
    L.append("服务过程中的对话会被录音，仅用于%s，" % purpose)
    L.append("录音保存 %d 天后自动删除%s。" % (days, "，不做声纹识别、不识别顾客身份" if vp == "no" else ""))
    L.append("如您不希望被录音，请告诉店员，我们会为您关闭。")
    L.append("详细规则：%s" % contact)
    L.append("```")
    L.append("")
    L.append("写法依据：GB/T 42574-2023 附录E 把“商场、店铺、餐饮娱乐场所”列为公共场所，要求“以显著方式”展示处理规则，"
             "即“在醒目位置张贴、播放简短易懂的告知内容，同时告知获取更多相关信息的途径”；E.2 建议写明设备名称、功能、"
             "覆盖范围、信息种类、处理目的、保存期限、行使权利的方式。")
    L.append("")
    L.append("## 2. 二维码详版（扫码页）要点")
    L.append("")
    rows = [
        ("处理者", "%s（门店经营者名称、联系方式）" % store),
        ("设备", "店员佩戴的录音工牌，由 %s 提供，录音范围约为店员身边 1～3 米的对话" % vendor),
        ("收集的信息", "对话录音及其文字转写；转写稿在质检前对手机号、证件号、车牌、地址等做脱敏"),
        ("目的", purpose),
        ("保存期限", "录音 %d 天，到期自动删除；质检结论（不含录音）保存期限另行写明" % days),
        ("委托处理", "%s 按委托合同代为存储/转写，不得用于其他目的（个人信息保护法第二十一条）" % vendor),
        ("声纹/身份识别", "不做" if vp == "no" else "**做**：属于敏感个人信息，须单独同意（第二十九条），见第 4 节风险"),
        ("您的权利", "可以拒绝录音、要求查阅或删除本次录音；联系 %s" % contact),
    ]
    for k, v in rows:
        L.append("- **%s**：%s" % (k, v))
    L.append("")
    L.append("## 3. 店员告知书（入职或上线前签收）")
    L.append("")
    L.append("1. 门店为%s，要求当班店员佩戴录音工牌；仅在营业时间、在店内服务顾客时录音，休息、更衣、如厕时关闭或摘下。" % purpose)
    L.append("2. 录音保存 %d 天后删除；质检结果用于培训辅导，**不单凭系统自动打分扣工资或解除合同**，"
             "店员有权查看自己的质检结果并提出异议（参考个人信息保护法第二十四条对自动化决策的要求）。" % days)
    L.append("3. 依据：个人信息保护法第十三条第一款第二项允许“按照依法制定的劳动规章制度……实施人力资源管理所必需”"
             "时不取得个人同意，但这份规章要经过劳动合同法第四条的民主程序并公示或告知；没走这一步的，"
             "就请店员签字同意。")
    L.append("4. 顾客表示不愿被录音时，店员应当立即关闭并在系统里标记；事后把这段录音删除。")
    L.append("")
    L.append("店员签名：__________　日期：__________")
    L.append("")
    L.append("## 4. 自查清单")
    L.append("")
    checks = [
        ("门口和收银台张贴了录音告知牌，写明目的、保存期限、拒绝方式", "GB/T 42574 附录E.3 a)"),
        ("顾客拒绝时能当场关闭，且有关闭后的服务方式（替代方案）", "GB/T 42574 附录E.3 d) 精神；消费者权益保护法第二十九条要求明示目的方式范围并经消费者同意"),
        ("店员开场口头提示“本次服务会录音”（推定同意的前提是顾客已被告知）", "GB/T 42574 推定同意示例：“个人已被告知通话将被录音而继续保持通话”"),
        ("持续录音时有持续或间隔提示（工牌亮灯、提示音等）", "GB/T 45574-2025 5.4.1 d)：持续收集（如录音）宜提供持续提示或间隔提示"),
        ("保存期限写明且到期自动删除（建议按天数跑 purge）", "个人信息保护法第十九条：保存期限为实现处理目的所必要的最短时间"),
        ("和工牌厂商签了委托处理合同，约定不得留存、不得训练模型", "个人信息保护法第二十一条"),
        ("转写稿先脱敏再交给大模型/第三方质检", "最小必要；GB/T 45574 5.3 a)"),
        ("不做声纹识别、不识别顾客身份", "声纹属于敏感个人信息（GB/T 45574 附录A 表A.1）"),
        ("店员告知书已签收，或规章制度已走民主程序并公示", "个人信息保护法第十三条；劳动合同法第四条"),
        ("录音的查阅权限只给店长和质检人员，导出有记录", "个人信息保护法第五十一条"),
    ]
    if vp == "yes":
        checks.append(("声纹识别：单独书面同意、事前做个人信息保护影响评估并保存 3 年、提供非声纹替代方式",
                       "个人信息保护法第二十九条、第五十五条、第五十六条；GB/T 45574 6.1 a)"))
    if a.minors:
        checks.append(("顾客常有未满 14 周岁的孩子：遇到孩子尽量关闭录音或事后删除；要保留须监护人同意",
                       "个人信息保护法第三十一条"))
    if days > 180:
        checks.append(("保存期限超过 180 天：写清为什么要这么久（投诉处理时效等），否则缩短",
                       "第十九条最短必要；本工具的提示阈值，不是法定数字"))
    L.append("| # | 检查项 | 依据 | 是否做到 |")
    L.append("|---|---|---|---|")
    for i, (c, b) in enumerate(checks, 1):
        L.append("| %d | %s | %s | ☐ |" % (i, c, b))
    L.append("")
    L.append("## 5. 风险提示")
    L.append("")
    L.append("- 告示 + 继续停留算不算“同意”：GB/T 42574 认可告知后的推定同意，但消费者权益保护法第二十九条写的是“经消费者同意”，"
             "所以别只贴告示，要让顾客能说“不”，并且说了真关。")
    L.append("- 个人信息保护法第二十六条讲的是公共场所“图像采集、个人身份识别设备”，没有直接写录音；录音工牌目前没有专门规定，"
             "按一般个人信息处理规则办。")
    if vp == "yes":
        L.append("- 你选择了声纹识别：这会把整套录音变成敏感个人信息处理，强烈建议关闭。")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- purge

_DATE_IN_NAME = re.compile(r"(20\d{2})[-_.]?(0[1-9]|1[0-2])[-_.]?(0[1-9]|[12]\d|3[01])")
MEDIA_EXT = {".wav", ".mp3", ".m4a", ".aac", ".amr", ".opus", ".ogg", ".flac", ".json", ".jsonl", ".srt", ".txt", ".csv"}


def find_expired(root, days, today=None):
    today = today or _dt.date.today()
    out = []
    for dp, _, files in os.walk(root):
        for fn in files:
            if os.path.splitext(fn)[1].lower() not in MEDIA_EXT:
                continue
            p = os.path.join(dp, fn)
            m = _DATE_IN_NAME.search(fn)
            if m:
                try:
                    d = _dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
                    src = "文件名"
                except ValueError:
                    m = None
            if not m:
                d = _dt.date.fromtimestamp(os.path.getmtime(p))
                src = "修改时间"
            age = (today - d).days
            if age > days:
                out.append({"path": p, "date": d.isoformat(), "from": src, "age": age})
    out.sort(key=lambda r: r["date"])
    return out


# ---------------------------------------------------------------- CLI

def _write(path, text):
    if path in (None, "-"):
        sys.stdout.write(text)
    else:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)


def _dump_segments(segs):
    keep = ("i", "spk", "role", "start", "end", "text", "sensitive")
    return json.dumps([{k: s[k] for k in keep if k in s} for s in segs], ensure_ascii=False, indent=1) + "\n"


def cmd_redact(a):
    segs = load_transcript(a.input)
    assign_roles(segs, a.staff_spk)
    red, counts = redact_segments(segs, keep_long_numbers=a.keep_long_numbers, mask_sensitive=a.mask_sensitive)
    _write(a.out, _dump_segments(red) if a.format == "json" else render_dialog(red) + "\n")
    sys.stderr.write("脱敏：%s\n" % (json.dumps(counts, ensure_ascii=False) if counts else "无"))
    return 0


def cmd_optout(a):
    segs = load_transcript(a.input)
    how = assign_roles(segs, a.staff_spk)
    red, _ = redact_segments(segs)
    opt = detect_optout(red, a.scope)
    res = dict(opt)
    res["roles"] = how
    res["segments"] = [{"i": s["i"], "t": _fmt_t(s.get("start")), "role": s.get("role"), "text": s["text"]}
                       for s in red if s["i"] in set(opt["refusals"] + opt["queries"])]
    _write(a.out, json.dumps(res, ensure_ascii=False, indent=1) + "\n")
    return 2 if opt["refusals"] else 0


def cmd_score(a):
    segs = load_transcript(a.input)
    assign_roles(segs, a.staff_spk)
    red, _ = redact_segments(segs)
    total, full, detail = score_segments(red, load_rules(a.rules))
    _write(a.out, json.dumps({"score": total, "full": full, "items": detail}, ensure_ascii=False, indent=1) + "\n")
    return 0


_OWN_OUTPUTS = (".redacted.json", ".llm_prompt.txt", "summary.csv", ".report.md")


def cmd_run(a):
    files = []
    for p in a.input:
        if os.path.isdir(p):
            outabs = os.path.abspath(a.out_dir)
            for dp, dns, fs in os.walk(p):
                dns[:] = sorted(d for d in dns if os.path.abspath(os.path.join(dp, d)) != outabs)
                files += [os.path.join(dp, f) for f in sorted(fs)
                          if os.path.splitext(f)[1].lower() in (".json", ".jsonl", ".srt", ".txt", ".csv")
                          and not f.endswith(_OWN_OUTPUTS)]
        else:
            files.append(p)
    rules = load_rules(a.rules)
    os.makedirs(a.out_dir, exist_ok=True)
    summary = []
    for f in files:
        name = os.path.splitext(os.path.basename(f))[0]
        try:
            segs = load_transcript(f)
        except (ValueError, UnicodeDecodeError) as e:
            sys.stderr.write("跳过 %s：读不出转写稿（%s）\n" % (f, e))
            continue
        if not segs:
            sys.stderr.write("跳过 %s：没有对话段\n" % f)
            continue
        how = assign_roles(segs, a.staff_spk)
        red, counts = redact_segments(segs, keep_long_numbers=a.keep_long_numbers, mask_sensitive=a.mask_sensitive)
        opt = detect_optout(red, a.scope)
        drop = set(opt["delete"])
        kept = [s for s in red if s["i"] not in drop]  # 顾客拒绝录音的段不质检、不进大模型稿
        sc = score_segments(kept, rules)
        _write(os.path.join(a.out_dir, name + ".report.md"), report_md(name, red, how, counts, opt, sc, kept))
        _write(os.path.join(a.out_dir, name + ".redacted.json"), _dump_segments(kept))
        items = "\n".join("- %s" % it.get("name") for it in rules.get("items", []))
        if kept:
            _write(os.path.join(a.out_dir, name + ".llm_prompt.txt"),
                   LLM_PROMPT.format(items=items, dialog=render_dialog(kept)))
        summary.append({"file": f, "segments": len(segs), "score": sc[0], "full": sc[1],
                        "refused": bool(opt["refusals"]), "asked": bool(opt["queries"]),
                        "notice": bool(opt["staff_notice"]), "redacted": sum(v for k, v in counts.items()
                                                                              if not k.startswith("敏感话题")),
                        "sensitive": sum(v for k, v in counts.items() if k.startswith("敏感话题"))})
    with open(os.path.join(a.out_dir, "summary.csv"), "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["文件", "段数", "得分", "满分", "顾客拒绝录音", "顾客问是否录音", "店员口头告知", "脱敏处数", "敏感话题段"])
        for r in summary:
            w.writerow([r["file"], r["segments"], r["score"], r["full"], "是" if r["refused"] else "",
                        "是" if r["asked"] else "", "是" if r["notice"] else "否", r["redacted"], r["sensitive"]])
    n_ref = sum(1 for r in summary if r["refused"])
    print("处理 %d 份转写稿；顾客拒绝录音 %d 份（已标记删除、未生成大模型稿）；报告在 %s" % (len(summary), n_ref, a.out_dir))
    return 2 if n_ref else 0


def cmd_kit(a):
    _write(a.out, kit_md(a))
    return 0


def cmd_purge(a):
    rows = find_expired(a.dir, a.days)
    for r in rows:
        print("%s\t%s(%s)\t%d天" % (r["path"], r["date"], r["from"], r["age"]))
    print("共 %d 个文件超过 %d 天" % (len(rows), a.days), file=sys.stderr)
    if a.delete:
        if not a.yes:
            print("要真的删除，请同时加 --yes", file=sys.stderr)
            return 1
        for r in rows:
            os.remove(r["path"])
        print("已删除 %d 个文件" % len(rows), file=sys.stderr)
    return 0


def build_parser():
    p = argparse.ArgumentParser(prog="badge_rec_guard", description="门店 AI 录音工牌转写稿：先脱敏、再质检，附告知牌和自查清单。")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp, multi=False):
        if multi:
            sp.add_argument("input", nargs="+", help="转写稿文件或目录（.json/.jsonl/.srt/.txt/.csv）")
        else:
            sp.add_argument("input", help="转写稿文件（.json/.jsonl/.srt/.txt/.csv）")
        sp.add_argument("--staff-spk", help="店员的说话人标签，如 0 或 spk1（逗号分隔多个）；不填自动判断")

    sp = sub.add_parser("redact", help="转写稿脱敏")
    common(sp)
    sp.add_argument("--format", choices=["json", "text"], default="json")
    sp.add_argument("--keep-long-numbers", action="store_true", help="保留 8 位以上的普通数字（订单号等）")
    sp.add_argument("--mask-sensitive", action="store_true", help="涉及健康/金融/未成年人等话题的整句隐去")
    sp.add_argument("-o", "--out", default="-")
    sp.set_defaults(func=cmd_redact)

    sp = sub.add_parser("optout", help="找顾客拒绝录音的地方")
    common(sp)
    sp.add_argument("--scope", choices=["all", "after"], default="all", help="顾客拒绝后删整段(all)还是删拒绝之后(after)")
    sp.add_argument("-o", "--out", default="-")
    sp.set_defaults(func=cmd_optout)

    sp = sub.add_parser("score", help="按话术清单打分")
    common(sp)
    sp.add_argument("--rules", help="话术清单 JSON，不填用内置通用版")
    sp.add_argument("-o", "--out", default="-")
    sp.set_defaults(func=cmd_score)

    sp = sub.add_parser("run", help="脱敏+拒绝录音+打分，批量出报告")
    common(sp, multi=True)
    sp.add_argument("--rules")
    sp.add_argument("--scope", choices=["all", "after"], default="all")
    sp.add_argument("--keep-long-numbers", action="store_true")
    sp.add_argument("--mask-sensitive", action="store_true")
    sp.add_argument("--out-dir", default="badge_report")
    sp.set_defaults(func=cmd_run)

    sp = sub.add_parser("kit", help="生成告知牌、店员告知书、自查清单")
    sp.add_argument("--store", required=True, help="门店/经营者名称")
    sp.add_argument("--vendor", help="工牌厂商名称")
    sp.add_argument("--retention", type=int, default=30, help="录音保存天数（默认 30）")
    sp.add_argument("--purpose", default="服务质量检查和店员培训")
    sp.add_argument("--contact", help="顾客联系方式/查询渠道的文字描述")
    sp.add_argument("--voiceprint", choices=["no", "yes"], default="no", help="是否做声纹识别（强烈建议 no）")
    sp.add_argument("--minors", action="store_true", help="顾客里常有未满 14 周岁的孩子")
    sp.add_argument("-o", "--out", default="-")
    sp.set_defaults(func=cmd_kit)

    sp = sub.add_parser("purge", help="列出/删除超过保存期限的录音和转写文件")
    sp.add_argument("dir")
    sp.add_argument("--days", type=int, required=True)
    sp.add_argument("--delete", action="store_true")
    sp.add_argument("--yes", action="store_true")
    sp.set_defaults(func=cmd_purge)
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    sys.exit(main())
