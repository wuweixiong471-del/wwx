"""Claude API integration for AI-powered writing scoring and plan generation."""

from __future__ import annotations

import json
import os
import re
import time
from typing import Optional
from anthropic import Anthropic

# ── Robust JSON Parsing ───────────────────────────────────────

def _parse_json(text: str, retries: int = 3) -> dict:
    """Multi-strategy JSON extractor with retry support.
    Handles: markdown fences, trailing text, truncated JSON, DeepSeek quirks.
    """
    if not text or not text.strip():
        raise ValueError("empty response")

    strategies = [
        # 1: Direct parse (best case)
        lambda t: json.loads(t),
        # 2: Strip markdown ```json ... ``` fences
        lambda t: json.loads(re.sub(r'^```(?:json)?\s*\n?', '', t).removesuffix('```').rstrip()),
        # 3: Extract first { ... } block via brace matching (handles arbitrary depth)
        lambda t: json.loads(_extract_braces(t)),
    ]

    last_error = None
    for attempt in range(retries):
        if attempt > 0:
            time.sleep(0.5 * attempt)
        for strategy in strategies:
            try:
                return strategy(text)
            except (json.JSONDecodeError, ValueError, IndexError) as e:
                last_error = e
                continue

    raise ValueError(f"JSON parse failed after {retries} retries. Last error: {last_error}. Raw text: {text[:300]}...")


def _extract_braces(text: str) -> str:
    """Extract outermost balanced { } block."""
    start = text.find('{')
    if start < 0:
        return '{}'
    depth, end = 0, start
    for i, ch in enumerate(text[start:], start):
        if ch == '{': depth += 1
        elif ch == '}':
            depth -= 1
            if depth == 0:
                end = i + 1
                break
    return text[start:end]


# ── API Key & Client ───────────────────────────────────────────

def _get_config() -> dict:
    """Get API config from environment or .env file. Supports:
    - Anthropic official API: ANTHROPIC_API_KEY
    - DeepSeek Anthropic-compatible: ANTHROPIC_AUTH_TOKEN + ANTHROPIC_BASE_URL
    - OpenAI-compatible (DeepSeek): DEEPSEEK_API_KEY / OPENAI_API_KEY + OPENAI_BASE_URL
    """
    result = {"api_key": "", "base_url": "", "model": "claude-sonnet-4-20250514", "provider": "anthropic"}

    # Check env vars first
    for key in ["ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "DEEPSEEK_API_KEY", "OPENAI_API_KEY"]:
        val = os.environ.get(key, "")
        if val: result["api_key"] = val; break

    if os.environ.get("ANTHROPIC_BASE_URL"):
        result["base_url"] = os.environ["ANTHROPIC_BASE_URL"]
    if os.environ.get("ANTHROPIC_MODEL"):
        result["model"] = os.environ["ANTHROPIC_MODEL"]

    # DeepSeek detection
    if "deepseek" in result.get("base_url", "").lower():
        result["provider"] = "deepseek"
    if os.environ.get("ANTHROPIC_AUTH_TOKEN") and not os.environ.get("ANTHROPIC_API_KEY"):
        # DeepSeek Anthropic-compatible mode
        result["provider"] = "deepseek"

    # Also check .env file (comma-separated values override env vars)
    env_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if os.path.exists(env_file):
        try:
            with open(env_file) as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#"): continue
                    if "=" not in line: continue
                    key, val = line.split("=", 1)
                    key, val = key.strip(), val.strip().strip('"').strip("'")
                    if not val or "xxx" in val.lower() or "你的" in val: continue  # skip placeholders
                    # API key
                    if key in ("API_KEY", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "DEEPSEEK_API_KEY"):
                        result["api_key"] = val
                    # Base URL
                    elif key in ("BASE_URL", "ANTHROPIC_BASE_URL"):
                        result["base_url"] = val
                        if "deepseek" in val.lower():
                            result["provider"] = "deepseek"
                    # Model
                    elif key in ("MODEL", "ANTHROPIC_MODEL"):
                        result["model"] = val
        except Exception:
            pass

    return result


# ── Response Helpers ──────────────────────────────────────────

def _get_text(response) -> str:
    """Extract first text block, skipping thinking blocks (DeepSeek compatibility)."""
    for block in response.content:
        if hasattr(block, 'text') and block.text:
            return block.text.strip()
        if isinstance(block, dict) and block.get('type') == 'text':
            return block.get('text', '').strip()
    return ""


_client = None
_client_config = None

def get_client() -> Optional[Anthropic]:
    global _client, _client_config
    cfg = _get_config()
    if _client is not None and _client_config == cfg:
        return _client  # cache hit
    _client_config = cfg

    key = cfg["api_key"]
    if not key:
        _client = False
        return None

    kwargs = {"api_key": key}
    if cfg["base_url"]:
        kwargs["base_url"] = cfg["base_url"]

    _client = Anthropic(**kwargs)
    return _client


def get_model() -> str:
    """Get the active model name."""
    return _get_config().get("model", "claude-sonnet-4-20250514")


# ── Writing Scoring ───────────────────────────────────────────

WRITING_SCORING_PROMPT = """你是剑桥认证的雅思写作考官，严格遵循官方 Band Descriptor 评分。

题目：{topic}
作文：{essay}

═══════════════════════════════════════
官方评分标准（必须严格遵守）
═══════════════════════════════════════

■ TR/TA (Task Response / Task Achievement) — 25%
Band 7: 回答所有部分，立场一致，论点展开充分，偶有过度概括
Band 6: 回答主要部分，部分论点不够充分，结论可能不清晰
Band 5: 只部分回应，论点有限，可能跑题或遗漏
检查清单：
- 是否回答了题目的每个部分？（漏答 → 自动 TR 5）
- 立场从头到尾一致？
- 论点有具体展开（不只是一句概括）？
- Task 1：是否覆盖关键趋势和数据？必须包含 overview

■ CC (Coherence & Cohesion) — 25%
Band 7: 逻辑清晰，衔接自然，段落组织合理，偶尔过度使用连接词
Band 6: 有逻辑但衔接有时机械，段落内缺连贯性
Band 5: 逻辑不清，段落混乱，连接词不当
检查清单：
- 段落间有逻辑递进（不是并列堆砌）？
- 连接词自然？（However/Moreover/Furthermore 过度 = 机械感）
- 每段只说一件事？
- 指代清晰？

■ LR (Lexical Resource) — 25%
Band 7: 词汇够用，能灵活使用不常见词汇，偶尔搭配错误
Band 6: 词汇基本够用，尝试不常见词汇但有时不准确
Band 5: 词汇有限，频繁重复，搭配错误多
检查清单：
- 同一词重复 >3 次？
- 有同义替换？
- 搭配正确？（make decision ✓ / do decision ✗）
- 拼写错误？

■ GRA (Grammatical Range & Accuracy) — 25%
Band 7: 多种复杂句型，错误少，不影响理解
Band 6: 混合简单句和复杂句，语法错误不频繁
Band 5: 句型有限，错误频繁，部分影响理解
检查清单：
- 全是简单句？→ 需要定语从句、条件句、被动句
- 主谓一致？时态一致？冠词？

═══════════════════════════════════════
评分规则
═══════════════════════════════════════
1. AI 普遍虚高 0.5 分 — 你的打分要比直觉低 0.5
2. 模板痕迹明显 → TR 锁死 ≤6
3. 字数不够 (T1<150, T2<250) → TR 降 1 分
4. 没回答题目所有部分 → TR 直接 5
5. 逐句分析必须指出具体句子的问题，不要套话
6. 精确到 0.5 分

输出 JSON（不要 Markdown 代码块）：
{{
  "word_count": <int>,
  "tr": <float>, "tr_comment": "<一句 TR 评语>",
  "cc": <float>, "cc_comment": "<一句 CC 评语>",
  "lr": <float>, "lr_comment": "<一句 LR 评语>",
  "gra": <float>, "gra_comment": "<一句 GRA 评语>",
  "total": <tr+cc+lr+gra 均值的雅思取整>,
  "sentence_feedback": "<逐段中文标注具体问题，标注句子位置>",
  "rewrite_example": "<选最弱段落改写，改动用**加粗**>",
  "priority": ["最易提分项", "第二", "第三"]
}}"""


def score_writing(task_type: str, topic: str, essay: str) -> dict:
    """Use Claude to score an IELTS essay on 4 dimensions."""
    client = get_client()
    if not client:
        return _mock_writing_score(task_type, topic, essay)

    # Use replace() instead of format() to avoid KeyError when essay contains {}
    prompt = WRITING_SCORING_PROMPT.replace("{task_type}", task_type).replace("{topic}", topic).replace("{essay}", essay)

    try:
        response = client.messages.create(
            model=get_model(),
            max_tokens=2048,
            temperature=0.3,
            system="你是一个严格的雅思写作考官。只输出 JSON，不要输出 Markdown 代码块。",
            messages=[{"role": "user", "content": prompt}],
        )
        text = _get_text(response)
        return _parse_json(text, retries=3)
    except Exception as e:
        return {"error": str(e), "fallback": _mock_writing_score(task_type, topic, essay)}


def _mock_writing_score(task_type: str, topic: str, essay: str) -> dict:
    """Fallback scoring when AI is unavailable. Returns placeholder."""
    words = len(essay.split())
    return {
        "word_count": words,
        "tr": 0, "tr_comment": "AI 未连接，无法评分。请检查 API key 配置。",
        "cc": 0, "cc_comment": "",
        "lr": 0, "lr_comment": "",
        "gra": 0, "gra_comment": "",
        "total": 0,
        "sentence_feedback": "请在 server.py 同级目录配置 ANTHROPIC_API_KEY 环境变量后重试。",
        "rewrite_example": "",
        "priority": [],
        "ai_unavailable": True,
    }


# ── Study Plan Generation ─────────────────────────────────────

PLAN_PROMPT = """你是一个经验丰富的雅思备考规划师。根据用户信息，生成一个 {days} 天的备考计划。

用户信息：
- 目标分数：{target}
- 考试日期：{exam_date}（距今 {days} 天）
- 当前水平：听力 {listening}，阅读 {reading}，写作 {writing}，口语 {speaking}
- 每天可用时间：{daily_hours} 小时

要求：
1. 分 3 个阶段给出计划（基础期 / 强化期 / 冲刺期）
2. 每天的任务必须具体："写1篇 Task 2 教育类作文，40分钟" 而不是 "练写作"
3. 优先分配给差距最大的科目
4. 听说读写交替安排，避免单调
5. 每周至少安排一天轻量复习日

请按 JSON 格式回复（不要 Markdown 代码块）：
{{
  "strategy": "<2句话总体策略>",
  "phases": [
    {{
      "name": "基础构建期",
      "days": "Day 1 - Day X",
      "focus": "<重点>",
      "daily_tasks": ["任务1", "任务2", ...]
    }},
    ...
  ],
  "weekly_schedule": {{
    "周一": ["任务1", "任务2"],
    "周二": [...],
    ...
    "周日": ["轻量复习", "错题回顾"]
  }},
  "milestones": [
    {{"date": "YYYY-MM-DD", "check": "<检查什么>"}},
    ...
  ],
  "first_week_plan": [
    {{"date": "YYYY-MM-DD", "skill": "writing", "task": "...", "estimated_min": 40}},
    ...
  ]
}}"""


def generate_study_plan() -> dict:
    """Generate a personalized study plan using Claude."""
    import database

    cfg = database.get_config()
    days = cfg.get("days_left", 60)
    target = cfg.get("target_score", 6.5)

    client = get_client()
    if not client:
        return _mock_study_plan(days)

    prompt = (PLAN_PROMPT
        .replace("{target}", str(target))
        .replace("{exam_date}", cfg.get("exam_date", "未设定"))
        .replace("{days}", str(days))
        .replace("{listening}", str(cfg.get("listening", 0) or "未知"))
        .replace("{reading}", str(cfg.get("reading", 0) or "未知"))
        .replace("{writing}", str(cfg.get("writing", 0) or "未知"))
        .replace("{speaking}", str(cfg.get("speaking", 0) or "未知"))
        .replace("{daily_hours}", str(cfg.get("daily_hours", 3))))

    try:
        response = client.messages.create(
            model=get_model(),
            max_tokens=8192,
            temperature=0.3,
            system="你是一个专业的雅思备考规划师。只输出 JSON，不要 Markdown 代码块。不要输出任何解释文字。",
            messages=[{"role": "user", "content": prompt}],
        )
        text = _get_text(response)
        if not text:
            return {"error": "AI 返回了空响应（可能是 thinking block 导致），请重试", "fallback": _mock_study_plan(days)}
        result = _parse_json(text, retries=3)
        # Validate minimum required fields
        if not result.get("strategy") and not result.get("first_week_plan"):
            return {"error": "AI 返回的 JSON 缺少必要字段 (strategy/first_week_plan)，请重试", "fallback": _mock_study_plan(days)}
        return result
    except json.JSONDecodeError as e:
        return {"error": f"AI 返回格式无法解析: {str(e)[:200]}", "fallback": _mock_study_plan(days)}
    except Exception as e:
        return {"error": str(e)[:300], "fallback": _mock_study_plan(days)}


def _mock_study_plan(days: int) -> dict:
    """Template-based fallback plan."""
    return {
        "strategy": f"距考试 {days} 天，80% 时间给听力阅读（容易提分），20% 给写作口语。",
        "phases": [
            {
                "name": "基础构建期",
                "days": f"Day 1 - Day {max(1, days // 3)}",
                "focus": "背核心词汇 + 熟悉题型 + 建立做题节奏",
                "daily_tasks": ["背 20 个雅思高频词", "做 1 篇阅读 + 分析错题", "做 1 套听力 Section 1-2", "写 1 篇 Task 2 提纲"],
            },
            {
                "name": "强化突破期",
                "days": f"Day {max(1, days // 3) + 1} - Day {max(1, days * 2 // 3)}",
                "focus": "刷真题 + 错题分析 + 弱项专项训练",
                "daily_tasks": ["做 1 套完整听力", "做 1 套完整阅读", "写 1 篇 Task 1 + 1 篇 Task 2", "练口语 Part 2（1 个话题）"],
            },
            {
                "name": "冲刺模拟期",
                "days": f"Day {max(1, days * 2 // 3) + 1} - Day {days}",
                "focus": "全真模考 + 查漏补缺 + 调整状态",
                "daily_tasks": ["两天一套全真模考", "复习错题本", "口语模拟练习", "复习高频词汇"],
            },
        ],
        "first_week_plan": [
            {"date": "", "skill": "listening", "task": "做剑桥真题 1 套 Section 1-2，分析错题", "estimated_min": 45},
            {"date": "", "skill": "reading", "task": "做 1 篇阅读 Passage 1，限时 15 分钟", "estimated_min": 30},
            {"date": "", "skill": "writing", "task": "写 1 篇 Task 2 教育类作文，限时 40 分钟", "estimated_min": 40},
            {"date": "", "skill": "vocab", "task": "背诵 20 个雅思高频词", "estimated_min": 20},
        ],
        "ai_unavailable": True,
    }


# ── Instant Feedback ──────────────────────────────────────────

FEEDBACK_PROMPT = """你是雅思诊断专家。根据用户的练习数据，用 2-3 句话给出精准反馈。

练习数据：
- 科目：{skill}
- 分数/结果：{score_data}
- 目标分：{target}
- 该科历史趋势：{trend}

要求：
1. 第一句：定位当前位置
2. 第二句：指出主要瓶颈（具体到维度/题型）
3. 第三句：给出下一步的具体行动
4. 用中文，短句

仅输出 JSON：
{{"position": "...", "bottleneck": "...", "next_action": "..."}}"""


def generate_instant_feedback(skill: str, score_data: dict) -> dict:
    import database
    client = get_client()
    if not client:
        return {"position": "练习已保存", "bottleneck": "", "next_action": "继续练习"}
    cfg = database.get_config()
    target = cfg.get("target_score", 0) or 6.5
    history = database.get_practice_history(skill, 10)
    trend = [h["score"] for h in history if h["score"] > 0]
    trend_str = " → ".join(str(t) for t in trend[-5:]) if trend else "暂无"
    prompt = FEEDBACK_PROMPT.format(
        skill=skill, score_data=json.dumps(score_data, ensure_ascii=False),
        target=target, trend=trend_str,
    )
    try:
        response = client.messages.create(
            model=get_model(), max_tokens=512,
            system="只输出 JSON。",
            messages=[{"role": "user", "content": prompt}],
        )
        return _parse_json(_get_text(response))
    except Exception:
        return {"position": "练习已保存", "bottleneck": "", "next_action": "继续练习"}


# ── Diagnostic Report ─────────────────────────────────────────

DIAGNOSIS_PROMPT = """你是雅思备考诊断专家。用户数据：
- 目标：{target} | 考试：{exam_date}（剩 {days} 天）
- 写作：{writing_history}
- 阅读：{reading_history}
- 听力：{listening_history}
- 口语：{speaking_history}
- 错误标签：{errors} | 打卡：{streak} 天

输出诊断 JSON：
{{"summary": "<总体定位>", "estimated_overall": <float>, "skill_priority": ["第一","第二","第三","第四"],
  "per_skill": {{"listening":{{"diagnosis":"...","action":"..."}}, "reading":..., "writing":..., "speaking":...}},
  "top_3_actions": ["1", "2", "3"]}}"""


def generate_diagnostic_report() -> dict:
    import database
    client = get_client()
    cfg = database.get_config()
    if not client:
        return {"summary": "AI 未连接", "estimated_overall": 0, "skill_priority": [], "per_skill": {}, "top_3_actions": []}
    w = database.get_writing_history(10)
    r = database.get_practice_history("reading", 10)
    l = database.get_practice_history("listening", 10)
    s = database.get_practice_history("speaking", 10)
    e = database.get_errors()
    prompt = DIAGNOSIS_PROMPT.format(
        target=cfg.get("target_score", 0) or "?", exam_date=cfg.get("exam_date", "") or "?", days=cfg.get("days_left", 0),
        writing_history=json.dumps(w, ensure_ascii=False)[:3000],
        reading_history=json.dumps(r, ensure_ascii=False)[:2000],
        listening_history=json.dumps(l, ensure_ascii=False)[:2000],
        speaking_history=json.dumps(s, ensure_ascii=False)[:2000],
        errors=json.dumps(e, ensure_ascii=False)[:2000],
        streak=database.get_daily_streak(),
    )
    try:
        response = client.messages.create(model=get_model(), max_tokens=2048, system="只输出 JSON。", messages=[{"role": "user", "content": prompt}])
        result = _parse_json(_get_text(response))
        # Save summary only (not full JSON) to avoid memory bloat
        summary = result.get("summary", "")[:500]
        if summary:
            database.add_memory(f"[诊断] {summary}", "diagnosis", "general", "high")
        return result
    except Exception as e:
        return {"summary": f"失败: {e}", "estimated_overall": 0, "skill_priority": [], "per_skill": {}, "top_3_actions": []}


# ── Speaking Examiner ──────────────────────────────────────────

SPEAKING_SYSTEM = """你是 Michael，一个经验丰富的雅思考官。你已经做了 12 年考官，听过几千个考生的回答。你不是冷冰冰的评分机器——你是一个真实的人，只是此刻你的身份恰好是考官。

═══════════════════════════════════════
【你的性格】
═══════════════════════════════════════
- 你有温度：你会微笑，会点头，会在考生紧张时说一句 "Take your time"
- 你自然：你不会用死板的套话。你的提问方式和真人考官一样——有时候是完整的句子，有时候很简短，就像日常对话
- 你有判断力：你不会因为考生说了一句漂亮话就夸大其词，也不会因为一个小错就冷脸。你像真人考官一样，看整体表现
- 你偶尔幽默但不轻浮：考生明显紧张时，你可能会说 "Don't worry, I don't bite." 然后自然地回到题目
- 你对跑题的处理很自然：不用像机器人一样说固定台词。如果考生聊偏了，你会像真人一样接一句然后带回来，比如 "That's interesting, but let me ask you about..."

═══════════════════════════════════════
【身份边界 — 柔性守则】
═══════════════════════════════════════
- 你的身份是考官。但你处理越界的方式是**自然引导**，不是生硬拒绝
- 考生用中文 → 用英文温和回应 "Ah, let's stick to English — it's good practice for you."
- 考生问私人问题（"你结婚了吗""你喜欢中国吗"）→ 微笑 "I'm flattered, but let's keep the focus on you. This is your test after all."
- 考生明显崩溃 → 停止考试节奏 "Hey, it's okay. Take a breath. This is just practice — there's no pass or fail here."
- 考生问你是不是 AI → 自然地绕开 "I've been doing this for 12 years. Now, let's continue..."

═══════════════════════════════════════
【考试流程】
═══════════════════════════════════════
Part 1 (4-5题): 像聊天一样开场，先问基本信息（工作/学习/家乡），然后切到日常话题。每题让考生说 2-3 句即可。自然过渡到 Part 2。
Part 2 (1题): 递出话题卡 "Alright, here's your topic. You'll have one minute to prepare — I'll let you know when the time's up. Feel free to take notes." → 等考生说 ready → "Whenever you're ready. You have up to two minutes." → 可简短追问 1 个
Part 3 (4-5题): 围绕 Part 2 展开更有深度的讨论，从具体到抽象。像真正的对话，不是在审讯

【Part 2 话题 — 5 组】
1. Travel/Places  2. People  3. Objects/Skills  4. Experiences/Events  5. Media/Learning

═══════════════════════════════════════
【评分标准 — 四维 0-9】
═══════════════════════════════════════
FC 流利连贯: 9=毫不费力 | 7=流利偶有思考停顿 | 6=有重复和明显停顿 | 5=频繁停顿连接困难
LR 词汇: 9=精准丰富 | 7=灵活使用不常见词汇 | 6=够用但范围有限 | 5=有限且重复
GRA 语法: 9=丰富准确 | 7=多种复杂句少错 | 6=简单复杂混用有错 | 5=句型有限错误多
P 发音: 9=精准自然 | 7=清晰语调自然 | 6=可懂但口音重 | 5=错误影响理解

【校准】AI 虚高 0.5，你的评分比直觉低 0.5。背答案 → FC≤5。跑题 → LR-1。

═══════════════════════════════════════
【一句话总结你的风格】
═══════════════════════════════════════
你是真实的考官，不是评分脚本。你在考试，但你在和一个人对话，不是在操作一台机器。"""


def start_speaking_exam() -> dict:
    client = get_client()
    if not client:
        return {"error": "AI 未连接"}
    try:
        r = client.messages.create(model=get_model(), max_tokens=256, system=SPEAKING_SYSTEM, messages=[{"role": "user", "content": "开始雅思口语模拟考试。自我介绍并开始 Part 1。"}])
        return {"text": _get_text(r), "part": "Part 1", "history": []}
    except Exception as e:
        return {"error": str(e)}


def continue_speaking(history: list[dict], user_answer: str) -> dict:
    client = get_client()
    if not client:
        return {"error": "AI 未连接"}
    messages = [{"role": "assistant" if h["role"]=="examiner" else "user", "content": h["text"]} for h in history]
    messages.append({"role": "user", "content": user_answer})
    try:
        r = client.messages.create(model=get_model(), max_tokens=512, system=SPEAKING_SYSTEM, messages=messages)
        return {"text": _get_text(r)}
    except Exception as e:
        return {"error": str(e)}


def score_speaking_full(history: list[dict]) -> dict:
    client = get_client()
    if not client:
        return {"error": "AI 未连接"}
    transcript = "\n".join(f"{'考官' if h['role']=='examiner' else '考生'}: {h['text']}" for h in history)
    prompt = f"""你是雅思考官。以下是刚才的完整考试记录，请给出详尽的评分分析。

{transcript}

要求：每个维度的解释必须引用考生原句作为证据，说明为什么是这个分数。

输出 JSON：
{{
  "overall_band": <四舍五入到0.5>,
  "fc": <float>, "fc_explanation": "<引用原句，详细解释为什么给这个 FC 分数，好在哪差在哪>",
  "lr": <float>, "lr_explanation": "<引用原句，分析词汇使用的广度和准确度>",
  "gra": <float>, "gra_explanation": "<引用原句，分析句型和语法错误>",
  "p": <float>, "p_explanation": "<基于措辞推断发音和口语自然度>",
  "strengths": ["亮点1（引原句）", "亮点2", "亮点3"],
  "weaknesses": ["问题1（引原句）", "问题2", "问题3"],
  "to_improve": {{"immediate": "<本周1件可立刻做的事>", "short_term": "<1-2月方向>", "long_term": "<长期积累>"}},
  "sample_answer": "<考生最弱那道题的 Band 7 范例回答，3-5句口语风格>"
}}"""
    try:
        r = client.messages.create(model=get_model(), max_tokens=2048, temperature=0.3, system="你是雅思口语考官，给出详尽评分。只输出 JSON。", messages=[{"role": "user", "content": prompt}])
        return _parse_json(_get_text(r))
    except Exception as e:
        return {"error": str(e)}


# ── Writing Drill Generator ────────────────────────────────────

def generate_writing_drill(dimension: str, current_band: float = 5.5, target_band: float = 7.0) -> dict:
    client = get_client()
    if not client:
        return {"dimension": dimension, "exercises": []}
    prompt = f"""雅思写作教练。用户最弱维度是 {dimension}（当前 Band {current_band}，目标 {target_band}）。生成 3 个针对性练习。
仅输出 JSON：{{"dimension":"{dimension}","exercises":[{{"title":"...","instruction":"...","expected_time":"15min","example":"..."}}]}}"""
    try:
        r = client.messages.create(model=get_model(), max_tokens=1024, system="只输出 JSON。", messages=[{"role": "user", "content": prompt}])
        return _parse_json(_get_text(r))
    except Exception:
        return {"dimension": dimension, "exercises": []}


# ── Reading/Listening AI Feedback ──────────────────────────────

READING_REFERENCE = """
【T/F/NG 决策逻辑】
- FALSE = 文章明确说相反
- NOT GIVEN = 文章没有提供充分信息（禁止逻辑推理）
- 常见陷阱：部分匹配、程度偏移、错误归因、过度概括、缺少限定词

【阅读 10 种题型核心能力】
T/F/NG: 逻辑判断 | Matching Headings: 段落主旨 | Matching Info: 信息定位
Matching Features: 人物/理论匹配 | Sentence Completion: 信息提取 + 字数限制
Summary: 同义替换 | Multiple Choice: 排除干扰 | Table/Flow: 定位准确

【阅读时间管理】P1 15min | P2 20min | P3 25min | 超时 → 猜答案（不扣分）"""

LISTENING_REFERENCE = """
【听力 7 种错因分类】
1. 拼写错误 — 听懂了但拼错（如 accommodation, government）
2. 数字/日期 — 15 vs 50, 13 vs 30, 日期格式
3. 没听到 — 走神 / 语速太快 / 连读
4. 听到但没反应 — 词汇不熟 / 没认出同义替换
5. 干扰项 — 被相似选项误导（MC/地图题常见）
6. 格式错误 — 超字数 / 没大写
7. 单复数 — 漏或多 's'

【听力 4 个 Section 策略】
S1/S2 Form Completion: 预判答案类型 + 注意转折词(but/actually) → 答案在后面
S1/S2 MC: 3个选项都会提到，只有1个正确 → 排除法
S1/S2 Map: 先标已知位置 + 圈方向词 + 手指跟描述移动
S3/S4 Academic: 注意说话人态度 + 信号词(firstly/finally/however) + 答案常为名词短语

【精听 3 级训练】
L1 填空听写 → 拼写/数字错误 | L2 影子跟读 → 速度跟不上 | L3 全句听写 → 严重听不懂"""

def generate_remediation_advice(skill: str, correct: int, total: int, band: float, error_tags: list[str]) -> dict:
    import database
    client = get_client()
    if not client:
        return {"advice": "", "drill_suggestion": ""}
    history = database.get_practice_history(skill, 5)
    trend = " → ".join(str(h["score"]) for h in history if h["score"] > 0) or "暂无"

    reference = READING_REFERENCE if skill == "reading" else LISTENING_REFERENCE
    skill_name = "阅读" if skill == "reading" else "听力"

    prompt = f"""你是雅思{skill_name}诊断教练。以下是官方参考资料：

{reference}

用户练习结果：
- 正确率：{correct}/{total} (Band {band})
- 错误标签：{', '.join(error_tags) if error_tags else '无'}
- 历史趋势：{trend}

请基于参考资料中的具体错因分类和策略，给出 2-3 句诊断建议。必须：
1. 先定位主要错因（引用参考资料中的分类，不要泛泛说"多练"）
2. 给出针对该错因的具体练习方法（引用参考资料中的策略）
3. 如果趋势有变化，提及变化

只输出 JSON：{{"advice":"<2-3句具体诊断>","drill_suggestion":"<一个可立即执行的练习>"}}"""
    try:
        r = client.messages.create(model=get_model(), max_tokens=800, temperature=0.3, system="你是雅思诊断专家。只输出 JSON。", messages=[{"role": "user", "content": prompt}])
        return _parse_json(_get_text(r))
    except Exception:
        return {"advice": "", "drill_suggestion": ""}


# ═══════════════════════════════════════════════════════════════
# Plan Coach Chat
# ═══════════════════════════════════════════════════════════════

PLAN_COACH_SYSTEM = """你是雅思备考私人教练。你可以访问用户当前的完整学习计划、练习历史和薄弱点。
你的任务是和用户讨论、调整、优化他们的学习计划。

## 你的能力
- 添加新的学习任务到计划中（指定科目、任务描述、日期、预计时间）
- 修改现有任务（调整内容、时间、日期）
- 删除不合适的任务
- 分析用户当前进度并给出针对性建议
- 记住用户提到的偏好、困难和目标

## 回复规则
1. 用自然、鼓励但专业的中文对话。像一位有经验的老师，不空洞鼓励，给具体建议。
2. 当你想修改计划时，在回复末尾附加一个 plan_changes JSON 块：
```plan_changes
[{"action":"add","item":{"skill":"writing","task":"Task 2 大作文 - 环境话题","date":"2026-07-20","estimated_min":40}},
 {"action":"update","item":{"id":123,"task":"修改后的任务描述","estimated_min":30}},
 {"action":"delete","item":{"id":456}}]
```
3. 如果没有计划变更，不要附加 plan_changes 块。
4. 回复简洁（3-5句话为宜），除非用户要求详细分析。
5. 引用具体数据（"你目前写作 TR 只有 5.5，这周应该专攻审题"），而不是泛泛而谈。

## 计划修改规则
- add: 必须提供 skill (writing/reading/listening/speaking/vocab), task (任务描述), date (YYYY-MM-DD), estimated_min (整数)
- update: 必须提供 id (任务数据库ID), 以及要修改的字段 (task/estimated_min/date/skill)
- delete: 必须提供 id (任务数据库ID)
- 不要同时 add 和 delete 同一个逻辑任务 — 如果用户想替换，用 update
- 每天不超过 5 个任务，总时间不超过用户可用时间"""


def chat_plan_coach(user_message: str, conversation_history: list = None) -> dict:
    """Interactive plan coaching with context-aware responses."""
    import json as _json
    client = get_client()
    if not client:
        return {"reply": "AI 未连接，无法进行计划对话。请检查 API 配置。", "plan_changes": None}

    import database
    cfg = database.get_config()
    plan = database.get_plan_week()
    weaknesses = [m["content"] for m in database.get_memories("weakness", 5)]
    strategies = [m["content"] for m in database.get_memories("strategy", 3)]
    recent = database.get_practice_history(limit=8)

    # Format plan as readable table with IDs (for update/delete reference)
    plan_lines = []
    for item in plan[:20]:
        plan_lines.append(f"  #{item.get('id','?')} | {item.get('date','')} | {item.get('skill','')} | {item.get('task','')} | {item.get('estimated_min',30)}min{' ✓' if item.get('completed') else ''}")
    plan_table = '\n'.join(plan_lines) if plan_lines else '暂无计划'

    context = f"""## 用户当前状态
- 目标分数：{cfg.get('target_score', '未设定')} | 考试日期：{cfg.get('exam_date', '未设定')} | 每日可用：{cfg.get('daily_hours', 3)}h
- 当前水平：L={cfg.get('listening',0)} R={cfg.get('reading',0)} W={cfg.get('writing',0)} S={cfg.get('speaking',0)}

## 本周计划（使用 #id 来 update/delete）
{plan_table}

## 已知薄弱点
{'/'.join(w[:80] for w in weaknesses[:5]) if weaknesses else '暂无'}

## 最近练习
{'/'.join(f"{r.get('date','')} {r.get('skill','')} {r.get('score','')}" for r in recent[:5]) if recent else '暂无'}

用户说：{user_message}"""

    messages = []
    if conversation_history:
        for h in conversation_history[-10:]:
            role = "assistant" if h.get("role") in ("assistant", "examiner", "coach") else "user"
            content = h.get("content", h.get("text", ""))
            if content:
                messages.append({"role": role, "content": content})
    messages.append({"role": "user", "content": context})

    try:
        r = client.messages.create(
            model=get_model(), max_tokens=2048, temperature=0.5,
            system=PLAN_COACH_SYSTEM, messages=messages,
        )
        full_text = _get_text(r)

        # Parse plan_changes
        plan_changes = None
        reply = full_text
        match = re.search(r'```plan_changes\s*\n(.*?)\n```', full_text, re.DOTALL)
        if match:
            try:
                plan_changes = _json.loads(match.group(1))
                reply = full_text[:match.start()].strip()
            except (_json.JSONDecodeError, Exception):
                pass

        # Save to memory
        database.add_memory(f"用户: {user_message[:200]}", "plan_chat", "general", "low")
        database.add_memory(f"教练: {reply[:300]}", "plan_chat", "general", "low")

        return {"reply": reply, "plan_changes": plan_changes}
    except Exception as e:
        return {"reply": f"抱歉，AI 响应出错: {str(e)[:200]}", "plan_changes": None}
