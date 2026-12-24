"""IELTS Study Agent — FastAPI Web Server."""

from __future__ import annotations

import json
import sys
from datetime import date, timedelta
from pathlib import Path

from typing import Optional
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import uvicorn

# Ensure local modules can be imported
sys.path.insert(0, str(Path(__file__).parent))

import database
import scoring
import ai

app = FastAPI(title="IELTS Study Agent", version="2.0.0")


# ═══════════════════════════════════════════════════════════════
# Startup
# ═══════════════════════════════════════════════════════════════

@app.on_event("startup")
async def startup():
    database.init_db()


# ═══════════════════════════════════════════════════════════════
# Request Models
# ═══════════════════════════════════════════════════════════════

class ConfigUpdate(BaseModel):
    target_score: Optional[float] = None
    exam_date: Optional[str] = None
    listening: Optional[float] = None
    reading: Optional[float] = None
    writing: Optional[float] = None
    speaking: Optional[float] = None
    daily_hours: Optional[float] = None


class PlanItem(BaseModel):
    skill: str
    task: str
    date: str = ""
    estimated_min: int = 30


class PlanToggle(BaseModel):
    completed: bool


class WritingSubmit(BaseModel):
    task_type: str = "Task 2"
    topic: str
    essay: str


class ReadingSubmit(BaseModel):
    correct: int
    total: int = 40
    title: str = ""
    error_tags: list[str] = []


class ListeningSubmit(BaseModel):
    correct: int
    total: int = 40
    section_scores: dict = {}
    error_tags: list[str] = []


class SpeakingSubmit(BaseModel):
    topic: str
    part: str = "Part 2"
    notes: str = ""
    self_score: float = 0


class VocabAdd(BaseModel):
    word: str
    definition: str = ""
    example: str = ""
    memory_anchor: str = ""


class VocabUpdate(BaseModel):
    word: str
    definition: str = ""
    example: str = ""
    memory_anchor: str = ""
    next_review: str = ""


class VocabReview(BaseModel):
    word: str
    quality: int  # 0-5


class CreatePack(BaseModel):
    topic_name: str  # e.g. "Globalization 全球化"
    topic_key: str = ""  # e.g. "globalization", auto-generated if empty
    seed_words: str = ""  # user-provided seed words, one per line
    band_level: str = "6.5-7.5"  # target band for word difficulty
    description: str = ""  # optional custom description


class MemoryAdd(BaseModel):
    content: str
    category: str = "note"
    skill: str = "general"
    priority: str = "medium"


# ═══════════════════════════════════════════════════════════════
# Dashboard API
# ═══════════════════════════════════════════════════════════════

@app.get("/api/dashboard")
def get_dashboard():
    return database.get_dashboard_stats()


@app.get("/api/config")
def get_config():
    return database.get_config()


@app.post("/api/config")
def update_config(data: ConfigUpdate):
    return database.update_config(**data.model_dump(exclude_none=True))


@app.put("/api/config")
def update_config_put(data: ConfigUpdate):
    return database.update_config(**data.model_dump(exclude_none=True))


# ═══════════════════════════════════════════════════════════════
# Plan API
# ═══════════════════════════════════════════════════════════════

@app.get("/api/plan")
def get_plan(date: str = ""):
    return database.get_plan(date)


@app.get("/api/plan/week")
def get_plan_week():
    return database.get_plan_week()


@app.post("/api/plan")
def add_plan(item: PlanItem):
    return database.add_plan_item(item.skill, item.task, item.date, item.estimated_min)


@app.post("/api/plan/{item_id}/toggle")
def toggle_plan(item_id: int, data: PlanToggle):
    return database.toggle_plan_item(item_id, data.completed)


@app.post("/api/plan/{item_id}/edit")
def edit_plan(item_id: int, data: dict):
    """Edit a plan item's fields."""
    database.update_plan_item(item_id, data)
    return {"ok": True}


@app.delete("/api/plan/{item_id}")
def delete_plan(item_id: int):
    database.delete_plan_item(item_id)
    return {"ok": True}


class PlanChatReq(BaseModel):
    message: str
    history: list = []


@app.post("/api/plan/chat")
def plan_chat(data: PlanChatReq):
    """Interactive plan coach chat with memory and auto-apply changes."""
    result = ai.chat_plan_coach(data.message, data.history)

    # Auto-apply plan changes
    failures = []
    if result.get("plan_changes"):
        for change in result["plan_changes"]:
            action = change.get("action")
            item = change.get("item", {})
            try:
                if action == "add":
                    database.add_plan_item(
                        skill=item.get("skill", "reading"),
                        task=item.get("task", ""),
                        date_str=item.get("date", ""),
                        estimated_min=item.get("estimated_min", 30),
                    )
                elif action == "update":
                    item_id = item.get("id")
                    if item_id:
                        update_data = {k: v for k, v in item.items() if k != "id"}
                        database.update_plan_item(item_id, update_data)
                elif action == "delete":
                    database.delete_plan_item(item.get("id", 0))
            except Exception as e:
                failures.append(f"{action} #{item.get('id','?')}: {e}")
    if failures:
        result["reply"] += f"\n\n⚠️ 部分操作失败：{'; '.join(failures)}"
    return result


@app.get("/api/plan/chat/history")
def get_plan_chat_history(limit: int = 50):
    """Load recent plan chat conversation."""
    return database.get_memories("plan_chat", limit)


@app.post("/api/plan/chat/clear")
def clear_plan_chat():
    """Clear plan chat history from memory."""
    database.clear_memories("plan_chat")
    return {"ok": True}


@app.post("/api/plan/generate")
def generate_plan():
    """AI generates a study plan and saves first week to DB."""
    plan = ai.generate_study_plan()

    # If AI failed but returned fallback, use the fallback
    if "fallback" in plan and not plan.get("first_week_plan"):
        plan = plan["fallback"]

    # Check if we still have ai_unavailable marker (double fallback)
    if plan.get("ai_unavailable") and "fallback" in plan:
        plan = plan["fallback"]

    # Save first week tasks
    first_week = plan.get("first_week_plan", [])
    if not first_week:
        # Generate default tasks from phases if first_week_plan is missing
        import datetime
        today = datetime.date.today()
        phases = plan.get("phases", [])
        if phases:
            daily_tasks = phases[0].get("daily_tasks", [])
            for i, task in enumerate(daily_tasks[:7]):
                skill_map = {"听力": "listening", "阅读": "reading", "写作": "writing", "口语": "speaking", "背": "vocab", "词汇": "vocab"}
                skill = "reading"
                for cn, en in skill_map.items():
                    if cn in task: skill = en; break
                d = (today + datetime.timedelta(days=i)).isoformat()
                database.add_plan_item(skill=skill, task=task, date_str=d, estimated_min=30)
    else:
        for task in first_week:
            database.add_plan_item(
                skill=task.get("skill", "reading"),
                task=task.get("task", ""),
                date_str=task.get("date", ""),
                estimated_min=task.get("estimated_min", 30),
            )

    # Save strategy to memory
    if plan.get("strategy"):
        database.add_memory(plan["strategy"], "strategy", "general", "high")

    # Add indicator if this was a fallback
    if plan.get("ai_unavailable"):
        plan["warning"] = "AI 当前不可用，使用模板计划。连接 API 后点击「重新生成」获得个性化计划。"

    return plan


# ═══════════════════════════════════════════════════════════════
# Practice API
# ═══════════════════════════════════════════════════════════════

@app.get("/api/practice/history")
def get_history(skill: str = "", limit: int = 20, offset: int = 0):
    return database.get_practice_history(skill, limit, offset)


@app.get("/api/practice/history/{record_id}")
def get_history_detail(record_id: int):
    """Get full detail for a single practice record, including writing feedback."""
    record = database.get_practice_by_id(record_id)
    if not record:
        raise HTTPException(404, f"Record {record_id} not found")
    # If writing, fetch the linked writing_log by ID from detail
    if record["skill"] == "writing":
        wid = record.get("detail", {}).get("writing_log_id")
        if wid:
            writings = database.get_writing_by_id(wid)
            if writings:
                record["writing_detail"] = [writings]
    return record


# ── Writing ───────────────────────────────────────────────────

@app.post("/api/writing/score")
def writing_score(data: WritingSubmit):
    """Submit essay for AI scoring."""
    result = ai.score_writing(data.task_type, data.topic, data.essay)
    # Check for AI-unavailable fallback (nested or top-level)
    if result.get("ai_unavailable") or result.get("fallback", {}).get("ai_unavailable"):
        return result.get("fallback", result)
    if "error" in result:
        fb = result.get("fallback", {})
        if fb:
            return fb
        raise HTTPException(500, f"AI scoring failed: {result['error']}")

    tr = result.get("tr", 0)
    cc = result.get("cc", 0)
    lr = result.get("lr", 0)
    gra = result.get("gra", 0)

    database.add_writing(
        task_type=data.task_type,
        topic=data.topic,
        essay=data.essay,
        tr=tr, cc=cc, lr=lr, gra=gra,
        feedback=result.get("sentence_feedback", ""),
    )

    # Auto-detect weakest dimension and save as coach memory
    dims = {"TR": tr, "CC": cc, "LR": lr, "GRA": gra}
    weakest = min(dims, key=dims.get)
    weakest_val = dims[weakest]
    database.add_memory(
        f"写作{data.task_type} TR={tr} CC={cc} LR={lr} GRA={gra} 总分{result.get('total',0)} | 最弱维度: {weakest}({weakest_val})",
        "observation", "writing", "high",
    )
    if weakest_val < 6.0:
        database.add_memory(
            f"写作{weakest}维度仅{weakest_val}分，急需专项训练",
            "weakness", "writing", "high",
        )

    return result


@app.get("/api/writing/history")
def writing_history(limit: int = 20):
    return database.get_writing_history(limit)


# ── Reading ───────────────────────────────────────────────────

@app.post("/api/reading/score")
def reading_score(data: ReadingSubmit):
    """Score reading by raw-to-band conversion."""
    result = scoring.score_reading(data.correct, data.total)
    database.add_practice_log("reading", data.title or "阅读练习", result["band"], result)
    for tag in data.error_tags:
        database.add_error("reading", tag)
    return result


# ── Listening ─────────────────────────────────────────────────

@app.post("/api/listening/score")
def listening_score(data: ListeningSubmit):
    """Score listening by raw-to-band conversion."""
    result = scoring.score_listening(data.correct, data.total)
    detail = {**result, "section_scores": data.section_scores}
    database.add_practice_log("listening", "听力练习", result["band"], detail)
    for tag in data.error_tags:
        database.add_error("listening", tag)
    return result


# ── Speaking ──────────────────────────────────────────────────

@app.post("/api/speaking/practice")
def speaking_practice(data: SpeakingSubmit):
    """Log a speaking practice session."""
    database.add_practice_log("speaking", f"{data.part} - {data.topic}", data.self_score, {
        "topic": data.topic, "part": data.part, "notes": data.notes,
    })
    return {"ok": True, "topic": data.topic, "part": data.part}


@app.get("/api/speaking/topics")
def speaking_topics():
    """Get random speaking topics."""
    import random
    part1 = [
        "你的家乡在哪里？", "你喜欢什么类型的音乐？", "你平时怎么去上学/上班？",
        "你喜欢做饭吗？", "你最近读的一本书是什么？", "你最喜欢的季节？",
        "你养宠物吗？", "你周末通常做什么？",
    ]
    part2 = [
        "Describe a memorable trip you have taken.",
        "Describe a person who has influenced you.",
        "Describe a skill you would like to learn.",
        "Describe a gift you received that was special.",
        "Describe a place you would like to visit.",
        "Describe a book that you enjoyed reading.",
        "Describe a celebration you attended.",
        "Describe a difficult decision you made.",
    ]
    return {
        "part1": random.sample(part1, min(3, len(part1))),
        "part2": random.choice(part2),
    }


# ═══════════════════════════════════════════════════════════════
# Vocabulary API
# ═══════════════════════════════════════════════════════════════

@app.get("/api/vocab")
def get_vocab():
    return database.get_all_vocab()


@app.get("/api/vocab/due")
def get_vocab_due():
    return database.get_due_vocab()


@app.post("/api/vocab")
def add_vocab(data: VocabAdd):
    return database.add_vocab(data.word, data.definition, data.example, data.memory_anchor)


@app.put("/api/vocab")
def update_vocab(data: VocabUpdate):
    return database.update_vocab_entry(data.word, data.definition, data.example, data.memory_anchor, data.next_review)


@app.delete("/api/vocab/{word}")
def delete_vocab(word: str):
    return database.delete_vocab(word)


@app.get("/api/vocab/lookup")
def lookup_word(word: str):
    """Multi-source dictionary lookup: Oxford → Cambridge → Free API."""
    import urllib.request, urllib.error
    word = word.strip()
    if not word:
        return {"definition": "", "example": "", "error": "请输入单词"}

    # Try sources in order; return first definition found
    last_error = ""
    for source, fetcher in _LOOKUP_SOURCES:
        try:
            result = fetcher(word)
            if result and result.get("definition"):
                result["source"] = source
                return result
            if result and result.get("error"):
                last_error = result["error"]  # save error, keep trying next source
                continue
        except Exception:
            continue

    return {"definition": "", "example": "", "error": last_error or f"所有词典均未收录「{word}」"}


def _lookup_oxford(word: str) -> Optional[dict]:
    """Scrape Oxford Learner's Dictionary (oxfordlearnersdictionaries.com)."""
    import urllib.request, urllib.error
    import re
    url = f"https://www.oxfordlearnersdictionaries.com/definition/english/{urllib.parse.quote(word.lower())}"
    req = urllib.request.Request(url, headers={
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Accept": "text/html",
    })
    try:
        with urllib.request.urlopen(req, timeout=8) as resp:
            html = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return {"definition": "", "example": "", "error": f"牛津词典未收录「{word}」"}
        return None
    except Exception:
        return None

    if "We did not find" in html or "didn't find" in html.lower():
        return {"definition": "", "example": "", "error": f"牛津词典未收录「{word}」"}

    # Extract definition (first .def span — may have extra attributes)
    def_match = re.search(r'<span[^>]*class="def"[^>]*>(.*?)</span>', html)
    # Extract example (first .x span)
    ex_matches = re.findall(r'<span[^>]*class="x"[^>]*>(.*?)</span>', html)
    # Extract phonetic
    phon_match = re.search(r'<span[^>]*class="(?:phon|phons_n_am|phons_br)"[^>]*>/(.*?)/</span>', html)
    # Extract part of speech
    pos_match = re.search(r'<span[^>]*class="pos"[^>]*>(.*?)</span>', html)

    definition = def_match.group(1).strip() if def_match else ""
    definition = re.sub(r'<[^>]+>', '', definition)  # strip any inner tags
    example = ""
    for ex in (ex_matches or []):
        clean = re.sub(r'<[^>]+>', '', ex).strip()
        if clean and len(clean) > 10:
            example = clean
            break
    phonetic = phon_match.group(1) if phon_match else ""
    pos = pos_match.group(1).strip() if pos_match else ""

    if not definition:
        return None  # try next source

    return {
        "definition": definition,
        "example": example,
        "phonetic": phonetic,
        "pos": pos,
    }


def _lookup_cambridge(word: str) -> Optional[dict]:
    """Scrape Cambridge Dictionary (dictionary.cambridge.org)."""
    import urllib.request, urllib.error
    import re
    url = f"https://dictionary.cambridge.org/dictionary/english/{urllib.parse.quote(word.lower())}"
    req = urllib.request.Request(url, headers={
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    })
    try:
        with urllib.request.urlopen(req, timeout=8) as resp:
            html = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        return None
    except Exception:
        return None

    if "not match any entry" in html:
        return None

    # Extract first definition block
    def_match = re.search(r'<div class="def ddef_d db">(.*?)</div>', html)
    ex_match = re.search(r'<span class="eg deg">(.*?)</span>', html)
    phon_match = re.search(r'<span class="ipa dipa lpr-2 lpl-1">/(.*?)/</span>', html)

    definition = re.sub(r'<[^>]+>', '', def_match.group(1)).strip() if def_match else ""
    example = re.sub(r'<[^>]+>', '', ex_match.group(1)).strip() if ex_match else ""
    phonetic = phon_match.group(1) if phon_match else ""

    if not definition:
        return None

    return {
        "definition": definition,
        "example": example,
        "phonetic": phonetic,
    }


def _lookup_free_api(word: str) -> Optional[dict]:
    """Fallback: free Dictionary API (Wiktionary-based)."""
    import urllib.request, urllib.error
    url = f"https://api.dictionaryapi.dev/api/v2/entries/en/{urllib.parse.quote(word)}"
    req = urllib.request.Request(url, headers={"User-Agent": "IELTS-Study-Agent/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read())
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return {"definition": "", "example": "", "error": f"所有词典均未收录「{word}」"}
        return None
    except Exception:
        return None

    if isinstance(data, dict) and "title" in data:
        return {"definition": "", "example": "", "error": f"所有词典均未收录「{word}」"}
    if not data or not isinstance(data, list):
        return None

    entry = data[0]
    meanings = entry.get("meanings", [])
    definition = ""
    example = ""
    phonetic = ""
    for p in entry.get("phonetics", []):
        if p.get("text"): phonetic = p["text"]; break
    for m in meanings:
        for d in m.get("definitions", []):
            if d.get("definition") and not definition:
                definition = d["definition"]
            if d.get("example") and not example:
                example = d["example"]
            if definition and example:
                break
        if definition:
            break

    return {
        "definition": definition or "",
        "example": example or "",
        "phonetic": phonetic,
    }


# Ordered list of lookup sources (first success wins)
_LOOKUP_SOURCES = [
    ("牛津 OLD", _lookup_oxford),
    ("剑桥 Cambridge", _lookup_cambridge),
    ("免费词典 API", _lookup_free_api),
]


# ═══════════════════════════════════════════════════════════════
# Preset Vocabulary Packs
# ═══════════════════════════════════════════════════════════════

# ── Vocab pack persistence ────────────────────────────────────

PACKS_FILE = database.DB_PATH.parent / "vocab_packs.json"

def _load_packs() -> dict:
    """Load custom packs from JSON, merge with built-in defaults."""
    builtin = _builtin_packs()
    if PACKS_FILE.exists():
        try:
            with open(PACKS_FILE, 'r') as f:
                custom = json.load(f)
            # Merge: custom overrides builtin with same key
            merged = {**builtin, **custom}
            return merged
        except Exception:
            pass
    return builtin

def _save_custom_packs(packs: dict):
    """Save only custom packs (not built-in) to JSON."""
    builtin_keys = set(_builtin_packs().keys())
    custom = {k: v for k, v in packs.items() if k not in builtin_keys}
    try:
        with open(PACKS_FILE, 'w') as f:
            json.dump(custom, f, ensure_ascii=False, indent=2)
    except Exception:
        pass

def _builtin_packs() -> dict:
    """Return built-in vocabulary packs."""
    return {
    "education": {
        "name": "Education 教育类",
        "description": "写作 Task 2 教育话题核心词 (30词)",
        "words": [
            {"word": "curriculum", "definition": "课程体系", "example": "The school curriculum should include more practical skills."},
            {"word": "pedagogy", "definition": "教学法", "example": "Modern pedagogy emphasizes student-centered learning."},
            {"word": "literacy", "definition": "读写能力；素养", "example": "Financial literacy should be taught from an early age."},
            {"word": "vocational", "definition": "职业的", "example": "Vocational training provides practical skills for employment."},
            {"word": "compulsory", "definition": "义务的；强制的", "example": "Education is compulsory for children aged 5-16."},
            {"word": "tertiary", "definition": "高等的（教育）", "example": "Tertiary education has become increasingly expensive."},
            {"word": "scholastic", "definition": "学业的", "example": "Scholastic achievement is not the only measure of success."},
            {"word": "rote", "definition": "死记硬背", "example": "Rote learning is being replaced by critical thinking."},
            {"word": "cognitive", "definition": "认知的", "example": "Play is essential for cognitive development in children."},
            {"word": "extracurricular", "definition": "课外的", "example": "Extracurricular activities build teamwork and leadership."},
        ],
    },
    "environment": {
        "name": "Environment 环境类",
        "description": "写作 Task 2 环境话题核心词 (10词)",
        "words": [
            {"word": "sustainable", "definition": "可持续的", "example": "Sustainable development balances economic growth and environmental protection."},
            {"word": "biodiversity", "definition": "生物多样性", "example": "Deforestation threatens biodiversity in tropical regions."},
            {"word": "emissions", "definition": "排放（物）", "example": "Carbon emissions must be reduced to combat climate change."},
            {"word": "renewable", "definition": "可再生的", "example": "Solar and wind are the most promising renewable energy sources."},
            {"word": "conservation", "definition": "保护（自然资源）", "example": "Wildlife conservation requires international cooperation."},
            {"word": "degradation", "definition": "退化；恶化", "example": "Soil degradation affects food security worldwide."},
            {"word": "footprint", "definition": "足迹；影响", "example": "We should all try to reduce our carbon footprint."},
            {"word": "depletion", "definition": "耗尽", "example": "The depletion of natural resources is a growing concern."},
            {"word": "ecosystem", "definition": "生态系统", "example": "Coral reefs are among the most fragile ecosystems."},
            {"word": "mitigate", "definition": "缓解；减轻", "example": "Planting trees helps mitigate the effects of pollution."},
        ],
    },
    "technology": {
        "name": "Technology 科技类",
        "description": "写作 Task 2 科技话题核心词 (10词)",
        "words": [
            {"word": "innovation", "definition": "创新", "example": "Technological innovation has transformed the workplace."},
            {"word": "automation", "definition": "自动化", "example": "Automation threatens jobs in manufacturing and retail."},
            {"word": "artificial", "definition": "人工的", "example": "Artificial intelligence is reshaping healthcare and education."},
            {"word": "ubiquitous", "definition": "无处不在的", "example": "Smartphones have become ubiquitous in modern society."},
            {"word": "obsolete", "definition": "过时的", "example": "Many traditional skills are becoming obsolete."},
            {"word": "breakthrough", "definition": "突破", "example": "This discovery represents a major scientific breakthrough."},
            {"word": "surveillance", "definition": "监控", "example": "Digital surveillance raises serious privacy concerns."},
            {"word": "algorithm", "definition": "算法", "example": "Algorithms increasingly influence what information we see."},
            {"word": "interactive", "definition": "互动的", "example": "Interactive technology enhances the learning experience."},
            {"word": "cybersecurity", "definition": "网络安全", "example": "Cybersecurity is a top priority for governments worldwide."},
        ],
    },
    "health": {
        "name": "Health 健康类",
        "description": "写作 Task 2 健康话题核心词 (15词)",
        "words": [
            {"word": "sedentary", "definition": "久坐的", "example": "A sedentary lifestyle increases the risk of chronic disease."},
            {"word": "obesity", "definition": "肥胖", "example": "Childhood obesity has reached epidemic levels."},
            {"word": "chronic", "definition": "慢性的", "example": "Chronic diseases account for most healthcare spending."},
            {"word": "mental", "definition": "心理的", "example": "Mental health is as important as physical health."},
            {"word": "nutrition", "definition": "营养", "example": "Good nutrition is the foundation of a healthy life."},
            {"word": "diagnosis", "definition": "诊断", "example": "Early diagnosis significantly improves treatment outcomes."},
            {"word": "therapeutic", "definition": "治疗的", "example": "Exercise has therapeutic benefits for depression."},
            {"word": "epidemic", "definition": "流行病；泛滥", "example": "We face an epidemic of stress-related illnesses."},
            {"word": "immunity", "definition": "免疫力", "example": "Vaccination strengthens herd immunity."},
            {"word": "prescription", "definition": "处方", "example": "Overuse of prescription drugs is a growing problem."},
            {"word": "wellbeing", "definition": "健康；福祉", "example": "Workplace wellbeing programs improve productivity."},
            {"word": "ailment", "definition": "疾病（轻症）", "example": "Common ailments like colds can be treated at home."},
            {"word": "preventive", "definition": "预防性的", "example": "Preventive care reduces long-term healthcare costs."},
            {"word": "addiction", "definition": "成瘾", "example": "Smartphone addiction affects mental health."},
            {"word": "contagious", "definition": "传染性的", "example": "The flu is highly contagious in winter months."},
        ],
    },
    "society": {
        "name": "Society 社会类",
        "description": "写作 Task 2 社会话题核心词 (15词)",
        "words": [
            {"word": "demographic", "definition": "人口结构的", "example": "Demographic shifts are reshaping the workforce."},
            {"word": "urbanization", "definition": "城市化", "example": "Rapid urbanization has strained public infrastructure."},
            {"word": "inequality", "definition": "不平等", "example": "Income inequality has widened in many countries."},
            {"word": "marginalized", "definition": "被边缘化的", "example": "Programs should support marginalized communities."},
            {"word": "cosmopolitan", "definition": "国际化的", "example": "London is one of the world's most cosmopolitan cities."},
            {"word": "multicultural", "definition": "多元文化的", "example": "Multicultural societies benefit from diverse perspectives."},
            {"word": "integration", "definition": "融入；整合", "example": "The integration of immigrants enriches society."},
            {"word": "aging", "definition": "老龄化", "example": "An aging population puts pressure on healthcare systems."},
            {"word": "welfare", "definition": "福利", "example": "Social welfare programs reduce poverty."},
            {"word": "discrimination", "definition": "歧视", "example": "Age discrimination in hiring is widespread."},
            {"word": "empowerment", "definition": "赋权", "example": "Education is key to women's empowerment."},
            {"word": "census", "definition": "人口普查", "example": "The national census is conducted every decade."},
            {"word": "diversity", "definition": "多样性", "example": "Cultural diversity strengthens innovation."},
            {"word": "polarization", "definition": "两极分化", "example": "Political polarization threatens social cohesion."},
            {"word": "grassroots", "definition": "基层的", "example": "Grassroots movements drive social change."},
        ],
    },
    "work": {
        "name": "Work & Economy 工作经济类",
        "description": "写作 Task 2 工作经济话题核心词 (15词)",
        "words": [
            {"word": "automation", "definition": "自动化", "example": "Automation is transforming traditional industries."},
            {"word": "gig", "definition": "零工", "example": "The gig economy offers flexibility but little security."},
            {"word": "freelance", "definition": "自由职业的", "example": "Freelance work has grown rapidly in the digital age."},
            {"word": "entrepreneur", "definition": "企业家", "example": "Entrepreneurs drive innovation and job creation."},
            {"word": "remuneration", "definition": "报酬", "example": "Fair remuneration motivates employee performance."},
            {"word": "productivity", "definition": "生产力", "example": "Technology has boosted workplace productivity."},
            {"word": "redundancy", "definition": "裁员", "example": "Automation may lead to widespread redundancy."},
            {"word": "apprenticeship", "definition": "学徒制", "example": "Apprenticeships provide hands-on vocational training."},
            {"word": "inflation", "definition": "通货膨胀", "example": "Rising inflation has eroded purchasing power."},
            {"word": "outsourcing", "definition": "外包", "example": "Outsourcing reduces costs but can affect quality."},
            {"word": "commute", "definition": "通勤", "example": "Remote work eliminates the daily commute."},
            {"word": "turnover", "definition": "人员流动率", "example": "High staff turnover indicates poor management."},
            {"word": "subsidize", "definition": "补贴", "example": "Governments subsidize renewable energy projects."},
            {"word": "fiscal", "definition": "财政的", "example": "Fiscal policy affects employment rates."},
            {"word": "recession", "definition": "经济衰退", "example": "The recession led to widespread job losses."},
        ],
    },
    "travel": {
        "name": "Travel & Tourism 旅行类",
        "description": "口语 Part 2 旅行话题 + 写作旅游类核心词 (12词)",
        "words": [
            {"word": "itinerary", "definition": "行程", "example": "Our itinerary included visits to three national parks."},
            {"word": "hospitality", "definition": "好客； hospitality industry 酒店业", "example": "The local hospitality made our trip unforgettable."},
            {"word": "pilgrimage", "definition": "朝圣；朝圣之旅", "example": "The temple attracts thousands of pilgrims each year."},
            {"word": "excursion", "definition": "短途旅行", "example": "We took a day excursion to a nearby island."},
            {"word": "offbeat", "definition": "小众的；非常规的", "example": "I prefer offbeat destinations over tourist traps."},
            {"word": "picturesque", "definition": "风景如画的", "example": "The village is set in a picturesque valley."},
            {"word": "bustling", "definition": "熙熙攘攘的", "example": "The market was bustling with activity."},
            {"word": "backpacking", "definition": "背包旅行", "example": "Backpacking through Southeast Asia was life-changing."},
            {"word": "jetlag", "definition": "时差反应", "example": "It took me three days to recover from jetlag."},
            {"word": "souvenir", "definition": "纪念品", "example": "I brought back handmade souvenirs from the trip."},
            {"word": "ecotourism", "definition": "生态旅游", "example": "Ecotourism supports conservation and local communities."},
            {"word": "landmark", "definition": "地标", "example": "The Eiffel Tower is Paris's most famous landmark."},
        ],
    },
    "crime": {
        "name": "Crime & Law 犯罪法律类",
        "description": "写作 Task 2 犯罪话题核心词 (12词)",
        "words": [
            {"word": "deterrent", "definition": "威慑", "example": "Harsh punishments serve as a deterrent to crime."},
            {"word": "rehabilitation", "definition": "改造；康复", "example": "Prison should focus on rehabilitation, not just punishment."},
            {"word": "recidivism", "definition": "再犯率", "example": "Education programs in prison reduce recidivism."},
            {"word": "delinquency", "definition": "（青少年）犯罪", "example": "Juvenile delinquency is often linked to poverty."},
            {"word": "surveillance", "definition": "监控", "example": "CCTV surveillance helps deter street crime."},
            {"word": "verdict", "definition": "裁决", "example": "The jury reached a unanimous verdict of guilty."},
            {"word": "legislation", "definition": "立法", "example": "New legislation aims to combat cybercrime."},
            {"word": "prosecute", "definition": "起诉", "example": "The company was prosecuted for environmental violations."},
            {"word": "comply", "definition": "遵守", "example": "All businesses must comply with safety regulations."},
            {"word": "violation", "definition": "违反", "example": "This is a clear violation of human rights."},
            {"word": "penalty", "definition": "处罚", "example": "The penalty for drunk driving includes license suspension."},
            {"word": "testimony", "definition": "证词", "example": "The witness gave compelling testimony in court."},
        ],
    },
}

# Initialize packs (built-in + custom from JSON)
VOCAB_PACKS = _load_packs()


@app.get("/api/vocab/packs")
def get_vocab_packs():
    """List available preset vocabulary packs."""
    return [
        {"id": k, "name": v["name"], "description": v["description"], "count": len(v["words"])}
        for k, v in VOCAB_PACKS.items()
    ]


@app.post("/api/vocab/packs/create")
def create_vocab_pack(data: CreatePack):
    """Create a new vocabulary pack. AI auto-fills words if seed words are provided."""
    topic_key = data.topic_key.strip() or data.topic_name.strip().lower().replace(" ", "_").replace("/", "_")
    # Check for duplicates
    if topic_key in VOCAB_PACKS:
        raise HTTPException(409, f"词包 '{topic_key}' 已存在，请先删除或使用不同的名称")

    seed_words = [w.strip() for w in data.seed_words.split("\n") if w.strip()]

    # If user provided some seed words, let AI expand the pack
    client = ai.get_client()
    words = []
    if client and seed_words:
        prompt = f"""你是一个雅思词汇专家。用户正在创建一个雅思话题词包。

话题：{data.topic_name}
目标分数段：{data.band_level}
用户提供的种子词汇：{', '.join(seed_words)}

请基于这些种子词汇，扩展成一个完整的 10-15 词话题词包。保留所有种子词汇，再补充同话题高频雅思词汇。
每个词给出：word（英文）、definition（中文释义）、example（雅思风格例句）。

仅输出 JSON：
{{
  "words": [
    {{"word": "...", "definition": "中文释义", "example": "例句"}},
    ...
  ]
}}"""
        try:
            r = client.messages.create(
                model=ai.get_model(), max_tokens=2048, temperature=0.3,
                system="只输出 JSON。",
                messages=[{"role": "user", "content": prompt}],
            )
            result = ai._parse_json(ai._get_text(r))
            words = result.get("words", [])
        except Exception:
            pass  # Fall back to seed words only

    # If AI didn't work or no client, use seed words with basic entries
    if not words and seed_words:
        words = [{"word": w, "definition": "", "example": ""} for w in seed_words]

    if not words:
        raise HTTPException(400, "请至少提供 1 个种子词汇")

    VOCAB_PACKS[topic_key] = {
        "name": data.topic_name,
        "description": data.description or f"用户创建 ({len(words)}词, Band {data.band_level})",
        "words": words,
    }
    _save_custom_packs(VOCAB_PACKS)

    return {
        "id": topic_key,
        "name": data.topic_name,
        "description": VOCAB_PACKS[topic_key]["description"],
        "count": len(words),
        "words": words,
    }


@app.post("/api/vocab/packs/{pack_id}")
def import_vocab_pack(pack_id: str):
    """Batch-import a preset vocabulary pack."""
    if pack_id not in VOCAB_PACKS:
        raise HTTPException(404, f"Pack '{pack_id}' not found")
    imported = 0
    skipped = 0
    for w in VOCAB_PACKS[pack_id]["words"]:
        r = database.add_vocab(w["word"], w["definition"], w["example"])
        if "error" in r:
            skipped += 1
        else:
            imported += 1
    return {"imported": imported, "skipped": skipped, "pack": VOCAB_PACKS[pack_id]["name"]}


@app.get("/api/vocab/packs/{pack_id}")
def preview_vocab_pack(pack_id: str):
    """Preview words inside a vocabulary pack."""
    if pack_id not in VOCAB_PACKS:
        raise HTTPException(404, f"Pack '{pack_id}' not found")
    pack = VOCAB_PACKS[pack_id]
    return {
        "id": pack_id,
        "name": pack["name"],
        "description": pack["description"],
        "count": len(pack["words"]),
        "words": pack["words"],
    }


@app.delete("/api/vocab/packs/{pack_id}")
def delete_vocab_pack(pack_id: str):
    """Delete a vocabulary pack (built-in or dynamic)."""
    if pack_id not in VOCAB_PACKS:
        raise HTTPException(404, f"Pack '{pack_id}' not found")
    name = VOCAB_PACKS[pack_id]["name"]
    del VOCAB_PACKS[pack_id]
    _save_custom_packs(VOCAB_PACKS)
    return {"deleted": pack_id, "name": name}


class TextExtractReq(BaseModel):
    text: str
    topic: str = ""  # optional: specify a topic name, AI auto-detects if empty


@app.post("/api/vocab/extract-from-text")
def extract_vocab_from_text(data: TextExtractReq):
    """AI extracts topic vocabulary from essay/article text, grouped by topic."""
    if not data.text or len(data.text.strip()) < 50:
        raise HTTPException(400, "文本太短，至少 50 字符")

    client = ai.get_client()
    if not client:
        raise HTTPException(503, "AI 未连接")

    prompt = f"""你是一个雅思词汇专家。从以下范文中提取 10-15 个雅思高分词汇和搭配。

范文：
{data.text[:3000]}

话题提示：{data.topic or '自动识别'}

要求：
1. 提取的词汇要适合雅思写作/口语使用
2. 给出中文释义和范文中的原句作为例句
3. 如果能识别话题领域（如教育、环境、科技、健康、社会、犯罪等），标注话题
4. 不要提取太基础的高中词汇（如 good, bad, important）

仅输出 JSON：
{{
  "topic": "识别出的话题名（英文key，如 education / environment / technology）",
  "topic_name": "话题中文名",
  "words": [
    {{"word": "...", "definition": "中文释义", "example": "范文原句"}},
    ...
  ]
}}"""

    try:
        r = client.messages.create(
            model=ai.get_model(), max_tokens=2048, temperature=0.3,
            system="只输出 JSON。",
            messages=[{"role": "user", "content": prompt}],
        )
        result = ai._parse_json(ai._get_text(r))

        topic = result.get("topic", "")
        topic_name = result.get("topic_name", topic or "自定义")
        words = result.get("words", [])

        if not words:
            return {"imported": 0, "skipped": 0, "topic": "", "message": "AI 未在文本中找到合适的雅思词汇"}

        imported = 0
        skipped = 0
        for w in words:
            word = w.get("word", "").strip()
            if not word: continue
            defn = w.get("definition", "")
            ex = w.get("example", "")
            res = database.add_vocab(word, defn, ex)
            if "error" in res: skipped += 1
            else: imported += 1

        # If new topic, register it as a dynamic pack
        if topic and topic not in VOCAB_PACKS:
            VOCAB_PACKS[topic] = {
                "name": topic_name,
                "description": f"从范文中智能提取 ({len(words)}词)",
                "words": words,
            }
            _save_custom_packs(VOCAB_PACKS)

        return {
            "imported": imported, "skipped": skipped,
            "topic": topic, "topic_name": topic_name,
            "words": words,
        }
    except Exception as e:
        raise HTTPException(500, f"AI 提取失败: {str(e)[:200]}")


@app.post("/api/vocab/review")
def review_vocab(data: VocabReview):
    return database.update_vocab(data.word, data.quality)


# ═══════════════════════════════════════════════════════════════
# Memory API
# ═══════════════════════════════════════════════════════════════

@app.get("/api/memory")
def get_memory(category: str = "", limit: int = 30):
    return database.get_memories(category, limit)


@app.post("/api/memory")
def add_memory(data: MemoryAdd):
    return database.add_memory(data.content, data.category, data.skill, data.priority)


# ═══════════════════════════════════════════════════════════════
# Error API
# ═══════════════════════════════════════════════════════════════

@app.get("/api/errors")
def get_errors(skill: str = ""):
    return database.get_errors(skill)


@app.post("/api/errors")
def add_error(skill: str, tag: str):
    database.add_error(skill, tag)
    return {"ok": True}


# ═══════════════════════════════════════════════════════════════
# Instant Feedback
# ═══════════════════════════════════════════════════════════════

@app.post("/api/feedback")
def get_feedback(skill: str, score_data: str = "{}"):
    try:
        data = json.loads(score_data)
    except json.JSONDecodeError:
        raise HTTPException(422, "Invalid score_data JSON")
    return ai.generate_instant_feedback(skill, data)


# ═══════════════════════════════════════════════════════════════
# Diagnostic Report
# ═══════════════════════════════════════════════════════════════

@app.post("/api/diagnosis/weekly")
def get_diagnostic_report():
    return ai.generate_diagnostic_report()


# ═══════════════════════════════════════════════════════════════
# Speaking Exam
# ═══════════════════════════════════════════════════════════════

@app.post("/api/speaking/start")
def start_speaking():
    return ai.start_speaking_exam()


class SpeakingContinue(BaseModel):
    history: list
    answer: str


@app.post("/api/speaking/continue")
def continue_speaking(data: SpeakingContinue):
    return ai.continue_speaking(data.history, data.answer)


class SpeakingScore(BaseModel):
    history: list


@app.post("/api/speaking/score")
def score_speaking(data: SpeakingScore):
    return ai.score_speaking_full(data.history)


# ═══════════════════════════════════════════════════════════════
# Writing Drill
# ═══════════════════════════════════════════════════════════════

@app.get("/api/writing/drill")
def get_writing_drill(dimension: str = "CC", current: float = 5.5, target: float = 7.0):
    return ai.generate_writing_drill(dimension, current, target)


# ═══════════════════════════════════════════════════════════════
# Reading/Listening Remediation
# ═══════════════════════════════════════════════════════════════

class RemediationReq(BaseModel):
    skill: str
    correct: int
    total: int
    band: float
    error_tags: list[str] = []


@app.post("/api/remediation")
def get_remediation(data: RemediationReq):
    return ai.generate_remediation_advice(data.skill, data.correct, data.total, data.band, data.error_tags)


# ═══════════════════════════════════════════════════════════════
# Backup
# ═══════════════════════════════════════════════════════════════

@app.post("/api/backup")
def backup_data():
    import zipfile
    db = database.DB_PATH
    if not db.exists():
        raise HTTPException(404, "数据库不存在")
    # Write to fixed path in data dir (cleaner than tempfile)
    backup_path = database.DB_PATH.parent / f"ielts-backup-{date.today().isoformat()}.zip"
    with zipfile.ZipFile(str(backup_path), "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(db, "ielts.db")
    return FileResponse(str(backup_path), media_type="application/zip",
                        filename=f"ielts-backup-{date.today().isoformat()}.zip")


# ═══════════════════════════════════════════════════════════════
# Status / Health
# ═══════════════════════════════════════════════════════════════

@app.get("/api/status")
def status():
    cfg = database.get_config()
    ai_ok = ai.get_client() is not None
    return {
        "ai_available": ai_ok,
        "model": ai.get_model(),
        "db_path": str(database.DB_PATH),
        "days_left": cfg.get("days_left", 0),
        "target": cfg.get("target_score", 0),
    }


# ═══════════════════════════════════════════════════════════════
# Serve static frontend
# ═══════════════════════════════════════════════════════════════

STATIC_DIR = Path(__file__).parent / "static"

@app.get("/")
async def serve_frontend():
    return FileResponse(STATIC_DIR / "index.html")


# ── Startup ───────────────────────────────────────────────────

if __name__ == "__main__":
    print("🎓 IELTS Study Agent — starting...")
    print(f"")
    print(f"   👉 浏览器打开: http://localhost:8000")
    print(f"")
    uvicorn.run("server:app", host="127.0.0.1", port=8000, log_level="info", reload=True, reload_dirs=[str(Path(__file__).parent)])
