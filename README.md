# IELTS Study Agent

A local, single-user study planner for IELTS candidates. Plan a session, practice, and use the results to choose what to review next. The interface is in Chinese.

一款以每日任务为入口的个人雅思备考工具。设定考试日期与目标分数后，可以安排练习、记录成绩、复习词汇，再根据薄弱项调整下一次任务。

## Try it locally / 本地体验

Use Python 3.11 or 3.12. From the project directory on macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python smoke_test.py
python server.py
```

Open <http://127.0.0.1:8000>. Start with a manual reading task, mark it complete, then record a practice score. No model key is needed for these local steps. Stop with Ctrl+C.

先新增一项阅读任务、完成打卡，再录入答对题数。仪表盘和历史记录用于回顾进度。建议使用独立的系统用户试用，已有本地学习库会被复用。

## Product tour / 功能与边界

| Workflow | What to look for |
|---|---|
| Planning / 计划 | Edit daily tasks, inspect weekly workload and check off progress. |
| Practice / 练习 | Estimate listening and academic reading bands on a 40-question scale. |
| Feedback / 反馈 | Optional model-assisted essay feedback and speaking practice. Speech input depends on browser support. |
| Review / 复习 | Vocabulary cards, topic packs, study history and achievement milestones. |

For model features, copy `.env.example` to `.env` and set API_KEY and MODEL to a supported model ID. Leave BASE_URL empty for the Anthropic SDK default or use a trusted Anthropic Messages compatible base URL. Use one provider at a time. Never commit credentials. API charges may apply.

AI 功能需要自行设置模型和密钥。作文、口语转写、学习记录等可能发给模型服务商。查词使用外部网站，图表依赖 CDN，语音识别可能由浏览器服务商处理。请使用虚构示例，勿输入敏感资料。分数仅供练习，非官方考试结果。

## Implementation / 技术实现

- server.py — FastAPI endpoints and web entry point.
- database.py — SQLite storage under ~/.ielts/ alongside custom vocabulary packs.
- ai.py — model calls, feedback prompts and structured response parsing.
- scoring.py — approximate score conversion. The review copy fixes the missing 40/40 entry.
- static/index.html — browser UI with Chart.js and local achievement state.
- smoke_test.py — local page, task persistence and score boundary checks with a temporary database.

Local use only. No multi-user isolation. Do not expose the server to the internet. Browser, speech, dictionary and live model workflows require separate testing.
