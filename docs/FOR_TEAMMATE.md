# Lab 5 — інструкція для Block 2 (eval + ablations + звіт)

Привіт! Цей репозиторій містить готовий **агент + MCP** (Block 1). Твоя частина — **оцінка, абляції та фінальний звіт**.

Репозиторій: https://github.com/geeeeenccc/NLP_lab5.git

---

## 1. Клонування та середовище

```powershell
git clone https://github.com/geeeeenccc/NLP_lab5.git
cd NLP_lab5

py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-lab5.txt -r requirements-agent.txt -r requirements-dev.txt

ollama pull qwen3.5:4b
```

Переконайся, що **Ollama запущена** (іконка в треї). Додаткові `$env:LAB5_USE_OLLAMA` **не потрібні** — Ollama вже дефолт.

---

## 2. Як працює агент (коротко)

- Користувач пише **довільний текст** (як у ChatGPT), без меню задач.
- Граф: `plan` → `research` ↔ `tools` → `validate` → `prepare_answer`.
- Інструменти: arXiv, Semantic Scholar (пошук + цитування), валідація id, нотатки.
- Trajectories: `.data/trajectories/<thread_id>.jsonl`

Перевірка, що все живе:

```powershell
py -m agent --list-tools
py -m agent --no-fetch "What is arXiv paper 1706.03762 about?"
```

Очікувана відповідь: про **Attention Is All You Need** / Transformer, `Validated ids: ['1706.03762']`.

---

## 3. Eval set (≥30 задач)

Створи `eval/tasks.json` на основі `eval/tasks.example.json`.

### Вимоги до задач (згідно з зауваженнями викладача)

1. **Вільна формулювання** — не `task_type: "arxiv_lookup"`, а нормальні речення українською/англійською.
2. **Різні типи інтенту:**
   - один paper за id;
   - пошук теми;
   - **топ-N за цитуваннями + рік** (Semantic Scholar);
   - порівняння / огляд.
3. Поля (приклад):

```json
{
  "id": "lit-003",
  "question": "Знайди 5 найбільш цитованих статей про encoder-decoder за 2023 рік",
  "expected_topics": ["encoder-decoder"],
  "requires_citations": true,
  "notes": "needs semantic_scholar_search"
}
```

### Приклади питань для набору

| id | question |
|----|----------|
| lit-001 | What is arXiv paper 1706.03762 about? |
| lit-002 | Find 5 most cited papers on encoder-decoder from 2023 |
| lit-003 | Останні роботи з RAG для scientific QA |
| lit-004 | Порівняй підходи RLHF та DPO для alignment (2023–2025) |
| … | ще ≥26 варіацій |

---

## 4. Запуск batch eval (що реалізувати)

Рекомендований скрипт: `eval/run_eval.py` (твій код), який:

1. Читає `eval/tasks.json`.
2. Для кожної задачі: `thread_id = f"eval-{task_id}"`, виклик `py -m agent` або `app.ainvoke(...)`.
3. Зберігає: `final_answer`, `validated_ids`, `tool_calls_count`, час, шлях до trajectory та **structured log** у `logs/log_{model}_{task_id}.json` (CLI: `--task-id lit-001`).
4. Пише `eval/results.json` або CSV.

Псевдокод:

```python
import asyncio, json, time
from agent.graph import build_graph_async

async def run_one(task):
    app, _ = await build_graph_async()
    t0 = time.time()
    out = await app.ainvoke({...}, config={"configurable": {"thread_id": f"eval-{task['id']}"}, ...})
    return {"id": task["id"], "answer": out.get("final_answer"), "validated_ids": out.get("validated_ids"), "seconds": time.time()-t0}
```

**Увага:** один прогін ≈ **5–10 хв** на CPU Ollama; 30 задач = довго. Плануй нічний прогін або підмножину для абляцій.

---

## 5. Абляції (мінімум 2–3)

| Ablation | Як |
|----------|-----|
| Без citation validation | `REQUIRE_CITATION_VALIDATION=False` у `agent/config.py` або env |
| Без Semantic Scholar | прибрати `semantic_scholar_*` з доступних tools / mock |
| Без fetch MCP | вже `--no-fetch` |
| Менша модель | `ollama pull …` + інший tag (якщо є) |

Порівняй метрики: частка задач з `validated_ids`, якість відповіді (ручна оцінка 1–5 на підвибірці).

---

## 6. Semantic Scholar 429

Без API key S2 часто повертає **429**. Для eval:

- додай паузу між задачами (5–10 с);
- або ключ S2 (якщо додамо підтримку в `SemanticScholarClient`);
- для демо використовуй задачі з **arxiv id** — вони стабільніші.

---

## 7. Звіт (що включити)

1. Архітектура (діаграма з `docs/AGENT_SPEC.md`).
2. MCP tools — таблиця з `docs/TOOL_CONTRACTS.md`.
3. Eval methodology + таблиця результатів.
4. Абляції — таблиця «до/після».
5. Failure cases (S2 429, повільний Ollama, hallucination ids — як ловить `validate_citation_ids`).
6. Висновки + поділ роботи.

---

## 8. Корисні шляхи

| Що | Де |
|----|-----|
| Контракти tools | `docs/TOOL_CONTRACTS.md` |
| LangGraph spec | `docs/AGENT_SPEC.md` |
| Приклад tasks | `eval/tasks.example.json` |
| Trajectories | `.data/trajectories/` |
| Unit tests | `py -m pytest tests -v -m "not live"` |

Питання по агенту — до [твого імені/teammate contact].
