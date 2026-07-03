# From LLM to AI Agents with LangChain & LangGraph — Jupyter Labs

ชุด Lab นี้ออกแบบสำหรับสอน AI Engineer / Backend Engineer / Data/ML Engineer ให้เข้าใจการสร้าง Agentic Workflow แบบ production-oriented ตั้งแต่พื้นฐาน LLM application ไปจนถึง LangGraph

## Why this version includes LangChain first

ก่อนเข้า LangGraph ผู้เรียนควรเข้าใจ LangChain พื้นฐานก่อน เพราะ LangChain คือชั้นประกอบ LLM application เช่น prompt, model abstraction, parser, runnable/LCEL, tool schema, agent harness, structured output และ RAG pipeline ส่วน LangGraph เข้ามาเมื่อ workflow ต้องมี state, loop, retry, persistence, human approval และ multi-agent orchestration

## Course map

| Lab | File | Topic |
|---|---|---|
| 00 | `00_course_overview.ipynb` | Course overview and teaching flow |
| 01 | `01_simple_tool_calling_agent.ipynb` | Plain Python tool-calling agent |
| 02 | `02_langchain_lcel_foundation.ipynb` | LangChain LCEL foundation |
| 03 | `03_langchain_tools_agents.ipynb` | LangChain tools and agent harness |
| 04 | `04_langchain_rag_structured_output.ipynb` | Mini-RAG and structured output |
| 05 | `05_react_error_handling.ipynb` | ReAct loop with error handling |
| 06 | `06_langgraph_stategraph.ipynb` | LangGraph StateGraph basics |
| 07 | `07_persistence_thread_id.ipynb` | Persistence and thread_id |
| 08 | `08_human_in_the_loop.ipynb` | Human-in-the-loop approval flow |
| 09 | `09_supervisor_multi_agent.ipynb` | Supervisor multi-agent architecture |

## Setup

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab
```

หรือใช้ script:

```bash
chmod +x run_jupyter_lab.sh
./run_jupyter_lab.sh
```

## Teaching plan

### Half-day version

- Lab 01: plain Python tool loop
- Lab 02: LangChain LCEL
- Lab 03: LangChain tools
- Lab 06: LangGraph StateGraph
- Lab 08: HITL concept walkthrough

### Full-day version

- Morning: Lab 01–04
- Afternoon: Lab 05–09

## Notes

- Most notebooks are API-key free by design and use fake/mock model functions.
- Provider-specific examples are included as optional commented cells.
- The goal is to teach architecture and engineering trade-offs before model/provider tuning.
