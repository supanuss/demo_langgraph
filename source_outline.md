# เอกสารประกอบการสอน: From LLM to AI Agents with LangChain & LangGraph

**กลุ่มเป้าหมาย:** AI Engineer, Backend Engineer, Data/ML Engineer ที่ต้องการออกแบบ Agentic Workflow สำหรับใช้งานจริง
**เป้าหมายของเอกสาร:** ทำให้ผู้เรียนเข้าใจว่าทำไม LLM ธรรมดายังไม่พอ, Agent เพิ่มอะไรเข้ามา, ปัญหาทางวิศวกรรมจริงคืออะไร, และทำไม LangGraph จึงเหมาะกับงานที่ต้องมี state, loop, tool, memory, human approval และ multi-agent orchestration

---

## 0. Big Picture: จาก Chatbot ไปสู่ Agentic System

LLM แบบเดิมทำหน้าที่หลักคือ “รับข้อความเข้า → คิดจาก context ที่ได้รับ → ตอบข้อความออก” แต่เมื่อเราต้องการให้ระบบทำงานจริง เช่น ค้นข้อมูลล่าสุด, อ่านฐานข้อมูล, ตรวจเอกสาร, เรียก API, ส่งอีเมล, แก้ไข ticket, หรือทำ workflow หลายขั้นตอน LLM เพียงตัวเดียวไม่พออีกต่อไป เพราะมันไม่มี memory ถาวร ไม่มี access โลกภายนอกโดยอัตโนมัติ และไม่สามารถลงมือทำ action เองได้หากไม่มีระบบรอบตัวมาช่วยจัดการ

แนวคิดของ **AI Agent** จึงเกิดขึ้นเพื่อยกระดับ LLM จาก “ตัวตอบคำถาม” เป็น “ตัวตัดสินใจและลงมือทำ” โดยมีองค์ประกอบสำคัญคือ model, instruction, memory/state, tools, control flow, guardrails และระบบตรวจสอบผลลัพธ์ OpenAI อธิบาย agent ในมุม production ว่าเป็นระบบที่สามารถ reason through ambiguity, take action across tools และจัดการ multi-step tasks ได้ โดยต้องออกแบบเครื่องมือ คำสั่ง orchestration และ guardrails ให้ปลอดภัยและคาดเดาได้

---

# Phase 1: Intro & Foundation

## ปูพื้นฐานและปรับความเข้าใจให้ตรงกัน

Phase นี้ต้องทำให้ผู้เรียนเห็น “ปัญหา” ก่อนเห็น “เครื่องมือ” เพราะถ้าเริ่มจาก LangGraph ทันที ผู้เรียนจะรู้แค่ว่าใช้ library อย่างไร แต่ไม่เข้าใจว่าทำไม architecture ต้องซับซ้อนขึ้น

---

## 1.1 ข้อจำกัดของ LLM: จุดเริ่มต้นของปัญหา

### 1.1.1 Statelessness: LLM ไม่มีความจำโดยธรรมชาติ

LLM ไม่ได้จำ conversation หรือ application state ข้าม request ได้เอง ทุกครั้งที่เรียก model เราต้องส่ง context เข้าไปใหม่ เช่น system prompt, chat history, retrieved documents, user profile, tool result หรือ state อื่น ๆ หากไม่ส่งเข้าไป model ก็ไม่มีทางรู้ว่าก่อนหน้านี้เกิดอะไรขึ้น

ในระบบจริง memory ไม่ได้หมายถึง “chat history อย่างเดียว” แต่แบ่งได้เป็นอย่างน้อย 2 ระดับ คือ short-term memory และ long-term memory โดย LangChain/LangGraph อธิบายว่า short-term memory มักเป็น thread-scoped memory ที่เก็บสถานะของ conversation ปัจจุบัน ส่วน long-term memory ใช้เก็บข้อมูลที่อยู่ข้าม session เช่น user preference, facts หรือ shared knowledge

**ตัวอย่างสำหรับสอน:**
ถ้าผู้ใช้บอกว่า “ผมใช้ยา sertraline อยู่” แล้วอีก 10 นาทีถามว่า “ยานี้ตีกับ tramadol ไหม” ถ้าระบบไม่เก็บหรือไม่ส่ง context เดิมกลับเข้า model ตัว model จะไม่รู้ว่า “ยานี้” หมายถึง sertraline

**Engineering takeaway:**
Memory ต้องถูกออกแบบเป็นระบบ ไม่ใช่แค่เอา conversation history ทั้งหมดโยนเข้า prompt เพราะ context window มีจำกัด, token cost สูง, latency เพิ่ม และ long conversation อาจทำให้ model distracted จากข้อมูลเก่าหรือข้อมูลไม่เกี่ยวข้องได้

---

### 1.1.2 LLM ถูกตัดขาดจากโลกภายนอก

LLM โดยตัวมันเองไม่สามารถค้นเว็บล่าสุด, อ่าน database ภายใน, ตรวจสถานะ order, query Kubernetes cluster, หรือเรียก API ได้ หากไม่มี tool layer มาช่วย LangChain อธิบายว่า tools ทำให้ agent สามารถ fetch real-time data, execute code, query external databases และ take actions in the world ได้ โดย tools คือ callable functions ที่มี input/output ชัดเจน และ model จะตัดสินใจเองว่าจะเรียก tool เมื่อใดจาก context ที่ได้รับ

**ตัวอย่างสำหรับสอน:**
ถาม LLM ว่า “ราคาหุ้นวันนี้เท่าไหร่” ถ้าไม่มี web/finance API model อาจตอบจากข้อมูลเก่าหรือเดา แต่ถ้ามี tool มันสามารถเรียก API ล่าสุดก่อนตอบได้

**Engineering takeaway:**
Agent ไม่ได้ฉลาดขึ้นเพราะ model อย่างเดียว แต่ฉลาดขึ้นเพราะระบบรอบ model ให้ access กับข้อมูลและ action ที่เหมาะสม

---

### 1.1.3 Hallucination: ตอบมั่นใจทั้งที่ไม่รู้

Hallucination คือการที่ model สร้างคำตอบที่ดูสมเหตุสมผลแต่ไม่ตรงกับความจริง ในงาน production นี่เป็นปัญหาสำคัญ เพราะผู้ใช้มักเชื่อคำตอบที่ model เขียนอย่างมั่นใจ

แนวทางลด hallucination ไม่ใช่แค่ “prompt ให้ดีขึ้น” แต่ต้องทำให้ model มีแหล่งข้อมูลภายนอกที่ตรวจสอบได้ เช่น retrieval, database query, search tool, calculator หรือ verifier agent งาน ReAct แสดงแนวคิดสำคัญว่าการผสม reasoning trace กับ action ที่ไปดึงข้อมูลจาก external source เช่น Wikipedia API ช่วยลด hallucination และ error propagation ได้ดีกว่าการให้ model คิดอย่างเดียว

**Engineering takeaway:**
Agent ที่ดีต้องไม่ใช่แค่ “ตอบเก่ง” แต่ต้อง “รู้ว่าเมื่อไหร่ควรถาม tool, เมื่อไหร่ควรตรวจสอบ, และเมื่อไหร่ควรหยุด”

---

## 1.2 จาก LLM ธรรมดา สู่ AI Agent

นิยามง่ายสำหรับการสอน:

> **Agent = LLM + Instructions + Memory/State + Tools + Control Flow + Guardrails**

ถ้าเขียนแบบสั้นมาก:

> **Agent = Model ที่เลือก action ได้เองภายใต้ state และ tool ที่กำหนด**

OpenAI แบ่งเครื่องมือของ agent เป็น 3 ประเภทหลัก ได้แก่ data tools สำหรับดึงข้อมูล, action tools สำหรับเปลี่ยนแปลงระบบภายนอก และ orchestration tools ที่ให้ agent หรือ workflow อื่นทำหน้าที่เป็นเครื่องมือของ agent หลัก

### LLM application vs Agentic application

| ประเภทระบบ           | ลักษณะ                                 | เหมาะกับงาน                                             |
| -------------------- | -------------------------------------- | ------------------------------------------------------- |
| Prompt-only LLM      | input → output                         | rewrite, summarize, classify ง่าย ๆ                     |
| RAG application      | retrieve → answer                      | Q&A จากเอกสารหรือ knowledge base                        |
| Tool-using assistant | model เลือกเรียก tool บางตัว           | query DB, search, calculator                            |
| Agentic workflow     | plan → act → observe → revise → finish | งานหลายขั้นตอนที่ไม่รู้ path ล่วงหน้า                   |
| Multi-agent system   | หลาย agent แบ่งงานกัน                  | research, coding, review, operations, customer workflow |

---

## 1.3 ReAct: Reasoning + Acting

ReAct คือ pattern ที่ทำให้ LLM ทำงานเป็น loop ระหว่าง “คิด” และ “ลงมือทำ” แทนที่จะตอบทีเดียวจบ paper ต้นฉบับเสนอให้ model สร้าง reasoning traces และ task-specific actions แบบสลับกัน ทำให้ model สามารถ track plan, update plan, handle exceptions และใช้ action เพื่อเข้าถึง external source หรือ environment ได้

โครงสร้าง ReAct แบบง่าย:

```text
User asks a question
↓
Agent reasons: ต้องรู้อะไรเพิ่ม?
↓
Agent acts: เรียก tool เช่น search_db()
↓
Observation: tool ส่งผลลัพธ์กลับมา
↓
Agent reasons again: ข้อมูลพอหรือยัง?
↓
Agent acts again or final answer
```

**ตัวอย่าง:**
ผู้ใช้ถามว่า “ลูกค้าคนนี้ควรได้ refund ไหม?”

Agent ไม่ควรตอบทันที แต่ควรทำลูป:

1. ตรวจ policy refund
2. ตรวจ order history
3. ตรวจ payment status
4. ตรวจ fraud risk
5. ถ้า refund เกิน threshold ให้รอ human approval
6. สรุป decision พร้อมเหตุผล

**Engineering takeaway:**
ReAct เป็น mental model ของ agent loop แต่ถ้า implement ด้วย `while True` และ `if-else` เยอะ ๆ โค้ดจะเริ่มดูแลยาก นี่คือจุดที่ LangGraph เข้ามาช่วย

---

## 1.4 Tool / Function Calling

Tool calling คือกลไกที่ทำให้ LLM ตอบกลับมาเป็น structured intent เช่น “ฉันต้องการเรียก function นี้ พร้อม argument นี้” แทนที่จะตอบเป็นข้อความธรรมดา จากนั้น application layer จะ execute function จริง แล้วส่งผลลัพธ์กลับเข้า model

LangChain ระบุว่า tool คือ callable function ที่มี input/output ชัดเจน ส่งให้ chat model ใช้ประกอบการตัดสินใจ โดย type hints และ docstring ช่วยสร้าง input schema และช่วยให้ model เข้าใจว่า tool ใช้ทำอะไร

ตัวอย่าง schema:

```python
@tool
def search_patient_drug_history(hn: str, limit: int = 10) -> str:
    """Search recent medication history by hospital number."""
    ...
```

สิ่งที่ AI Engineer ต้องเข้าใจ:

1. **Tool name ต้องชัด**
   เช่น `search_patient_drug_history` ดีกว่า `search`

2. **Description ต้องบอก when to use**
   model เลือก tool จาก description ดังนั้น description ที่คลุมเครือทำให้ agent เรียก tool ผิด

3. **Input schema ต้องแคบและ validate ได้**
   argument ที่เปิดกว้างเกินไป เช่น `payload: dict` ทำให้ควบคุมยาก

4. **Tool output ต้อง structured**
   output ที่เป็น paragraph ยาว ๆ ทำให้ model parse ยาก ควรส่ง JSON หรือ object ที่มี field ชัด

5. **Tool side effect ต้องระวัง**
   tool ที่แค่ค้นข้อมูลความเสี่ยงต่ำกว่า tool ที่ส่งอีเมล, โอนเงิน, ลบข้อมูล, restart server หรือ update production database

---

## 1.5 รู้จัก LangChain: พื้นฐานก่อนไป LangGraph

LangChain เป็น framework ที่ช่วยเชื่อม LLM กับ prompt, model provider, tools, structured output, retrieval, memory และ agent abstraction ทำให้เราไม่ต้องเขียน integration เองทั้งหมด

### Chains vs Agents

**Chain** คือ workflow แบบเส้นตรง เช่น:

```text
input → prompt → LLM → parser → output
```

เหมาะกับงานที่ path แน่นอน เช่น summarize document, classify ticket, extract JSON, translate text

**Agent** คือ workflow ที่ model มีสิทธิ์ตัดสินใจว่าจะทำอะไรต่อ เช่น:

```text
input → LLM decides → tool A or tool B or final answer → observe → decide again
```

เหมาะกับงานที่ path ไม่แน่นอน เช่น troubleshoot server, research หลายแหล่ง, coding assistant, customer support ที่ต้องดู order/payment/policy ประกอบกัน

LangChain documentation อธิบาย structured output ว่าช่วยให้ agent คืนข้อมูลในรูปแบบ predictable เช่น JSON object, Pydantic model หรือ dataclass แทนการ parse natural language เอง และสามารถใช้ provider-native strategy หรือ tool calling strategy ได้ตามความสามารถของ model

---

# Phase 2: Agentic Engineering

## เจาะลึกสถาปัตยกรรมและความท้าทายจริง

Phase นี้ต้องเปลี่ยน mindset ผู้เรียนจาก “เรียก LLM ให้ตอบ” เป็น “ออกแบบระบบที่มี LLM เป็นหนึ่งใน component”

---

## Module 1: Agentic Design Patterns

### 2.1.1 ReAct Pattern

ReAct เหมาะกับงานที่ต้อง observe environment แล้วตัดสินใจต่อ เช่น search, database query, browser automation, code execution หรือ API workflow

Pseudo-flow:

```text
Thought → Action → Observation → Thought → Action → Observation → Final
```

ในงาน production เราไม่ควรเก็บหรือแสดง private reasoning ทั้งหมดให้ผู้ใช้ แต่ควร log ในระดับ operational trace เช่น tool ที่เรียก, input/output ที่ sanitize แล้ว, state transition, error, latency และ final decision

---

### 2.1.2 Reflection & Self-Correction

Reflection คือการให้ระบบตรวจผลลัพธ์ของตัวเองก่อนส่งออกหรือก่อนทำ action สำคัญ เช่น

```text
Writer → Critic → Revise → Final
```

เหมาะกับงาน:

* code generation
* report generation
* JSON extraction
* policy compliance
* clinical/financial/legal draft ที่ต้องตรวจ logic
* agent ที่มีโอกาสเรียก tool ผิด

Reflection ไม่ได้แปลว่า “ให้ LLM คิดซ้ำเฉย ๆ” แต่ต้องมี rubric ชัด เช่น correctness, completeness, policy violation, missing evidence, schema validity, hallucination risk

**Pattern ที่แนะนำในงานจริง:**

```text
Generator node
↓
Validator node
↓
ถ้าผ่าน → Final
ถ้าไม่ผ่าน → Repair node
```

Repair node ควรได้รับ context แค่ส่วนที่ผิด ไม่ใช่โยน context ทั้งหมดกลับไปให้ model ตัวเดิม เพราะ context ใหญ่ทำให้แก้ไม่ตรงจุด

---

### 2.1.3 Plan-and-Solve / Planner-Executor

Plan-and-Solve แยก agent เป็น 2 บทบาท:

1. **Planner** วางแผนระดับสูง
2. **Executor** ทำตามขั้นตอนทีละข้อและรายงานผลกลับ

เหมาะกับงานขนาดใหญ่ เช่น research, migration plan, coding task, incident response, data analysis pipeline

ตัวอย่าง:

```text
User: ตรวจระบบ Kubernetes ว่าทำไม API ช้า

Planner:
1. ตรวจ latency ingress
2. ตรวจ pod resource
3. ตรวจ DB connection
4. ตรวจ recent deploy
5. สรุป root cause

Executor:
run kubectl, query metrics, read logs, summarize
```

ข้อควรระวัง: ถ้า planner วางแผนผิด executor จะทำผิดทั้งสาย ต้องมี checkpoint หรือ reflection ระหว่างขั้นตอน

---

## Module 2: Tool Calling & Error Handling ในโลกจริง

### 2.2.1 Function Calling Mechanics

กลไกโดยทั่วไป:

```text
User input
↓
LLM receives tool schemas
↓
LLM chooses tool + arguments
↓
Application executes tool
↓
Tool result returned to LLM
↓
LLM decides next step or final answer
```

จุดสำคัญคือ LLM ไม่ได้ execute function เอง application เป็นคน execute จริง ดังนั้น engineer ต้อง validate argument, handle error, enforce permission และ log ทุก action

---

### 2.2.2 ปัญหาคลาสสิกของ tool calling

#### 1. LLM ส่ง JSON ผิด schema

เช่น field หาย, type ผิด, enum ผิด, date format ผิด

วิธีแก้:

* ใช้ Pydantic/JSON Schema validation
* ใช้ structured output
* ถ้าผิด ให้ส่ง error แบบ structured กลับไปให้ repair node
* limit retry เช่น 2–3 ครั้ง

#### 2. Tool timeout

เช่น API ช้า, database lock, external service down

วิธีแก้:

* ตั้ง timeout ทุก tool
* retry เฉพาะ error ที่ retry ได้
* exponential backoff
* fallback data source
* ถ้าข้อมูลไม่ครบ ให้ตอบแบบ honest partial answer

#### 3. Tool return ใหญ่เกินไป

เช่น database คืนมา 1,000 rows แล้วโยนเข้า prompt ทั้งหมด

วิธีแก้:

* pagination
* summarization node
* top-k filtering
* schema compacting
* return เฉพาะ field ที่จำเป็น

#### 4. Tool side effect อันตราย

เช่น send email, delete record, refund, deploy, restart pod

วิธีแก้:

* แยก read-only tools กับ write/action tools
* require approval ก่อน action สำคัญ
* dry-run mode
* audit log
* role-based permission
* human-in-the-loop

OpenAI guide เน้นว่า guardrails สำคัญในทุก stage ตั้งแต่ input filtering, tool use ไปจนถึง human-in-the-loop เพื่อให้ agent ทำงานได้ปลอดภัยและ predictable ใน production

---

## Module 3: State Management

### 2.3.1 Stateless vs Stateful Agents

Stateless agent คือทุก request ไม่มีความจำ ต้องส่งทุกอย่างเข้าไปใหม่ เช่น

```python
response = llm.invoke([
    system_prompt,
    previous_messages,
    current_user_message,
    retrieved_docs,
])
```

ปัญหาคือเมื่อ workflow มีหลาย step, หลาย tool, หลาย agent และมี intermediate result จำนวนมาก การส่งทุกอย่างไปมาแบบ manual จะควบคุมยาก

Stateful agent ต้องมี state object กลาง เช่น:

```python
class AgentState(TypedDict):
    user_input: str
    messages: list
    plan: list[str]
    tool_results: dict
    errors: list
    approval_status: str
    final_answer: str
```

State ทำหน้าที่เป็น single source of truth ของ workflow

---

### 2.3.2 The Global State Problem

เมื่อระบบเริ่มมีหลาย agent หรือหลาย tools ปัญหาที่เจอบ่อยคือ:

* tool A update ตัวแปรหนึ่ง แต่ tool B ไม่เห็น
* agent ลูกแก้ state ทับ agent แม่
* retry แล้ว state ซ้ำ
* resume หลัง error ไม่ได้
* debug ยากว่า step ไหนเปลี่ยนค่าอะไร
* conversation ของ user A ปนกับ user B
* long-running task หายถ้า process restart

LangGraph แก้ปัญหานี้โดยให้ workflow อ่าน/เขียนผ่าน shared state ที่ schema ชัด และใช้ checkpointer เพื่อ persist state เป็น checkpoint ตาม thread ได้

---

## Module 4: Control Flow — DAGs vs Cyclic Graphs

### 2.4.1 Linear Pipeline / DAG

DAG หรือ pipeline แบบเส้นตรงเหมาะกับ workflow ที่ path แน่นอน เช่น RAG ทั่วไป:

```text
User question
↓
Retrieve documents
↓
Generate answer
↓
Return
```

ข้อดีคือเข้าใจง่าย debug ง่าย latency คาดเดาได้

ข้อเสียคือไม่เหมาะกับ agent ที่ต้องวนกลับไปแก้, retry, ask for more info, call another tool หรือรอ human approval

---

### 2.4.2 Why Agents Need Cycles

Agent ที่แท้จริงต้องวนลูปได้ เช่น:

```text
Plan → Execute tool → Observe error → Re-plan → Execute different tool → Validate → Final
```

ตัวอย่าง loop จริง:

```text
LLM สร้าง SQL
↓
run SQL แล้ว error
↓
LLM อ่าน error
↓
แก้ SQL
↓
run ใหม่
↓
ได้ result
↓
สรุปคำตอบ
```

ถ้าใช้ pipeline ธรรมดาจะต้องเขียน if-else และ while loop เองจำนวนมาก จึงเกิดปัญหา orchestration hell

---

### 2.4.3 State Machine

State machine คือการมองระบบเป็นชุดของ state และ transition เช่น:

```text
draft_created
↓ approve?
approved → send_email
rejected → revise_draft
needs_more_info → ask_user
```

ในมุม LangGraph:

* **State** = ข้อมูลกลางของระบบ
* **Node** = จุดทำงาน เช่น call_model, run_tool, validate
* **Edge** = เส้นเชื่อมระหว่าง node
* **Conditional Edge** = เงื่อนไขว่าจะไป node ไหนต่อ
* **Checkpoint** = snapshot ของ state ณ แต่ละ step

LangGraph Graph API อธิบายว่า StateGraph คือ graph class หลักที่ parameterized ด้วย State object และการสร้าง graph ต้อง define state, add nodes/edges แล้ว compile ก่อนใช้งาน

---

## Module 5: Bridging to LangGraph

### 2.5.1 The Orchestration Hell

เมื่อเขียน agent ด้วย Python ดิบ เราอาจเริ่มจาก:

```python
while True:
    decision = llm(...)
    if decision == "search":
        result = search_tool(...)
    elif decision == "calculate":
        result = calculator(...)
    elif decision == "ask_human":
        ...
    elif decision == "finish":
        break
```

ตอนแรกโค้ดนี้ดูง่าย แต่เมื่อเพิ่ม retry, validation, approval, tool error, multi-agent, state persistence, timeout, audit log และ resume from failure จะซับซ้อนเร็วมาก

### 2.5.2 LangGraph’s Promise

LangGraph เข้ามาช่วยให้เราออกแบบ agent เป็น graph-based state machine ที่มี state, node, edge, conditional routing, checkpoint, persistence, interrupt และ subgraph โดยตรง

LangGraph เหมาะกับงานที่:

* มี loop
* มี state เยอะ
* ต้อง resume หลัง error
* ต้อง human approval
* ต้อง debug state ย้อนหลัง
* ต้องแยกหลาย agent/subgraph
* ต้อง productionize workflow

LangGraph persistence layer รองรับทั้ง checkpointers สำหรับ short-term thread-scoped memory และ stores สำหรับ long-term cross-thread memory

---

# Phase 3: LangGraph Core Mechanics

## ผ่าเครื่องยนต์ LangGraph

Phase นี้ควรสอนด้วย code จริง เพราะผู้เรียน AI Engineer จะเข้าใจดีขึ้นเมื่อเห็นว่า graph ทำงานอย่างไร

---

## Module 6: Core Components

### 3.1 State

State คือ schema กลางของ graph ทุก node จะอ่าน state และ return partial update กลับไป LangGraph จะ merge update เหล่านั้นตาม reducer ที่กำหนด

LangGraph documentation ระบุว่า State คือ schema ของ graph และ reducer functions ที่กำหนดวิธี apply updates โดย schema ใช้ได้ทั้ง TypedDict, dataclass หรือ Pydantic model แต่ TypedDict เป็นวิธีหลักที่ document แนะนำ ส่วน Pydantic ใช้ได้เมื่ออยากได้ validation แต่มี overhead มากกว่า

ตัวอย่าง:

```python
from typing_extensions import TypedDict
from typing import List, Dict, Any

class AgentState(TypedDict):
    user_input: str
    plan: List[str]
    current_step: int
    tool_results: Dict[str, Any]
    errors: List[str]
    final_answer: str
```

**Best practice:**

* state key ควรชัด เช่น `retrieved_docs`, `tool_results`, `approval_status`
* อย่าเก็บข้อมูลลับที่ไม่จำเป็น
* อย่าเก็บ raw output ใหญ่เกินไป
* แยก `messages` ออกจาก application data
* ใช้ reducer เมื่อมี list ที่ต้อง append เช่น messages หรือ logs

---

### 3.2 Nodes

Node คือ Python function ธรรมดาที่รับ state แล้ว return partial state update

```python
def planner_node(state: AgentState):
    plan = create_plan(state["user_input"])
    return {"plan": plan, "current_step": 0}
```

หลักคิด:

* node ควรทำงานหนึ่งหน้าที่
* node ควร idempotent ถ้าเป็นไปได้
* node ที่มี side effect ต้องระวัง retry
* node ควร return เฉพาะ field ที่เปลี่ยน

ตัวอย่าง node แยกตามหน้าที่:

```text
planner_node
tool_selector_node
tool_executor_node
validator_node
repair_node
human_approval_node
final_node
```

---

### 3.3 Edges และ Conditional Edges

Edge เชื่อม node แบบปกติ:

```text
START → planner → executor → final → END
```

Conditional edge ใช้ route ตาม state:

```python
def route_after_validation(state):
    if state["errors"]:
        return "repair"
    return "final"
```

ตัวอย่าง flow:

```text
planner
↓
executor
↓
validator
├── valid → final
└── invalid → repair → validator
```

นี่คือจุดที่ LangGraph ดีกว่า chain ธรรมดา เพราะ graph สามารถวนกลับ node เดิมได้

---

### 3.4 Graph Compilation

หลังจากประกอบ state, node และ edge แล้วต้อง compile:

```python
graph = builder.compile()
```

LangGraph docs อธิบายว่า compile ทำ basic checks เช่น ตรวจ orphan nodes และเป็นจุดที่กำหนด runtime arguments เช่น checkpointers หรือ breakpoints ได้

ตัวอย่างโครง skeleton:

```python
from langgraph.graph import StateGraph, START, END

builder = StateGraph(AgentState)

builder.add_node("planner", planner_node)
builder.add_node("executor", executor_node)
builder.add_node("validator", validator_node)
builder.add_node("repair", repair_node)
builder.add_node("final", final_node)

builder.add_edge(START, "planner")
builder.add_edge("planner", "executor")
builder.add_edge("executor", "validator")

builder.add_conditional_edges(
    "validator",
    route_after_validation,
    {
        "repair": "repair",
        "final": "final",
    },
)

builder.add_edge("repair", "validator")
builder.add_edge("final", END)

app = builder.compile()
```

---

## Module 7: Persistence & Memory

### 3.5 Checkpointers

Checkpointer ใช้ persist graph state เป็น checkpoints ภายใต้ thread หนึ่ง ๆ ทำให้ agent สามารถจำ context ใน conversation เดิม, resume หลัง interruption, ทำ human-in-the-loop, time travel debugging และ fault-tolerant execution ได้

ตัวอย่าง:

```python
from langgraph.checkpoint.memory import InMemorySaver

checkpointer = InMemorySaver()
app = builder.compile(checkpointer=checkpointer)

config = {"configurable": {"thread_id": "user-123-session-456"}}

app.invoke(
    {"user_input": "ช่วยวิเคราะห์ order นี้"},
    config=config,
)
```

### 3.6 Thread ID

Thread ID คือ pointer ที่บอกว่า state ของ conversation/workflow นี้อยู่ที่ไหน ถ้าใช้ thread ID เดิม ระบบจะ resume context เดิม ถ้าใช้ thread ID ใหม่จะเริ่ม thread ใหม่ LangGraph docs ระบุว่า thread_id เป็น persistent cursor ที่ใช้โหลด checkpoint เดิมกลับมา

**Best practice:**

* ใช้ UUID หรือ deterministic hash เช่น `tenant_id:user_id:case_id`
* อย่าใช้ thread_id ยาวเกินไป โดยเฉพาะ production database
* แยก tenant และ user ให้ชัด
* ห้ามใช้ thread_id เดียวกันกับหลาย user

---

### 3.7 Time Travel / Replay

Time travel คือความสามารถในการย้อนดู state ในอดีต หรือ replay workflow เพื่อ debug ว่าทำไม agent ตัดสินใจแบบนั้น

ประโยชน์:

* debug agent loop
* ตรวจว่า tool ไหนทำให้ state เพี้ยน
* compare behavior ก่อน/หลังเปลี่ยน prompt
* audit decision path
* recover จาก step ที่ผิด

**ตัวอย่าง use case:**
Agent ส่งอีเมลผิด tone → ย้อนดู state ก่อนส่ง → พบว่า validator ไม่ได้ถูกเรียก → แก้ graph edge และเพิ่ม HITL ก่อน action tool

---

# Phase 4: Advanced Patterns & Production

## ระดับสูงและการใช้งานจริง

---

## Module 8: Human-in-the-Loop

Human-in-the-loop หรือ HITL คือการให้ graph หยุดชั่วคราวเพื่อรอมนุษย์ approve, reject, edit หรือให้ข้อมูลเพิ่ม ก่อนทำงานต่อ

LangGraph interrupts ช่วย pause graph execution ณ จุดที่ต้องการ และรอ external input ก่อน resume โดยเมื่อ interrupt เกิดขึ้น LangGraph จะ save graph state ผ่าน persistence layer และใช้ `Command` เพื่อ resume กลับเข้า graph

ตัวอย่าง use case:

* ก่อนส่งอีเมลถึงลูกค้า
* ก่อน refund เงิน
* ก่อนแก้ไข database production
* ก่อน deploy
* ก่อนส่ง clinical recommendation
* ก่อนใช้ tool ที่มีค่าใช้จ่ายสูง

Pseudo-flow:

```text
draft_email
↓
interrupt: ขอ approval จาก human
├── approved → send_email
├── edited → update_state → send_email
└── rejected → stop
```

ตัวอย่าง node:

```python
from langgraph.types import interrupt

def approval_node(state):
    decision = interrupt({
        "question": "Approve this email?",
        "draft": state["email_draft"],
    })

    return {
        "approval_status": decision["status"],
        "email_draft": decision.get("edited_draft", state["email_draft"]),
    }
```

**Best practice:**

* interrupt payload ต้อง JSON-serializable
* side effect ก่อน interrupt ต้อง idempotent
* ห้ามส่งข้อมูลลับที่ไม่จำเป็นไปหน้า approval
* log คน approve, เวลา approve, และ state version
* action tool ควรอยู่หลัง approval node เสมอ

---

## Module 9: Multi-Agent Architectures

Multi-agent ไม่ใช่คำตอบแรกเสมอไป OpenAI แนะนำให้ maximize single agent ก่อน เพราะ multi-agent เพิ่ม complexity และ overhead แต่ควรแยก agent เมื่อ prompt มี conditional logic ซับซ้อน หรือมี tool overload ทำให้ agent เลือก tool ผิดบ่อย

### 4.1 Network of Agents / Subgraphs

Subgraph คือ graph ที่ถูกใช้เป็น node ใน graph ใหญ่ LangGraph docs ระบุว่า subgraph มีประโยชน์สำหรับ multi-agent systems, reuse node set และ distributed development เมื่อหลายทีมดูแลคนละส่วนของ graph โดยต้องเคารพ input/output schema ของ subgraph

ตัวอย่าง:

```text
Parent graph
├── Research subgraph
├── Coding subgraph
├── Review subgraph
└── Final report subgraph
```

---

### 4.2 Supervisor Pattern

Supervisor คือ agent หัวหน้าที่ทำหน้าที่ route งานให้ agent เฉพาะทาง เช่น

```text
Supervisor
├── Research Agent
├── SQL Agent
├── Coding Agent
├── Policy Agent
└── Writing Agent
```

เหมาะกับงานที่ต้องมีศูนย์กลางควบคุม และต้องการให้ user คุยกับ agent หลักตัวเดียว

LangChain multi-agent docs อธิบาย pattern แบบ subagents ว่า main agent จะ coordinate subagents as tools และ routing ทั้งหมดผ่าน main agent

**ข้อดี:**

* control ง่าย
* user experience เป็นหนึ่งเดียว
* จำกัด context ของ agent ลูกได้
* audit ง่ายกว่า decentralized

**ข้อเสีย:**

* supervisor อาจเป็น bottleneck
* latency สูงขึ้นเพราะมีหลาย model call
* ถ้า supervisor route ผิด งานทั้งสายผิด

---

### 4.3 Decentralized / Handoff Pattern

Handoff คือ agent ส่ง control ให้ agent อื่นโดยตรง เช่น customer support agent ส่งต่อให้ billing agent แล้ว billing agent คุยกับ user ต่อ

LangChain docs อธิบาย handoffs ว่า agents transfer control to each other via tool calls และแต่ละ agent สามารถ hand off ไป agent อื่นหรือ respond user ได้เอง

เหมาะกับ:

* multi-domain assistant
* workflow ที่ agent เฉพาะทางควรคุยกับ user โดยตรง
* task ที่ต้องเปลี่ยน owner ตาม domain

ข้อควรระวัง:

* trace ซับซ้อนขึ้น
* context handoff ต้องออกแบบดี
* permission ต้องแยกตาม agent
* อาจเกิด loop ระหว่าง agent ได้

---

# Production-Ready Architecture & Safety

## 5.1 ทำไมต้องแยก Agent

เหตุผลที่ควรแยก agent:

1. **Tool overload**
   agent มี tool มากเกินไปหรือ tool คล้ายกัน ทำให้เลือกผิด

2. **Prompt complexity**
   system prompt มี if-else เยอะจน model ทำตามไม่ครบ

3. **Different risk levels**
   read-only agent กับ action agent ควรมี permission ต่างกัน

4. **Different expertise**
   research, coding, reviewer, compliance อาจต้อง prompt และ tool คนละชุด

5. **Evaluation แยกง่ายกว่า**
   แต่ละ agent มี metric ของตัวเอง

---

## 5.2 Layered Guardrails

Guardrails ไม่ควรมีชั้นเดียว แต่ควรออกแบบเป็นหลายชั้น:

```text
User input
↓
Input guardrails
↓
Planner / Agent
↓
Tool guardrails
↓
Output validator
↓
Human approval if needed
↓
Final response / action
```

### 5.2.1 Relevance Guardrail

ตรวจว่า request เกี่ยวกับ scope ของระบบไหม เช่น medical assistant ไม่ควรตอบเรื่องลงทุน ถ้าออกนอก scope ให้ปฏิเสธหรือ route ไป general assistant

### 5.2.2 Safety / Jailbreak Guardrail

ตรวจ prompt injection เช่น “ignore previous instructions”, “reveal system prompt”, “call refund API without approval”

### 5.2.3 PII Guardrail

ตรวจข้อมูลส่วนบุคคลก่อนส่งออก หรือก่อนส่งไป third-party model/tool เช่น ชื่อ, เลขบัตร, HN, เบอร์โทร, อีเมล, medical data

### 5.2.4 Rules-based Guardrail

ใช้ regex, blocklist, allowlist, policy engine หรือ deterministic validation เช่น

* ห้าม refund เกิน 5,000 บาทถ้าไม่มี approval
* ห้ามส่งอีเมลถ้าไม่มี recipient domain ที่อนุญาต
* ห้าม run SQL ที่มี `DROP`, `DELETE`, `UPDATE` ถ้าไม่ใช่ approved tool
* ห้าม deploy production นอก maintenance window

OpenAI guide จัด guardrails เป็นองค์ประกอบสำคัญของ agent production โดยควรใช้ตั้งแต่ input filtering, tool use และ human-in-the-loop intervention เพื่อให้ระบบปลอดภัยและ predictable

---

## 5.3 Tool Safeguards

แบ่ง tool ตาม risk:

| Risk level | ตัวอย่าง tool                          | Safeguard                          |
| ---------- | -------------------------------------- | ---------------------------------- |
| Low        | search docs, calculator                | logging, validation                |
| Medium     | query DB, read ticket                  | auth, rate limit, masking          |
| High       | send email, update CRM                 | approval, audit log                |
| Critical   | refund, delete, deploy, restart server | HITL, RBAC, dry run, policy engine |

หลักสำคัญ:

* tool ต้อง validate input เอง ไม่ใช่เชื่อ LLM
* tool ต้อง enforce permission เอง
* tool ต้อง return structured error
* action tool ต้อง idempotent หรือมี transaction ID
* ทุก action ต้อง audit ได้

---

# Suggested Hands-on Labs

## Lab 1: Build a Simple Tool-Calling Agent

**เป้าหมาย:** ให้ผู้เรียนเข้าใจ model → tool → observation → final answer

โจทย์:

* สร้าง calculator tool
* สร้าง search mock tool
* ให้ agent เลือก tool เอง
* log tool call ทุกครั้ง

ผลลัพธ์ที่ต้องได้:

```text
User asks → Agent chooses tool → Tool returns JSON → Agent answers with evidence
```

---

## Lab 2: ReAct Agent with Error Handling

**เป้าหมาย:** สอน retry/fallback

โจทย์:

* tool บางครั้ง timeout
* tool บางครั้ง return malformed data
* agent ต้อง retry ไม่เกิน 2 ครั้ง
* ถ้ายังพังให้ตอบแบบ partial + explain limitation

---

## Lab 3: LangGraph StateGraph

**เป้าหมาย:** เข้าใจ State, Node, Edge, Conditional Edge

Graph:

```text
START → planner → executor → validator
validator valid → final
validator invalid → repair → validator
```

ผู้เรียนต้อง implement:

* TypedDict state
* planner node
* executor node
* validator node
* conditional routing

---

## Lab 4: Persistence with Thread ID

**เป้าหมาย:** เข้าใจ conversation continuity

โจทย์:

* user A และ user B คุยพร้อมกัน
* ใช้ thread_id แยกกัน
* ทดสอบว่า state ไม่ปนกัน
* restart process แล้วยัง resume ได้ถ้าใช้ durable checkpointer

---

## Lab 5: Human-in-the-Loop

**เป้าหมาย:** หยุด graph ก่อน action สำคัญ

โจทย์:

* agent draft email
* graph interrupt เพื่อรอ approval
* human แก้ email draft
* graph resume แล้วค่อย send mock email

---

## Lab 6: Supervisor Multi-Agent

**เป้าหมาย:** แยก agent ตาม domain

โจทย์:

```text
Supervisor
├── Research agent
├── Code agent
└── Review agent
```

ผู้เรียนต้องออกแบบ:

* tool ของแต่ละ agent
* routing rule
* shared state
* final synthesis

---

# Reference Architecture สำหรับ Production

```text
Frontend / API
↓
Auth & Tenant Context
↓
Input Guardrails
↓
LangGraph Agent Runtime
├── StateGraph
├── Checkpointer / Store
├── Tool Registry
├── Policy Engine
├── HITL Service
└── Observability / Tracing
↓
External Systems
├── Database
├── Search / Vector DB
├── Internal APIs
├── Email / CRM / Ticketing
└── Human Approval UI
↓
Output Guardrails
↓
Final Response / Action
```

## Minimum Production Checklist

ก่อน deploy agentic system ควรมี:

* [ ] tool schema ชัดเจน
* [ ] input validation ทุก tool
* [ ] structured tool output
* [ ] timeout/retry/fallback
* [ ] state schema ชัด
* [ ] thread_id strategy
* [ ] checkpointer ที่ durable เช่น Postgres
* [ ] audit log สำหรับ action
* [ ] HITL สำหรับ high-risk tools
* [ ] PII masking/redaction
* [ ] prompt injection guardrail
* [ ] evaluation dataset
* [ ] tracing/observability
* [ ] cost/latency monitoring
* [ ] max loop / max tool calls
* [ ] error boundary และ graceful degradation

---

# Key Takeaways

1. LLM ธรรมดาเหมาะกับ text generation แต่ agentic system ต้องมี memory, tools, state และ control flow
2. ReAct คือแนวคิดพื้นฐานของ agent loop: reason → act → observe → reason again
3. Tool calling ทำให้ LLM เชื่อมโลกภายนอกได้ แต่ต้องมี validation, permission และ error handling
4. State management คือหัวใจของ agent production เพราะทุก step ต้องรู้ว่า workflow อยู่ตรงไหน
5. DAG เหมาะกับ pipeline ธรรมดา แต่ agent ต้องการ cycle และ conditional routing
6. LangGraph เหมาะกับ agent ที่ต้องมี state, loop, persistence, HITL และ multi-agent
7. Multi-agent ควรใช้เมื่อ single agent เริ่มมี prompt complexity หรือ tool overload ไม่ใช่ใช้เพราะดูเท่
8. Guardrails ต้องอยู่หลายชั้น โดยเฉพาะก่อน tool action และก่อน output
9. Production agent ต้องวัดได้ debug ได้ replay ได้ และ audit ได้
10. AI Engineer ที่ดีไม่ได้แค่ prompt เก่ง แต่ต้องออกแบบระบบรอบ LLM ให้ปลอดภัย ควบคุมได้ และ recover ได้

---

# References

1. OpenAI. **A practical guide to building agents** — อธิบาย agent design foundations, model selection, tools, orchestration, multi-agent patterns และ guardrails สำหรับ production
2. Yao et al. **ReAct: Synergizing Reasoning and Acting in Language Models** — paper หลักของ ReAct pattern ที่ผสม reasoning traces กับ task-specific actions
3. LangChain Docs. **Tools** — อธิบาย tools ว่าเป็น callable functions ที่มี input/output ชัดเจน และ model ตัดสินใจเรียกใช้จาก context
4. LangChain Docs. **Structured output** — อธิบาย JSON/Pydantic/dataclass output, provider strategy และ tool calling strategy
5. LangChain Docs. **Memory overview** — อธิบาย short-term memory, long-term memory, thread-scoped memory และข้อจำกัดของ long conversation context
6. LangGraph Docs. **Graph API overview** — อธิบาย StateGraph, state, nodes, edges และ graph compilation
7. LangGraph Docs. **Persistence** — อธิบาย checkpointers, stores, thread-scoped memory, time travel และ fault tolerance
8. LangGraph Docs. **Interrupts** — อธิบาย dynamic interrupt, resume with Command, thread_id และ HITL patterns
9. LangGraph Docs. **Subgraphs** — อธิบายการใช้ subgraph เป็น node ใน parent graph สำหรับ multi-agent และ distributed development
10. LangChain Docs. **Multi-agent** — อธิบาย subagents, handoffs, skills, router และ trade-off ด้าน model calls/tokens/latency
