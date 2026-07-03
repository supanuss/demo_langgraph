# Instructor Guide — From LLM to AI Agents with LangChain & LangGraph

## Recommended narrative

เริ่มจากคำถามสำคัญ: “LLM ธรรมดาทำอะไรไม่ได้บ้าง?” แล้วค่อยพาผู้เรียนเห็นว่าเราต้องเพิ่ม tools, memory/state, control flow และ guardrails อย่างไร

## Teaching sequence

1. **Lab 01 — Plain Python Tool Loop**
   - จุดประสงค์: ทำให้เห็นว่า agent runtime คือ application code ที่ execute tool และส่ง observation กลับเข้า model
   - เน้น: tool logging, structured output, safe executor

2. **Lab 02 — LangChain LCEL Foundation**
   - จุดประสงค์: ให้รู้จัก prompt/model/parser/runnable และการ compose chain
   - เน้น: LangChain เป็น composition layer ไม่ใช่แค่ agent framework

3. **Lab 03 — LangChain Tools & Agent Harness**
   - จุดประสงค์: ให้เห็น tool schema และ agent harness concept
   - เน้น: model ขอเรียก tool แต่ runtime execute จริง; tool ต้อง validate เอง

4. **Lab 04 — Mini-RAG & Structured Output**
   - จุดประสงค์: ให้เข้าใจ retrieval, context assembly, answer schema
   - เน้น: RAG เป็น pipeline; structured output ทำให้ downstream ใช้ต่อได้

5. **Lab 05 — ReAct Error Handling**
   - จุดประสงค์: เพิ่ม retry/fallback/partial answer
   - เน้น: production agent ต้องตอบแบบ honest เมื่อข้อมูลไม่ครบ

6. **Lab 06 — LangGraph StateGraph**
   - จุดประสงค์: อธิบาย state, node, edge, conditional edge, loop
   - เน้น: graph คือ state machine สำหรับ agentic workflow

7. **Lab 07 — Persistence & Thread ID**
   - จุดประสงค์: แยก thread ของ user/case และ resume state
   - เน้น: thread_id strategy และ state isolation

8. **Lab 08 — HITL**
   - จุดประสงค์: หยุดก่อน action สำคัญและ resume หลัง approval
   - เน้น: approval ก่อน side effect tool

9. **Lab 09 — Supervisor Multi-Agent**
   - จุดประสงค์: แยก agent ตาม domain และใช้ supervisor route งาน
   - เน้น: multi-agent ใช้เมื่อจำเป็น ไม่ใช่เพราะดูเท่

## Discussion prompts

- Chain กับ Agent ต่างกันตรงไหน?
- Tool schema ที่ไม่ดีทำให้ model เรียก tool ผิดอย่างไร?
- เมื่อไหร่ควรใช้ LangChain chain, LangChain agent, LangGraph graph?
- ถ้า tool timeout หรือ return malformed data ควรทำอย่างไร?
- Human approval ควรอยู่ก่อนหรือหลัง action tool?
- Multi-agent เพิ่ม reliability หรือเพิ่ม complexity?

## Suggested whiteboard diagram

```text
User/API
  ↓
Input guardrails
  ↓
LangChain components
  ├─ Prompt
  ├─ Model abstraction
  ├─ Tools
  ├─ Parser / structured output
  └─ RAG pipeline
  ↓
LangGraph runtime
  ├─ StateGraph
  ├─ Checkpointer
  ├─ Conditional routing
  ├─ Interrupt / HITL
  └─ Subgraphs / multi-agent
  ↓
Output guardrails + audit log
```

## Common mistakes to warn learners about

- ใช้ LangGraph ทั้งที่ chain เส้นตรงก็พอ
- ใส่ tool เยอะเกินไปใน agent เดียวจน tool overload
- ไม่ validate argument เพราะคิดว่า LLM จะส่งถูกเสมอ
- ให้ action tool ทำงานก่อน approval
- เก็บ raw context ใหญ่เกินไปใน state
- ใช้ thread_id เดียวกันหลาย user
- ไม่ตั้ง max loop/max retry
