import streamlit as st
import os
from datetime import datetime
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_classic.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate
from langchain.tools import tool

# ==========================================
# 1. นิยาม Tools สำหรับ Agent
# ==========================================

@tool
def calculate(expression: str) -> str:
    """ใช้คำนวณสมการคณิตศาสตร์เท่านั้น เช่น '3 * 120 * 0.9'"""
    try:
        result = eval(expression)
        return str(result)
    except Exception as e:
        return f"Error calculating: {e}"

@tool
def check_refund_policy(query: str) -> str:
    """ใช้ตรวจสอบเงื่อนไขและนโยบายการคืนเงิน (Refund Policy) ของบริษัท"""
    return "นโยบายบริษัท: สินค้าทุกชนิดที่ซื้อโดยมีการใช้ส่วนลด (Discount) จะไม่สามารถขอคืนเงิน (Refund) ได้ในทุกกรณี"

@tool
def get_current_date(query: str) -> str:
    """ใช้ดึงข้อมูลวันที่ของวันนี้"""
    today = datetime.now().strftime("%Y-%m-%d")
    return f"วันนี้คือวันที่ {today}"

tools = [calculate, check_refund_policy, get_current_date]

# ==========================================
# 2. ฟังก์ชันหลักสำหรับรันแอปพลิเคชัน
# ==========================================

def main():
    st.set_page_config(page_title="LLM vs Agent Demo", layout="wide")
    st.title("🤖 Mini Demo: Chatbot vs Tool-using Assistant")
    st.markdown("เปรียบเทียบการทำงานระหว่าง LLM ธรรมดา และ Agent ที่สามารถใช้ Tools ได้")

    # Sidebar สำหรับตั้งค่า
    with st.sidebar:
        st.header("⚙️ การตั้งค่า")
        api_key = st.text_input("ใส่ Google Gemini API Key:", type="password")
        
        st.markdown("---")
        mode = st.radio(
            "เลือกโหมดการทำงาน:",
            ["Standard LLM (ไม่มี Tool)", "Agent (มี Tool)"]
        )
        
        st.markdown("---")
        st.markdown("**Tools ที่ Agent มีให้ใช้:**")
        st.markdown("1. 🧮 `calculate` (เครื่องคิดเลข)")
        st.markdown("2. 📜 `check_refund_policy` (เช็คเงื่อนไข)")
        st.markdown("3. 📅 `get_current_date` (ดูวันที่)")

    # ส่วนประมวลผล (Logic)
    sample_query = "วันนี้วันที่เท่าไหร่? และถ้าฉันซื้อสินค้า 3 ชิ้น ชิ้นละ 120 บาท ลด 10% ยอดรวมคือเท่าไหร่ และฉันสามารถ refund ได้ไหม?"
    user_input = st.text_area("💬 พิมพ์คำถามของคุณ:", value=sample_query)

    if st.button("🚀 ส่งข้อความ"):
        if not api_key:
            st.warning("กรุณาใส่ API Key ที่เมนูด้านซ้ายก่อนครับ")
        elif not user_input:
            st.warning("กรุณาพิมพ์คำถาม")
        else:
            os.environ["GOOGLE_API_KEY"] = api_key
            llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

            st.markdown("---")
            st.subheader("📝 ผลลัพธ์:")

            if mode == "Standard LLM (ไม่มี Tool)":
                with st.spinner("LLM กำลังคิด (โดยอาศัยแค่ความจำ)..."):
                    response = llm.invoke(user_input)
                    st.info("**คำตอบจาก Standard LLM:**")
                    st.write(response.content)

            else: # Agent Mode
                with st.spinner("Agent กำลังทำงาน..."):
                    prompt = ChatPromptTemplate.from_messages([
                        ("system", "คุณคือ AI ผู้ช่วยตอบคำถามลูกค้า จงใช้ Tools ที่มีให้เพื่อหาคำตอบที่ถูกต้องที่สุดเสมอ"),
                        ("human", "{input}"),
                        ("placeholder", "{agent_scratchpad}"),
                    ])

                    agent = create_tool_calling_agent(llm, tools, prompt)
                    agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True, return_intermediate_steps=True)
                    
                    response = agent_executor.invoke({"input": user_input})
                    
                    st.success("**กระบวนการคิดของ Agent (Thought Process):**")
                    if response.get("intermediate_steps"):
                        for step in response["intermediate_steps"]:
                            action, observation = step
                            with st.expander(f"🛠️ Agent เรียกใช้ Tool: `{action.tool}`"):
                                st.write("**Input ที่ส่งให้ Tool:**", action.tool_input)
                                st.write("**ผลลัพธ์ที่ได้ (Observation):**", observation)
                    else:
                        st.write("Agent ไม่ได้เรียกใช้ Tool ในรอบนี้")

                    st.info("**คำตอบสุดท้ายจาก Agent:**")
                    st.write(response["output"])

# ==========================================
# 3. จุดเริ่มต้นการทำงานของโปรแกรม
# ==========================================
if __name__ == "__main__":
    main()