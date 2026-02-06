import streamlit as st
import pandas as pd
import re
import textwrap
import matplotlib.pyplot as plt
import operator
from typing import TypedDict, Annotated, List, Union, Dict, Any
from langchain_experimental.tools import PythonAstREPLTool
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph import StateGraph, END

# ==========================================
# 1. 页面配置与 Session 初始化
# ==========================================
st.set_page_config(page_title="商业决策 Agent", layout="wide")
st.title("📊 多维商业分析助手")

if "dfs" not in st.session_state:
    st.session_state.dfs = {}
if "messages" not in st.session_state:
    st.session_state.messages = []

# ==========================================
# 2. 定义 LangGraph 的状态 (State)
# ==========================================
class AgentState(TypedDict):
    query: str                # 用户问题
    dfs_dict: Dict[str, Any]  # 数据字典
    
    code: str                 # 生成的代码
    execution_result: str     # 运行结果
    figure: Any               # 图片对象
    insight: str              # 商业洞察
    
    error_count: int          # 错误计数
    max_retries: int          # 最大重试
    messages: Annotated[List[BaseMessage], operator.add] # 消息历史

# ==========================================
# 3. 定义节点函数 (Nodes)
# ==========================================

def coder_node(state: AgentState):
    """负责编写和修正代码的节点 (One-Shot Prompting 增强版)"""
    retry_msg = f"(第 {state['error_count'] + 1} 次尝试)" if state['error_count'] > 0 else ""
    print(f"--- 🤖 Coder 正在工作 {retry_msg} ---")
    
    # 动态生成数据目录
    data_catalog = "【重要：当前内存中已存在的 DataFrame 变量】\n"
    for name, df in state['dfs_dict'].items():
        data_catalog += f"- 变量名 `{name}` : 包含列 {df.columns.tolist()}\n"
        
    history_str = ""
    for msg in state['messages']:
        if isinstance(msg, HumanMessage):
            history_str += f"\n❌ 上次报错/反馈: {msg.content}\n"

    template = """
    你是一个 Python 数据分析专家。你目前拥有以下数据表：
    
    【数据环境】
    {data_catalog}
    
    【任务】根据用户提问编写 Python 代码。如果需要跨表分析，请使用 `pd.merge()`。
    {query}
    
    【严格约束】
    1. 代码块内部**严禁**随意缩进，所有顶级语句（import, 变量定义）必须顶格写。
    2. 代码的最后一行必须是用 `print()` 打印出关键结果的 DataFrame 或 Series
    3. 绘图必须赋值给 `fig` 变量。
    4. 结果必须包裹在 ```python...``` 代码块中。
    5. 为了避免字体乱码，plt.title(), xlabel(), ylabel() 中的文字必须使用英文
    6. 如果有绘图，请确保 plt.show() 之后，必须再 print() 一次关键结果的 DataFrame 或 Series。
    
    【历史纠错】
    1. 如果之前代码执行失败，这里会显示错误信息，请根据错误修正代码
    2. 当前环境已加载变量，严禁读取本地文件
    {history}
    """
    # template = textwrap.dedent("""
    # 你是一个 Python 数据分析专家。

    # 【数据环境】(已加载的 DataFrame 变量)
    # {data_catalog}

    # 【任务】{query}

    # 【代码编写格式模板 (仅供格式参考，严禁抄袭内容)】
    # 请务必遵循以下结构编写代码：
    # ```python
    # import pandas as pd
    # import matplotlib.pyplot as plt

    # # 1. 数据处理 (注意：所有代码必须顶格写，不要缩进！)
    # # [在此处编写你的逻辑，直接使用变量名，不要 read_csv]
    # # df_result = ... 
    
    # # 2. 绘图 (如有需要)
    # # [在此处编写绘图代码，标题/标签使用英文]
    # fig, ax = plt.subplots()
    # # ax.plot(...)
    
    # # 3. 核心结论输出 (⚠️ 必须放在最后一行！)
    # # 必须 print 最终结果，否则分析失败
    # print(df_result) 
    # ```

    # 【严格约束】
    # 1. **逻辑独立**：上面的代码只是格式模板，**严禁**直接复制模板中的逻辑！请根据【任务】编写真正的逻辑。
    # 2. **禁止缩进**：import 和变量定义必须顶格。
    # 3. **禁止读取文件**：严禁使用 `pd.read_csv`。
    # 4. **必须输出**：代码**最后一行**必须是 `print()` 语句。

    # 【历史纠错】
    # 如果之前代码执行失败，这里会显示错误信息，请根据错误修正代码
    # {history}
    # """)
    
    prompt = ChatPromptTemplate.from_template(template)
    llm = ChatOllama(model="qwen2.5-coder", temperature=0)
    
    chain = prompt | llm
    response = chain.invoke({
        "data_catalog": data_catalog,
        "query": state['query'],
        "history": history_str
    })
    
    content = response.content
    
    # 正则提取逻辑 (保持不变)
    match = re.search(r"```python\s*(.*?)```", content, re.DOTALL | re.IGNORECASE)
    if not match:
        match = re.search(r"```\s*(.*?)```", content, re.DOTALL)
        
    if match:
        code = match.group(1).strip()
    else:
        if "print(" in content or "plt." in content:
            code = content
        else:
            code = ""

    if not code:
        return {"code": "ERROR_NO_CODE_EXTRACTED"}
        
    return {"code": code}

def executor_node(state: AgentState):
    """负责运行代码的节点 (增加空代码拦截)"""
    print("--- ⚙️ Executor 正在运行 ---")
    
    code = state['code']
    
    # 如果 Coder 没生成有效代码，直接报错重试
    if code == "ERROR_NO_CODE_EXTRACTED" or not code.strip():
        error_msg = "模型未生成有效的 Python 代码块。"
        return {
            "execution_result": "ERROR",
            "messages": [HumanMessage(content=error_msg)],
            "error_count": state['error_count'] + 1
        }

    tool = PythonAstREPLTool(locals=state['dfs_dict'])
    
    try:
        plt.clf()
        result = tool.run(code)
        
        # 检查是否包含 Error Traceback
        if "Traceback" in str(result) or "Error:" in str(result):
            raise Exception(str(result))
            
        fig = tool.locals.get("fig", None)
        
        # 如果运行成功但结果为空，也要报错提示它 print
        if not str(result).strip() and not fig:
            raise Exception("代码执行成功，但没有输出任何结果。请确保最后一行使用了 print() 打印数据。")
        
        return {
            "execution_result": str(result),
            "figure": fig
        }
        
    except Exception as e:
        error_msg = str(e)
        print(f"执行报错: {error_msg}")
        return {
            "execution_result": "ERROR",
            "messages": [HumanMessage(content=f"代码执行报错: {error_msg}")],
            "error_count": state['error_count'] + 1
        }

def analyst_node(state: AgentState):
    """负责生成洞察的节点 """
    print("---  Analyst 正在思考 ---")
    
    query = state['query']
    result = state['execution_result']
    
    # 如果结果是 ERROR 或者太短，直接拒绝分析
    if result == "ERROR" or len(str(result)) < 5:
        return {"insight": "分析失败：代码执行未产生有效数据，无法生成商业洞察。请检查代码逻辑或重试。"}
    
    llm = ChatOllama(model="llama3.1", temperature=0.5)
    
    template = """
    你是一个严谨的数据分析师。
    
    【用户问题】{query}
    【实际数据结果】
    {result}
    
    【任务】
    请仅根据【实际数据结果】回答问题。
    1. 给出简短商业洞察
    2. 如果结果中包含数据，请总结关键点，如果结果是空的，请直接说“数据不足”。
    3. 严禁编造数据。
    """
    prompt = ChatPromptTemplate.from_template(template)
    response = (prompt | llm).invoke({"query": query, "result": result})
    
    return {"insight": response.content}

def should_continue(state: AgentState):
    """路由逻辑：决定下一步去哪"""
    result = state['execution_result']
    error_count = state['error_count']
    max_retries = state['max_retries']
    
    if result == "ERROR":
        if error_count < max_retries:
            return "retry"  # 回到 Coder
        else:
            return "give_up" # 放弃，直接去 End
    else:
        return "success"   # 去 Analyst

# ==========================================
# 4. 组装 Graph
# ==========================================
workflow = StateGraph(AgentState)

workflow.add_node("coder", coder_node)
workflow.add_node("executor", executor_node)
workflow.add_node("analyst", analyst_node)

workflow.set_entry_point("coder")

workflow.add_edge("coder", "executor")
workflow.add_conditional_edges(
    "executor",
    should_continue,
    {
        "retry": "coder",
        "give_up": END, 
        "success": "analyst"
    }
)
workflow.add_edge("analyst", END)

app_graph = workflow.compile()

# ==========================================
# 5. Streamlit 前端逻辑
# ==========================================

# 侧边栏上传
with st.sidebar:
    st.header("🗂️ 数据上传")
    uploaded_files = st.file_uploader("上传 CSV 文件", type=["csv"], accept_multiple_files=True)
    
    if uploaded_files:
        for file in uploaded_files:
            table_name = file.name.replace(".csv", "").replace("olist_", "").replace("_dataset", "")
            if table_name not in st.session_state.dfs:
                df = pd.read_csv(file)
                st.session_state.dfs[table_name] = df
                st.success(f"已加载: {table_name}")

    if st.button("🧹 清空数据"):
        st.session_state.dfs = {}
        st.session_state.messages = []
        st.rerun()

# 聊天界面
if st.session_state.dfs:
    st.info(f"📚 当前可用表: {', '.join(st.session_state.dfs.keys())}")
    
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if query := st.chat_input("请输入您的分析需求..."):
        # 1. 显示用户输入
        st.session_state.messages.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)

        # 2. 调用 LangGraph
        with st.chat_message("assistant"):
            status_container = st.status("🤖 AI 正在思考...", expanded=True)
            
            # 初始化状态
            initial_state = {
                "query": query,
                "dfs_dict": st.session_state.dfs,
                "error_count": 0,
                "max_retries": 5,
                "messages": []
            }
            
            try:
                # 运行图
                final_state = app_graph.invoke(initial_state)
                
                # 提取结果
                code = final_state.get("code", "")
                result = final_state.get("execution_result", "")
                fig = final_state.get("figure", None)
                insight = final_state.get("insight", "")
                
                status_container.update(label="✅ 分析完成!", state="complete", expanded=False)
                
                # 展示结果
                if code:
                    with st.expander("查看 Python 代码"):
                        st.code(code, language="python")
                
                if fig:
                    st.pyplot(fig)
                    
                if insight:
                    st.markdown("### 💡 智能洞察")
                    st.write(insight)
                    response_content = insight
                else:
                    st.text(result)
                    response_content = result

                # 保存历史
                st.session_state.messages.append({
                    "role": "assistant", 
                    "content": response_content
                })

            except Exception as e:
                status_container.update(label="❌ 系统错误", state="error")
                st.error(f"运行过程中发生严重错误: {e}")
else:
    st.warning("👈 请先在侧边栏上传数据开始分析")