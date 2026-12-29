# LangChain 与 LangGraph

> 摘要：LangChain 用统一抽象把模型、提示、工具、检索串成可组合管道（LCEL），LangGraph 在其上提供带状态与检查点的图式编排，适合需要循环、分支与人在回路的 Agent。本文讲清两者关系、最小示例与常见坑。　更新：2026-11-24

## 定位

直接调厂商 SDK 写一个「问一句答一句」的 Demo 很简单，但一旦要接知识库、加工具、做多轮记忆、失败重试、人工审核，状态与流程会迅速失控。LangChain 的价值是把这些重复劳动抽象成标准组件，让「提示 → 模型 → 解析 → 检索 → 工具」能以声明式方式拼接；LangGraph 则解决 LangChain 早期链条「只能线性、难以循环」的问题，用状态图表达带分支和回边的 Agent 控制流。

两者不是替代关系：LangGraph 是 LangChain 生态里的编排层，可以独立使用，也可以复用 LangChain 的模型与工具抽象。理解「LangChain 管组件，LangGraph 管流程」是选型的关键。

## 核心能力

LangChain 的主要抽象：

| 抽象 | 作用 | 典型实现 |
|---|---|---|
| ChatModel | 统一各家模型的对话接口 | `ChatOpenAI`、`ChatAnthropic` |
| Prompt | 模板化提示，支持变量与消息角色 | `ChatPromptTemplate` |
| OutputParser | 把模型输出解析成结构化对象 | `StrOutputParser`、`PydanticOutputParser` |
| Retriever | 统一检索接口，接向量库 | `VectorStoreRetriever` |
| Tool | 给模型调用的函数描述 | `@tool` 装饰器 |
| Runnable | 所有组件的统一接口，可组合 | `.invoke/.stream/.batch` |

LangGraph 的关键概念：

- **State（状态）**：一个 `TypedDict`，节点之间共享；用 `Annotated[list, add_messages]` 这类 reducer 定义字段如何合并。
- **Node（节点）**：一个函数，读状态、返回状态增量。
- **Edge（边）**：普通边表示固定跳转，条件边（`add_conditional_edges`）根据状态决定下一节点，从而支持分支与循环。
- **Checkpointer（检查点）**：每步持久化状态，支持断点续跑、多轮记忆、时间旅行调试。
- **人在回路（Human-in-the-loop）**：用 `interrupt` 暂停图，等待人工确认后恢复。

## 快速上手

安装：

```bash
pip install -U langchain langgraph langchain-openai
```

LCEL 管道：用 `|` 把组件串起来，天然支持流式与异步：

```python
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

prompt = ChatPromptTemplate.from_messages([
    ("system", "你是简洁的技术讲师。"),
    ("user", "{question}"),
])
chain = prompt | ChatOpenAI(model="gpt-4o-mini") | StrOutputParser()
print(chain.invoke({"question": "什么是 LCEL？"}))
```

LangGraph 最小状态图（结构示意，节点函数为伪代码）：

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END

class State(TypedDict):
    question: str
    answer: str

def retrieve(state: State) -> dict:
    return {"answer": "检索到的上下文……"}   # 伪代码

def generate(state: State) -> dict:
    return {"answer": state["answer"] + " → 生成结果"}  # 伪代码

g = StateGraph(State)
g.add_node("retrieve", retrieve)
g.add_node("generate", generate)
g.add_edge(START, "retrieve")
g.add_edge("retrieve", "generate")
g.add_edge("generate", END)

app = g.compile()
print(app.invoke({"question": "LangGraph 有什么用？"}))
```

要加循环，把 `generate` 后用 `add_conditional_edges` 判断「是否需要再检索」，指回 `retrieve` 即可；要加记忆，`compile(checkpointer=MemorySaver())` 并按 `thread_id` 调用。

## 关键概念

- **Runnable 协议**：`.invoke`（同步）、`.ainvoke`（异步）、`.stream`（流式）、`.batch`（批量）四件套，所有组件都实现它，才能用 `|` 自由组合。
- **链与图的分界**：线性、无环、无持久化需求 → LCEL 足够；有循环、分支、多 Agent、需要断点恢复 → 上 LangGraph。
- **检查点与线程**：`thread_id` 是会话标识，同一 `thread_id` 共享历史；生产环境把 `MemorySaver` 换成数据库/SQLite 检查点。
- **状态 reducer**：不写 reducer 的字段是「覆盖」，写了 `add_messages` 的字段是「追加」，这是消息历史不丢的关键。
- **回调与追踪**：LangChain 通过回调系统把每一步的输入输出、耗时、token 用量抛给监听器，接 LangSmith 或自建日志都靠它；不接追踪时，链内部出错很难定位到具体组件。

## 与替代方案对比

| 维度 | 纯 SDK 直调 | LangChain（LCEL） | LangGraph |
|---|---|---|---|
| 抽象层级 | 最低 | 中，组件化 | 高，图式流程 |
| 适合复杂度 | 单轮、少工具 | 线性 RAG、工具链 | 循环 Agent、多步审批 |
| 调试成本 | 低，所见即所得 | 中，需理解 Runnable | 中高，但有状态可视化 |
| 版本稳定性 | 取决于厂商 | 迭代快，接口偶有变动 | 相对稳定但仍在演进 |
| 依赖体积 | 最小 | 中 | 中 |

## 常见坑

1. **抽象过重**：一个只需「拼 prompt 调模型」的功能，引入整套框架反而增加排查成本。先用最薄的 SDK，复杂度上来再迁移。
2. **版本变动**：LangChain 拆包频繁（`langchain-core`、`langchain-community`、各厂商包分离），网上旧教程的 import 路径常常失效。锁定版本、以当前版本文档为准。
3. **把业务逻辑塞进 Prompt**：条件判断、数据校验应放在代码或图节点里，而不是让模型「读提示自己判断」。
4. **状态设计随意**：LangGraph 的 State 一旦膨胀，节点间耦合会变严重；按职责拆分字段，避免全量透传。
5. **忽略可观测**：图执行路径不记录日志，出问题时很难复现；配合 LangSmith 或自建 trace。

## 适用与不适用

**适用**：需要统一多模型供应商；RAG 与工具调用的标准组装；多步 Agent 需要分支、循环、人工审核；想把流程可视化与可回放。

**不适用**：极简单轮问答（直接用 SDK）；对启动体积和依赖极度敏感的嵌入式场景；团队没有维护第三方框架版本升级的精力时，自研薄封装可能更稳。

## 相关条目

- [总目录](../../00-AI知识库总目录.md)
- [Dify与Coze](Dify与Coze.md)
- [工作流编排平台](../工作流与可视化/工作流编排平台.md)
- [工具调用与函数调用](../../04-方法技术/Agent与应用/工具调用与函数调用.md)
- [多智能体编排](../../04-方法技术/Agent与应用/多智能体编排.md)
- [检索增强生成（RAG）](../../02-概念原理/检索增强生成（RAG）.md)
