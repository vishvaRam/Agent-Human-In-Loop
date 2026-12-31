from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph, MessagesState


def node(state: MessagesState):
    writer = get_stream_writer()
    print("WRITER", repr(writer))
    return {"messages": [{"role": "assistant", "content": "ok"}]}


g = StateGraph(MessagesState)
g.add_node("eval", node)
g.add_edge(START, "eval")
g.add_edge("eval", END)
app = g.compile()
print("INVOKE", app.invoke({"messages": []}, config={"configurable": {"thread_id": "x"}}))
