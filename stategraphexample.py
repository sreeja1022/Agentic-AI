from typing import TypedDict
from langgraph.graph import StateGraph, END

class State(TypedDict):
    count: int

def increment(state: State) -> State:
    state["count"] += 1
    return state

graph = StateGraph(State)
graph.add_node("inc", increment)
graph.set_entry_point("inc")
graph.add_edge("inc", END)

workflow = graph.compile()

result = workflow.invoke({"count": 1})
print(result)
