from typing import TypedDict, List, Dict, Literal
import time

from langgraph.graph import StateGraph, END


# =====================================================
# 1. STATE DEFINITION
# =====================================================

class WorkflowState(TypedDict):
    event_type: Literal["EVENT_A", "EVENT_B"]
    target_device: str | None
    results: List[Dict]
    errors: List[Dict]
    metrics: Dict[str, float]


# =====================================================
# 2. HOOKS (Cross-cutting concerns)
# =====================================================

def before_execution_hook(state: WorkflowState) -> WorkflowState:
    """Executed before any business logic."""
    state["metrics"] = {"start_time": time.time()}
    print(f"[HOOK:before] Event received → {state['event_type']}")
    return state


def error_hook(state: WorkflowState, step: str, error: Exception):
    """Centralized error handling hook."""
    err = {
        "step": step,
        "error": str(error),
    }
    state["errors"].append(err)
    print(f"[HOOK:error] Error in {step}: {error}")


def after_execution_hook(state: WorkflowState) -> WorkflowState:
    """Executed after workflow completion."""
    state["metrics"]["end_time"] = time.time()
    state["metrics"]["duration_sec"] = (
        state["metrics"]["end_time"] - state["metrics"]["start_time"]
    )

    print("[HOOK:after] Workflow completed")
    print("[HOOK:after] Metrics:", state["metrics"])
    return state


# =====================================================
# 3. BUSINESS NODES
# =====================================================

def choose_device(state: WorkflowState) -> WorkflowState:
    """Route device based on event."""
    print("[NODE] Choosing device")

    if state["event_type"] == "EVENT_A":
        state["target_device"] = "DeviceBB"
    elif state["event_type"] == "EVENT_B":
        state["target_device"] = "DeviceB"
    else:
        raise ValueError("Unknown event")

    return state


def task_a(state: WorkflowState) -> WorkflowState:
    print("[NODE] Executing Task A")

    if state["target_device"] != "DeviceA":
        raise RuntimeError("Task A can run only on DeviceA")

    state["results"].append(
        {"task": "TaskA", "device": state["target_device"], "status": "success"}
    )
    return state


def task_b(state: WorkflowState) -> WorkflowState:
    print("[NODE] Executing Task B")

    if state["target_device"] != "DeviceB":
        raise RuntimeError("Task B can run only on DeviceB")

    state["results"].append(
        {"task": "TaskB", "device": state["target_device"], "status": "success"}
    )
    return state


def common_task(state: WorkflowState) -> WorkflowState:
    print("[NODE] Executing Common Task")

    state["results"].append(
        {"task": "CommonTask", "device": state["target_device"], "status": "success"}
    )
    return state


# =====================================================
# 4. SAFE WRAPPER (injects error hook)
# =====================================================

def safe(node_fn, name):
    def wrapper(state: WorkflowState) -> WorkflowState:
        try:
            return node_fn(state)
        except Exception as e:
            error_hook(state, name, e)
            return state
    return wrapper


# =====================================================
# 5. GRAPH DEFINITION
# =====================================================
graph = StateGraph(WorkflowState)

graph.add_node("before", before_execution_hook)
graph.add_node("choose_device", safe(choose_device, "choose_device"))
graph.add_node("task_a", safe(task_a, "task_a"))
graph.add_node("task_b", safe(task_b, "task_b"))
graph.add_node("common_task", safe(common_task, "common_task"))
graph.add_node("after", after_execution_hook)

graph.set_entry_point("before")

graph.add_edge("before", "choose_device")

graph.add_conditional_edges(
    "choose_device",
    lambda s: s["event_type"],
    {
        "EVENT_A": "task_a",
        "EVENT_B": "task_b",
    },
)

graph.add_edge("task_a", "common_task")
graph.add_edge("task_b", "common_task")
graph.add_edge("common_task", "after")
graph.add_edge("after", END)

workflow = graph.compile()


# =====================================================
# 6. RUN EXAMPLES
# =====================================================

import sys

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python simple_agent_middleware.py EVENT_A | EVENT_B")
        sys.exit(1)

    event = sys.argv[1]

    if event not in ("EVENT_A", "EVENT_B"):
        print("Invalid event. Use EVENT_A or EVENT_B.")
        sys.exit(1)

    print(f"\n--- {event} FLOW ---")

    result = workflow.invoke({
        "event_type": event,
        "target_device": None,
        "results": [],
        "errors": [],
        "metrics": {},
    })

    print(result)
