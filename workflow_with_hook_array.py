import time
import sys
from langgraph.graph import StateGraph, END
from hook_chain import HookChain
def before_execution_hook(state):
    state["metrics"] = {"start_time": time.time()}
    print(f"[HOOK:before] Event received → {state['event_type']}")
    return state

def error_hook(state, step, error):
    state["errors"].append({"step": step, "error": str(error)})
    print(f"[HOOK:error] Error in {step}: {error}")

def after_execution_hook(state):
    state["metrics"]["end_time"] = time.time()
    state["metrics"]["duration_sec"] = state["metrics"]["end_time"] - state["metrics"]["start_time"]
    print("[HOOK:after] Workflow completed")
    print("[HOOK:after] Metrics:", state["metrics"])
    return state

hook_chain = HookChain()

def hook_before(state):
    print("[HOOK_CHAIN] before step")
    return state

def hook_device_monitor(state):
    print(f"[HOOK_CHAIN] monitoring device: {state.get('target_device')}")
    return state

def hook_error_monitor(state):
    if state["errors"]:
        print("[HOOK_CHAIN] errors detected:", state["errors"])
    return state

def hook_after(state):
    print("[HOOK_CHAIN] after step")
    return state

hook_chain.register(hook_before)
hook_chain.register(hook_device_monitor)
hook_chain.register(hook_error_monitor)
hook_chain.register(hook_after)

def choose_device(state):
    print("[NODE] Choosing device")
    if state["event_type"] == "EVENT_A":
        state["target_device"] = "DeviceB"  
    elif state["event_type"] == "EVENT_B":
        state["target_device"] = "DeviceB"
    return state

def task_a(state):
    print("[NODE] Executing Task A")
    if state["target_device"] != "DeviceA":
        raise RuntimeError("Task A can run only on DeviceA")
    state["results"].append({"task": "TaskA", "device": state["target_device"], "status": "success"})
    return state

def task_b(state):
    print("[NODE] Executing Task B")
    if state["target_device"] != "DeviceB":
        raise RuntimeError("Task B can run only on DeviceB")
    state["results"].append({"task": "TaskB", "device": state["target_device"], "status": "success"})
    return state

def common_task(state):
    print("[NODE] Executing Common Task")
    state["results"].append({"task": "CommonTask", "device": state["target_device"], "status": "success"})
    return state

def safe(node_fn, name):
    def wrapper(state):
        try:
            state = hook_chain.execute(state)
            state = node_fn(state)
            return state
        except Exception as e:
            error_hook(state, name, e)
            state = hook_chain.execute(state)
            return state
    return wrapper

graph = StateGraph(dict) 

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
    {"EVENT_A": "task_a", "EVENT_B": "task_b"},
)

graph.add_edge("task_a", "common_task")
graph.add_edge("task_b", "common_task")
graph.add_edge("common_task", "after")
graph.add_edge("after", END)

workflow = graph.compile()

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python workflow_with_hook_array.py EVENT_A | EVENT_B")
        sys.exit(1)

    event = sys.argv[1]
    if event not in ("EVENT_A", "EVENT_B"):
        print("Invalid event")
        sys.exit(1)

    print(f"\n--- {event} EXECUTION ---")

    result = workflow.invoke({
        "event_type": event,
        "target_device": None,
        "results": [],
        "errors": [],
        "metrics": {},
    })

    print("\nFINAL STATE:")
    print(result)
