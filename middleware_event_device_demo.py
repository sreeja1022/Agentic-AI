from dataclasses import dataclass, field
from typing import Dict, List, Optional
from datetime import datetime

from langgraph.graph import StateGraph


# ======================================================
# 1️⃣ EXECUTION STATE (LangGraph-style shared state)
# ======================================================
@dataclass
class ExecutionState:
    event_type: str
    payload: Dict
    devices: List[str] = field(default_factory=list)
    tasks: List[str] = field(default_factory=list)
    status: Optional[str] = None
    error: Optional[str] = None
    stage: Optional[str] = None
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())


# ======================================================
# 2️⃣ HOOK MANAGER (custom hooks, LangGraph-aligned)
# ======================================================
class HookManager:
    def __init__(self):
        self.hooks = {}

    def register(self, name, fn):
        self.hooks.setdefault(name, []).append(fn)

    def execute(self, name, state: ExecutionState):
        for fn in self.hooks.get(name, []):
            fn(state)


# ======================================================
# 3️⃣ MONITORING (error reporting & observability)
# ======================================================
class Monitor:
    def __init__(self):
        self.failures = []

    def report_error(self, state: ExecutionState):
        print("[Monitor] Error captured")
        self.failures.append({
            "event": state.event_type,
            "devices": state.devices,
            "tasks": state.tasks,
            "error": state.error,
            "stage": state.stage,
            "time": state.timestamp
        })

    def summary(self):
        print("\n--- FAILURE SUMMARY ---")
        for f in self.failures:
            print(f)


monitor = Monitor()


# ======================================================
# 4️⃣ LANGGRAPH WORKFLOW (execution order defined here)
# ======================================================
def choose_devices(state: dict) -> dict:
    event = state["event_type"]

    if event == "EVENT_A":
        state["devices"] = ["DeviceA"]
    elif event == "EVENT_B":
        state["devices"] = ["DeviceB"]
    elif event == "EVENT_COMMON":
        state["devices"] = ["DeviceA", "DeviceB"]
    else:
        raise ValueError("Unknown event type")

    print(f"[Router] {event} → {state['devices']}")
    return state


def execute_tasks(state: dict) -> dict:
    event = state["event_type"]

    for device in state["devices"]:
        if event == "EVENT_A":
            print(f"[TaskA] Executed on {device}")
            state["tasks"].append(f"TaskA@{device}")

        elif event == "EVENT_B":
            print(f"[TaskB] Executed on {device}")
            state["tasks"].append(f"TaskB@{device}")

        elif event == "EVENT_COMMON":
            print(f"[CommonTask] Executed on {device}")
            state["tasks"].append(f"CommonTask@{device}")

    return state


graph = StateGraph(dict)
graph.add_node("choose_devices", choose_devices)
graph.add_node("execute_tasks", execute_tasks)
graph.set_entry_point("choose_devices")
graph.add_edge("choose_devices", "execute_tasks")
workflow = graph.compile()


# ======================================================
# 5️⃣ HOOK IMPLEMENTATIONS (node-style hooks)
# ======================================================
def before_event_hook(state: ExecutionState):
    print("[BeforeHook] Validating event")
    if not state.event_type:
        raise ValueError("event_type is required")


def after_event_hook(state: ExecutionState):
    print("[AfterHook] Running LangGraph workflow")

    graph_state = {
        "event_type": state.event_type,
        "payload": state.payload,
        "devices": [],
        "tasks": []
    }

    result = workflow.invoke(graph_state)

    state.devices = result["devices"]
    state.tasks = result["tasks"]
    state.status = "SUCCESS"


def error_event_hook(state: ExecutionState):
    print("[ErrorHook] Handling failure")
    monitor.report_error(state)


# ======================================================
# 6️⃣ CORE EVENT PROCESSOR 
# ======================================================
class EventProcessor:
    def __init__(self, hooks: HookManager):
        self.hooks = hooks

    def process_event(self, event_type: str, payload: Dict):
        state = ExecutionState(event_type=event_type, payload=payload)

        try:
            self.hooks.execute("before_event", state)
            self.hooks.execute("after_event", state)
            return state.status

        except Exception as e:
            state.error = str(e)
            state.stage = "process_event"
            self.hooks.execute("on_error", state)
            raise


# ======================================================
# 7️⃣ REGISTER HOOKS & RUN DEMO
# ======================================================
hooks = HookManager()
hooks.register("before_event", before_event_hook)
hooks.register("after_event", after_event_hook)
hooks.register("on_error", error_event_hook)

processor = EventProcessor(hooks)

print("\n--- EVENT_A ---")
print(processor.process_event("EVENT_A", {}))

print("\n--- EVENT_B ---")
print(processor.process_event("EVENT_B", {}))

print("\n--- EVENT_COMMON ---")
print(processor.process_event("EVENT_COMMON", {}))

print("\n--- ERROR CASE ---")
try:
    processor.process_event("EVENT_X", {})
except Exception:
    print("Execution failed as expected")

monitor.summary()

