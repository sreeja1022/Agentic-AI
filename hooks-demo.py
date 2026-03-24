from __future__ import annotations

import time
import traceback
from typing import Any, Dict, List
from typing_extensions import NotRequired, Literal

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, AgentState
from langchain.agents.middleware import before_agent, after_agent, wrap_tool_call
from langchain.messages import ToolMessage

from langchain.tools import tool, ToolRuntime
from langchain.chat_models import init_chat_model


# ============================================================
# 1) CUSTOM STATE (TypedDict) - shared by tools + middleware
# ============================================================

EventType = Literal["EVENT_A", "EVENT_B", "EVENT_COMMON"]

class DeviceState(AgentState):
    # Inputs / routing
    event_type: EventType
    devices: NotRequired[List[str]]

    # Outputs
    results: NotRequired[Dict[str, Dict[str, Any]]]   # results[device][task] = output
    errors: NotRequired[List[Dict[str, Any]]]         # structured errors
    metrics: NotRequired[Dict[str, Any]]              # counts + timings


# ============================================================
# 2) TOOLS (business logic)
#    - They update runtime.state (the shared DeviceState)
# ============================================================

@tool
def choose_devices(runtime: ToolRuntime[None, DeviceState]) -> str:
    """Choose devices based on runtime.state['event_type'] and store them in state."""
    event = runtime.state["event_type"]

    if event == "EVENT_A":
        devices = ["DeviceA"]
    elif event == "EVENT_B":
        devices = ["DeviceB"]
    elif event == "EVENT_COMMON":
        devices = ["DeviceA", "DeviceB"]
    else:
        raise ValueError(f"Unknown event_type: {event}")

    runtime.state["devices"] = devices
    runtime.state.setdefault("results", {})
    runtime.state.setdefault("errors", [])
    runtime.state.setdefault("metrics", {"counters": {}, "latencies_ms": {}})

    return f"Routed event={event} -> devices={devices}"


@tool
def task_a(runtime: ToolRuntime[None, DeviceState], device: str) -> dict:
    """Run TaskA on DeviceA only."""
    if device != "DeviceA":
        return {"ok": True, "skipped": True, "reason": "TaskA only runs on DeviceA"}

    # Example failure simulation: remove in real code
    # This just demonstrates middleware catching errors.
    if int(time.time()) % 5 == 0:
        raise RuntimeError("Simulated intermittent failure in TaskA")

    out = {"ok": True, "action": "TaskA executed"}
    runtime.state.setdefault("results", {}).setdefault(device, {})["TaskA"] = out
    return out


@tool
def task_b(runtime: ToolRuntime[None, DeviceState], device: str) -> dict:
    """Run TaskB on DeviceB only."""
    if device != "DeviceB":
        return {"ok": True, "skipped": True, "reason": "TaskB only runs on DeviceB"}

    out = {"ok": True, "action": "TaskB executed"}
    runtime.state.setdefault("results", {}).setdefault(device, {})["TaskB"] = out
    return out


@tool
def common_task(runtime: ToolRuntime[None, DeviceState], device: str) -> dict:
    """Run a common task on any selected device."""
    out = {"ok": True, "action": "CommonTask executed"}
    runtime.state.setdefault("results", {}).setdefault(device, {})["CommonTask"] = out
    return out


# ============================================================
# 3) CUSTOM MIDDLEWARE (your “custom hook”)
#    - before_agent: initialize monitoring
#    - wrap_tool_call: timing + error capture + safe continuation
#    - after_agent: finalize/summary
# ============================================================

class EventDeviceMiddleware(AgentMiddleware[DeviceState]):
    state_schema = DeviceState  # middleware-scoped state extension

    def before_agent(self, state: DeviceState, runtime) -> Dict[str, Any] | None:
        state.setdefault("metrics", {"counters": {}, "latencies_ms": {}})
        state.setdefault("errors", [])
        state.setdefault("results", {})
        return None

    def after_agent(self, state: DeviceState, runtime) -> Dict[str, Any] | None:
        # You could add summary fields here if desired.
        return None

    def wrap_tool_call(self, request, handler):
        """
        Wrap every tool call:
          - record attempt/success/failure counters
          - record latency
          - capture errors into state["errors"]
          - return ToolMessage on error so the agent can continue
        """
        state: DeviceState = request.state
        tool_name = request.tool_call.get("name", "unknown_tool")

        # increment attempt
        counters = state.setdefault("metrics", {}).setdefault("counters", {})
        counters[f"{tool_name}.attempt"] = counters.get(f"{tool_name}.attempt", 0) + 1

        start = time.perf_counter()
        try:
            res = handler(request)
            elapsed_ms = (time.perf_counter() - start) * 1000

            # success + latency
            counters[f"{tool_name}.success"] = counters.get(f"{tool_name}.success", 0) + 1
            lat = state["metrics"].setdefault("latencies_ms", {})
            lat.setdefault(tool_name, []).append(elapsed_ms)

            return res

        except Exception as e:
            elapsed_ms = (time.perf_counter() - start) * 1000

            # failure + latency
            counters[f"{tool_name}.failure"] = counters.get(f"{tool_name}.failure", 0) + 1
            lat = state["metrics"].setdefault("latencies_ms", {})
            lat.setdefault(tool_name, []).append(elapsed_ms)

            # structured error reporting
            state.setdefault("errors", []).append({
                "tool": tool_name,
                "event_type": state.get("event_type"),
                "error_type": type(e).__name__,
                "message": str(e),
                "elapsed_ms": elapsed_ms,
                "traceback": traceback.format_exc(limit=6),
                "ts": time.time(),
            })

            # IMPORTANT: Return ToolMessage (safe failure)
            # so the agent does not crash and can continue.
            return ToolMessage(
                content=f"[ToolError] {tool_name} failed: {type(e).__name__}: {str(e)}",
                tool_call_id=request.tool_call["id"],
            )


# ============================================================
# 4) AGENT (LangGraph-based) that uses tools + middleware
# ============================================================

SYSTEM_PROMPT = """
You are an event router for devices.

Process:
1) Always call choose_devices first.
2) If event_type is EVENT_A:
   - For each selected device: run task_a(device)
3) If event_type is EVENT_B:
   - For each selected device: run task_b(device)
4) For EVENT_COMMON:
   - Do NOT run task_a or task_b unless explicitly asked; just run common_task(device)
5) Always run common_task(device) for every selected device.
6) If a tool returns an error message, continue with remaining steps/devices.
7) Finish by summarizing:
   - selected devices
   - results per device
   - errors (if any)
   - metrics counters
"""

def main():
    # Choose any model you use in your environment
    model = init_chat_model("gpt-5-nano")  # replace as needed

    agent = create_agent(
        model=model,
        tools=[choose_devices, task_a, task_b, common_task],
        middleware=[EventDeviceMiddleware()],
        state_schema=DeviceState,
        system_prompt=SYSTEM_PROMPT,
    )

    # Example invocation:
    # event_type controls routing.
    out = agent.invoke({
        "event_type": "EVENT_A",
        "messages": [{"role": "user", "content": "Handle this event now."}]
    })

    # The agent's final response is in out["messages"] (plus state fields)
    print("\n=== FINAL STATE SNAPSHOT ===")
    print("devices:", out.get("devices"))
    print("results:", out.get("results"))
    print("errors:", out.get("errors"))
    print("metrics:", out.get("metrics"))

if __name__ == "__main__":
    main()
