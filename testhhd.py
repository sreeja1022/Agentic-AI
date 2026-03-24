# simple_middleware_agent.py

from typing import Any, Literal, List, Dict

from langchain.agents import create_agent
from langchain.agents.middleware import before_agent, wrap_tool_call, after_agent, AgentState
from langchain.tools import tool
from langchain.chat_models import ChatOpenAI
from langchain_core.messages import ToolMessage

# -----------------------------------
# 1) Custom state: store event, target device, results, errors
# -----------------------------------
class MyState(AgentState):
    event_type: Literal["EVENT_A", "EVENT_B"]
    target_device: str | None = None
    results: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []

# -----------------------------------
# 2) Tools (Task A, Task B, Common Task)
# -----------------------------------
@tool
def task_a(device: str) -> str:
    # Only runs on DeviceA
    if device != "DeviceA":
        raise ValueError("Task A can run only on DeviceA")
    return f"Task A succeeded on {device}"

@tool
def task_b(device: str) -> str:
    # Only runs on DeviceB
    if device != "DeviceB":
        raise ValueError("Task B can run only on DeviceB")
    return f"Task B succeeded on {device}"

@tool
def common_task(device: str) -> str:
    # Always works
    return f"Common Task succeeded on {device}"

# -----------------------------------
# 3) Middleware hooks
# -----------------------------------

# before_agent: route event to device
@before_agent(state_schema=MyState)
def route_event_to_device(state: MyState, runtime) -> dict[str, Any] | None:
    if state["event_type"] == "EVENT_A":
        return {"target_device": "DeviceA"}
    elif state["event_type"] == "EVENT_B":
        return {"target_device": "DeviceB"}
    return None

# wrap_tool_call: execute tool and catch errors
@wrap_tool_call
def run_tool_and_catch_errors(request, handler):
    state: MyState = request.state  # type: ignore
    name = request.tool_call["name"]
    device = state.get("target_device")

    try:
        # Run the tool
        output = handler(request)  # actual tool call
        # Save success result
        state["results"].append({"tool": name, "output": output})
        return output

    except Exception as e:
        # On error: save info
        err = {"tool": name, "error": str(e)}
        state["errors"].append(err)
        # Return a ToolMessage so agent keeps going
        return ToolMessage(
            content=f"Error in {name}: {str(e)}",
            tool_call_id=request.tool_call["id"],
            name=name,
            status="error",
        )

# after_agent: produce final summary
@after_agent
def produce_final_summary(state: MyState) -> dict[str, Any] | None:
    return {
        "summary": {
            "event_type": state["event_type"],
            "target_device": state["target_device"],
            "results": state["results"],
            "errors": state["errors"],
        }
    }

# -----------------------------------
# 4) Create the agent with middleware
# -----------------------------------
model = ChatOpenAI(model="gpt-4o-mini")

agent = create_agent(
    model=model,
    tools=[task_a, task_b, common_task],
    state_schema=MyState,
    middleware=[
        route_event_to_device,
        run_tool_and_catch_errors,
        produce_final_summary,
    ],
)

# -----------------------------------
# 5) Example: running with both events
# -----------------------------------
if __name__ == "__main__":
    print("\n--- RUN: EVENT_A ---")
    result_a = agent.invoke({
        "messages": [{"role":"user","content":"EVENT_A"}],
        "event_type": "EVENT_A",
    })
    print(result_a)

    print("\n--- RUN: EVENT_B ---")
    result_b = agent.invoke({
        "messages": [{"role":"user","content":"EVENT_B"}],
        "event_type": "EVENT_B",
    })
    print(result_b)
