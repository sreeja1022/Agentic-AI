#HOOK CONTEXT
class HookContext:
    def __init__(self, device_id, operation, payload):
        self.device_id = device_id
        self.operation = operation
        self.payload = payload
        self.result = None
        self.error = None
#HOOK MANAGER
class HookManager:
    def __init__(self):
        self._hooks = {}

    def register(self, event_name, handler):
        self._hooks.setdefault(event_name, []).append(handler)

    def execute(self, event_name, context):
        for handler in self._hooks.get(event_name, []):
            handler(context)
            #LANGGRAPH WORKFLOW(ORCHESTRATION LAYER)
from langgraph.graph import StateGraph

def audit_node(state):
    print(f"[Audit] Device {state['device_id']} updated")
    return state

def notify_node(state):
    print(f"[Notification] Notifying team for device {state['device_id']}")
    return state

# Build workflow graph
graph = StateGraph(dict)

graph.add_node("audit", audit_node)
graph.add_node("notify", notify_node)

graph.set_entry_point("audit")
graph.add_edge("audit", "notify")

workflow = graph.compile()
#BEFORE HOOK VALIDATION
def before_update_hook(context):
    if not context.device_id:
        raise Exception("Invalid device ID")
    #After Hook (Trigger LangGraph)
def after_update_hook(context):
    workflow.invoke({
        "device_id": context.device_id,
        "result": context.result
    })
    #Error Hook
def error_hook(context):
    print(f"[Error] Device update failed: {context.error}")
#Device Feature (Core Logic)
class DeviceService:
    def __init__(self, hook_manager):
        self.hook_manager = hook_manager

    def update_device(self, device_id, payload):
        context = HookContext(device_id, "update", payload)

        try:
            self.hook_manager.execute("before_device_update", context)

            # Core device logic (simulated)
            context.result = f"Device {device_id} updated successfully"

            self.hook_manager.execute("after_device_update", context)
        

        except Exception as e:
            context.error = str(e)
            self.hook_manager.execute("on_device_update_error", context)
            raise
        return context.result

# Register Hooks and Run
hook_manager = HookManager()

hook_manager.register("before_device_update", before_update_hook)
hook_manager.register("after_device_update", after_update_hook)
hook_manager.register("on_device_update_error", error_hook)

device_service = DeviceService(hook_manager)

result = device_service.update_device("D500", {"firmware": "20"})
print(result)



