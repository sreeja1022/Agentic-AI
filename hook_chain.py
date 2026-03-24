class HookChain:
    def __init__(self):
        self._hooks = []   # just a normal list

    def register(self, hook):
        self._hooks.append(hook)

    def execute(self, state):
        for hook in self._hooks:
            state = hook(state)
        return state
