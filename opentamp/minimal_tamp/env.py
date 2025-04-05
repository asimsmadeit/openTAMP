class PlanningEnv():
    def __init__(self):
        self.state = self.get_init_state()
        self.plan_attrs = self.get_plan_attrs()

    def get_init_state(self):
        return 0

    def get_plan_attrs(self):
        return {} # TODO: expect a dict of parameter name -> dict of parameter attrs. Use current state

    def reset_to_state(self, x0):
        self.state = x0
    