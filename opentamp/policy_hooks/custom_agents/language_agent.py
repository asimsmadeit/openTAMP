from opentamp.policy_hooks.custom_agents.rnn_gym_agent import RnnGymAgent
import numpy as np

# stub agent class for language domain
class LanguageAgent(RnnGymAgent):
    def get_hl_info(self, state=None, targets=None, problem=None, domain=None, goal=None, cond=0, plan=None, act=0, eval_spawn=False, index=None):
        print('Index for this run is: ', index)
        return [], '(ParagraphExplainsThesis paragraph thesis )', [], np.array([0.])

    def populate_sim_with_facts(self, problem):
        pass