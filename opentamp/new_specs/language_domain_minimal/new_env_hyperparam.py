import opentamp
from opentamp.policy_hooks.custom_agents.language_agent import LanguageAgent
from opentamp.envs.language_env import LanguageEnvWrapper

def response_hook(plan, active_ts):
      ### In the response hook, we will use the language model to generate a paragraph of text.

      ### TODO REPLACE LOGIC HERE WITH LLM CALLS IMPLEMENTING ACTIONS
      response = 'Lorem ipsum dolor sit amet, consectetur adipiscing elit, sed do eiusmod tempor incididunt ut labore et dolore magna aliqua. Ut enim ad minim veniam, quis nostrud exercitation ullamco laboris nisi ut aliquip ex ea commodo consequat. Duis aute irure dolor in reprehenderit in voluptate velit esse cillum dolore eu fugiat nulla pariatur. Excepteur sint occaecat cupidatat non proident, sunt in culpa qui officia deserunt mollit anim id est laborum.' 
      ### TODO END

      for a in plan.actions:
         if a.active_timesteps[0] == active_ts[0]:
            break

      breakpoint()

      if a.name == 'decide_thesis' and a.active_timesteps[0] == 0:
         return {
            'thesis': 'Lorem ipSOME lmao goteeem',
         }
      elif a.name == 'decide_thesis' and a.active_timesteps[0] == 2:
         return {
            'thesis': 'Lorem ipsum',
         }
      elif a.name == 'write_example_paragraph':
         return {
            'paragraph': response
         }

def refresh_config():    
    config = {
       'meta_file': opentamp.__path__._path[0] + '/new_specs/language_domain_minimal/language_meta.json',
       'acts_file': opentamp.__path__._path[0] + '/new_specs/language_domain_minimal/language_acts.json',
       'prob_file': opentamp.__path__._path[0] + '/new_specs/language_domain_minimal/language_prob.json',
       'agent_type': LanguageAgent,
       'gym_env_type': LanguageEnvWrapper,
       'response_hook': response_hook
    }
    
    return config