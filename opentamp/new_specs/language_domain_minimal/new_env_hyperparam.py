import opentamp
from opentamp.policy_hooks.custom_agents.language_agent import LanguageAgent
from opentamp.envs.language_env import LanguageEnvWrapper
import openai

def refresh_config():
    def response_hook(plan, active_ts):
        ### In the response hook, we will use the language model to generate a paragraph of text.

        response = 'Lorem ipsum dolor sit amet, consectetur adipiscing elit, sed do eiusmod tempor incididunt ut labore et dolore magna aliqua. Ut enim ad minim veniam, quis nostrud exercitation ullamco laboris nisi ut aliquip ex ea commodo consequat. Duis aute irure dolor in reprehenderit in voluptate velit esse cillum dolore eu fugiat nulla pariatur. Excepteur sint occaecat cupidatat non proident, sunt in culpa qui officia deserunt mollit anim id est laborum.' 

        return {
           'paragraph': response
        }
        
    
    config = {
       'meta_file': opentamp.__path__._path[0] + '/new_specs/language_domain_minimal/language_meta.json',
       'acts_file': opentamp.__path__._path[0] + '/new_specs/language_domain_minimal/language_acts.json',
       'prob_file': opentamp.__path__._path[0] + '/new_specs/language_domain_minimal/language_prob.json',
       'agent_type': LanguageAgent,
       'gym_env_type': LanguageEnvWrapper,
       'response_hook': response_hook
    }
    
    return config