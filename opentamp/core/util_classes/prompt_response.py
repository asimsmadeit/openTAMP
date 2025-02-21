class PromptResponse(object):
    def __init__(self, args):
        self.__type = 'prompt_response'
        self.__base_type = 'prompt_response'
        self.responses = [args[0]]