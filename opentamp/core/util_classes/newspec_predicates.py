from opentamp.core.internal_repr.predicate import Predicate
import numpy as np


class IsHelloWorld(Predicate):
    """IsHelloWorld Robot - simple predicate for testing."""

    def __init__(self, name, params, expected_param_types, env=None, debug=False):
        self.robot, = params
        super(IsHelloWorld, self).__init__(name, params, expected_param_types, env=env)

    def test(self, time, negated=False, tol=None):
        if self.robot.speech[0, time] == "Hello World!":
            print('Testing Predicate IsHelloWorld')
            return not negated
        return negated

class IsOnes(Predicate):
    """IsOnes Robot - simple predicate for testing."""

    def __init__(self, name, params, expected_param_types, env=None, debug=False):
        self.robot, = params
        super(IsOnes, self).__init__(name, params, expected_param_types, env=env)

    def test(self, time, negated=False, tol=None):
        if np.all(self.robot.pose[:, time] - 1.) < 0.01:
            print('Testing Predicate IsOnes')
            return not negated
        return negated
