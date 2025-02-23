from opentamp.core.util_classes.common_predicates import ExprPredicate
from sco_py.expr import Expr, AffExpr, EqExpr, LEqExpr
from collections import OrderedDict
import numpy as np

class ParagraphIsExample(ExprPredicate):
    def __init__(self, name, params, expected_param_types, env=None, sess=None, debug=False):
        # NOTE: Below line is for debugging purposes only, should be commented out
        # and line below should be commented in
        # self._debug = True
        # self._debug = debug

        # if self._debug:
        #     self._env.SetViewer("qtcoin")
        # self._env = env
        (self.location, ) = params
        attr_inds = OrderedDict(
            [(self.location, [("value", np.array([0], dtype=np.int_))])]
        )
        # self._param_to_body = {
        #     self.rp: self.lazy_spawn_or_body(self.rp, self.rp.name, self.rp.geom),
        #     self.targ: self.lazy_spawn_or_body(
        #         self.targ, self.targ.name, self.targ.geom
        #     ),
        # }

        # INCONTACT_COEFF = 1e1
        # unused constraints, pass some BS in
        A = np.zeros((1,1))
        b = np.zeros((1,1))
        dummy_expr = AffExpr(A, b)
        val = np.zeros((1, 1)) # output of fcn should be zero
        # val = np.zeros((1, 1))
        e = EqExpr(dummy_expr, val)
        super(ParagraphIsExample, self).__init__(
            name,
            e,
            attr_inds,
            params,
            expected_param_types,
            debug=debug,
            priority=-1
        )

class ThesisIsDecided(ExprPredicate):
    def __init__(self, name, params, expected_param_types, env=None, sess=None, debug=False):
        (self.thesis, ) = params
        attr_inds = OrderedDict(
            [(self.thesis, [("value", np.array([0], dtype=np.int_))])]
        )
        A = np.zeros((1,1))
        b = np.zeros((1,1))
        dummy_expr = AffExpr(A, b)
        val = np.zeros((1, 1)) # output of fcn should be zero
        e = EqExpr(dummy_expr, val)
        super(ThesisIsDecided, self).__init__(
            name,
            e,
            attr_inds,
            params,
            expected_param_types,
            debug=debug,
            priority=-1
        )
    
    def test(self, time, negated=False, tol=None):
        ## TODO INSERT THESIS DECIDED LOGIC HERE
        is_lorem_ipsum = self.thesis.response.responses[time] == 'Lorem ipsum'
        ## TODO END
        if negated:
            return not is_lorem_ipsum
        return is_lorem_ipsum

class ParagraphExplainsThesis(ExprPredicate):
    def __init__(self, name, params, expected_param_types, env=None, sess=None, debug=False):
        (self.paragraph, self.thesis) = params
        attr_inds = OrderedDict(
            [(self.paragraph, [("value", np.array([0], dtype=np.int_))]),
             (self.thesis, [("value", np.array([0], dtype=np.int_))])]
        )
        A = np.zeros((1,2))
        b = np.zeros((1,1))
        dummy_expr = AffExpr(A, b)
        val = np.zeros((1, 1)) # output of fcn should be zero
        e = EqExpr(dummy_expr, val)
        super(ParagraphExplainsThesis, self).__init__(
            name,
            e,
            attr_inds,
            params,
            expected_param_types,
            debug=debug,
            priority=-1
        )
    
    def test(self, time, negated=False, tol=None):
        ## TODO INSERT PARAGRAPH EXPLAINS THESIS LOGIC HERE
        response = 'Lorem ipsum dolor sit amet, consectetur adipiscing elit, sed do eiusmod tempor incididunt ut labore et dolore magna aliqua. Ut enim ad minim veniam, quis nostrud exercitation ullamco laboris nisi ut aliquip ex ea commodo consequat. Duis aute irure dolor in reprehenderit in voluptate velit esse cillum dolore eu fugiat nulla pariatur. Excepteur sint occaecat cupidatat non proident, sunt in culpa qui officia deserunt mollit anim id est laborum.'
        lorem_ipsum_agree = self.paragraph.response.responses[time] == response and self.thesis.response.responses[time] == 'Lorem ipsum'
        ## TODO END
        if negated:
            return not lorem_ipsum_agree
        return lorem_ipsum_agree