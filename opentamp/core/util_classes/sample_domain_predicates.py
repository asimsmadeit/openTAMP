from opentamp.core.internal_repr.predicate import Predicate
from opentamp.core.internal_repr.plan import Plan
from opentamp.core.util_classes.common_predicates import ExprPredicate
from opentamp.core.util_classes.namo_predicates import NEAR_TOL

from sco_py.expr import Expr, AffExpr, EqExpr, LEqExpr
from opentamp.core.util_classes.prob_expr import LEqEpsExpr

from collections import OrderedDict
import numpy as np
import os
import pybullet as P
import sys
import time
import traceback
import torch

dmove = 2.0

class IsMP(ExprPredicate):

   # IsMP Robot

   def __init__(self, name, params, expected_param_types, env=None, sess=None, debug=False, dmove=dmove):
       self.r, = params
       ## constraints  |x_t - x_{t+1}| < dmove
       ## ==> x_t - x_{t+1} < dmove, -x_t + x_{t+a} < dmove
       attr_inds = OrderedDict([(self.r, [("pose", np.array([0, 1], dtype=np.int_))])])
       A = np.array([[1, 0, -1, 0],
                     [0, 1, 0, -1],
                     [-1, 0, 1, 0],
                     [0, -1, 0, 1]])
       b = np.zeros((4, 1))
       e = LEqExpr(AffExpr(A, b), np.ones((4, 1)) * dmove)
       super(IsMP, self).__init__(name, e, attr_inds, params, expected_param_types, active_range=(0,1), priority=-2, tol=1e-2)


# Minimum distance between robot pose and obstacle center for nav_2d obstacle avoidance.
NAV_OBSTACLE_CLEARANCE = 0.5
NAV_OBSTACLE_CLEARANCE_SQ = NAV_OBSTACLE_CLEARANCE ** 2


class RobotClearOfObstacle(ExprPredicate):
    """Robot base stays at least NAV_OBSTACLE_CLEARANCE from obstacle center (squared-distance constraint)."""

    def __init__(self, name, params, expected_param_types, env=None, sess=None, debug=False):
        self.robot, self.obs = params
        attr_inds = OrderedDict(
            [
                (self.robot, [("pose", np.array([0, 1], dtype=np.int_))]),
                (self.obs, [("value", np.array([0, 1], dtype=np.int_))]),
            ]
        )
        col_expr = Expr(self.f, grad=self.grad_f)
        val = -np.ones((1, 1)) * NAV_OBSTACLE_CLEARANCE_SQ
        e = LEqExpr(col_expr, val)
        super(RobotClearOfObstacle, self).__init__(
            name,
            e,
            attr_inds,
            params,
            expected_param_types,
            active_range=(0, 0),
            priority=-1,
            tol=1e-2,
        )

    @staticmethod
    def f_calc(x):
        diff_vec = x[:2] - x[2:]
        return -np.sum(diff_vec * diff_vec)

    @staticmethod
    def grad_f_calc(x):
        diff = x[:2] - x[2:]
        return np.array([2 * diff[0], 2 * diff[1], -2 * diff[0], -2 * diff[1]]).reshape(1, -1)

    def f(self, x):
        return RobotClearOfObstacle.f_calc(x)

    def grad_f(self, x):
        return RobotClearOfObstacle.grad_f_calc(x)


class RobotAtCertainColorLoc(ExprPredicate):
    """Robot is at the target color location stored in the target's current value."""

    def __init__(self, name, params, expected_param_types, env=None, sess=None, debug=False):
        (self.robot, self.target) = params
        attr_inds = OrderedDict(
            [
                (self.robot, [("pose", np.array([0, 1], dtype=np.int_))]),
                (self.target, [("color_loc", np.array([0, 1], dtype=np.int_))]),
            ]
        )
        A = np.array([[1.0, 0.0, -1.0, 0.0], [0.0, 1.0, 0.0, -1.0]])
        b = np.zeros((2, 1))
        e = EqExpr(AffExpr(A, b), np.zeros((2, 1)))
        super(RobotAtCertainColorLoc, self).__init__(
            name,
            e,
            attr_inds,
            params,
            expected_param_types,
            debug=debug,
            priority=-1,
        )


class TargetColorLocInRoom(ExprPredicate):
    """Symbolic room membership for the target's current color-location value."""

    def __init__(self, name, params, expected_param_types, env=None, sess=None, debug=False):
        (self.target, self.room) = params
        attr_inds = OrderedDict(
            [
                (self.target, [("color_loc", np.array([0, 1], dtype=np.int_))]),
                (
                    self.room,
                    [
                        ("low_bound", np.array([0, 1], dtype=np.int_)),
                        ("high_bound", np.array([0, 1], dtype=np.int_)),
                    ],
                ),
            ]
        )
        A = np.zeros((4, 6))
        b = np.zeros((4, 1))
        e = LEqExpr(AffExpr(A, b), np.zeros((4, 1)))
        super(TargetColorLocInRoom, self).__init__(
            name,
            e,
            attr_inds,
            params,
            expected_param_types,
            debug=debug,
            priority=-1,
        )




class RobotAtMidpoint(ExprPredicate):
    def __init__(self, name, params, expected_param_types, env=None, sess=None, debug=False):
        (self.robot, self.midpoint) = params
        attr_inds = OrderedDict(
            [(self.robot, [("pose", np.array([0, 1], dtype=np.int_))]),
             (self.midpoint, [("value", np.array([0, 1], dtype=np.int_))])]
        )
        A = np.array([[1, 0, -1, 0],
                      [0, 1, 0, -1]])
        b = np.zeros((2, 1))
        e = EqExpr(AffExpr(A, b), np.zeros((2, 1)))
        super(RobotAtMidpoint, self).__init__(name, e, attr_inds, params, expected_param_types, debug=debug, priority=-1)

class RobotAtTarget(ExprPredicate):
    def __init__(self, name, params, expected_param_types, env=None, sess=None, debug=False):
        # NOTE: Below line is for debugging purposes only, should be commented out
        # and line below should be commented in
        # self._debug = True
        # self._debug = debug

        # if self._debug:
        #     self._env.SetViewer("qtcoin")
        # self._env = env
        (self.robot, self.location) = params
        attr_inds = OrderedDict(
            [(self.robot, [("pose", np.array([0, 1], dtype=np.int_))]),
            (self.location, [("value", np.array([0, 1], dtype=np.int_))])]
        )
        # self._param_to_body = {
        #     self.rp: self.lazy_spawn_or_body(self.rp, self.rp.name, self.rp.geom),
        #     self.targ: self.lazy_spawn_or_body(
        #         self.targ, self.targ.name, self.targ.geom
        #     ),
        # }

        # INCONTACT_COEFF = 1e1
        A = np.array([[1., 0., -1., 0.], [0., 1., 0., -1.]])
        b = np.zeros((2,1))
        dummy_expr = AffExpr(A, b)
        val = np.zeros((2, 1)) # output of fcn should be zero
        # val = np.zeros((1, 1))
        e = EqExpr(dummy_expr, val)
        super(RobotAtTarget, self).__init__(
            name,
            e,
            attr_inds,
            params,
            expected_param_types,
            debug=debug,
            priority=-1
        )


class RobotAtCertainTarget(ExprPredicate):
    """Robot is near the 0th particle in the belief. Uses test() to enforce; refinement uses same attr_inds as RobotAtTarget."""
    def __init__(self, name, params, expected_param_types, env=None, sess=None, debug=False):
        (self.robot, self.location) = params
        attr_inds = OrderedDict(
            [(self.robot, [("pose", np.array([0, 1], dtype=np.int_))]),
            (self.location, [("color_loc", np.array([0, 1], dtype=np.int_))])]
        )
        A = np.array([[1., 0., -1., 0.], [0., 1., 0., -1.]])
        b = np.zeros((2, 1))
        dummy_expr = AffExpr(A, b)
        val = np.zeros((2, 1))
        e = EqExpr(dummy_expr, val)
        super(RobotAtCertainTarget, self).__init__(
            name,
            e,
            attr_inds,
            params,
            expected_param_types,
            debug=debug,
            priority=-1
        )

    def test(self, time, negated=False, tol=None):
        """Check if robot is near the 0th particle in the belief."""
        if self.env is None or not hasattr(self.env, "belief"):
            result = False
        else:
            belief = np.asarray(self.env.belief, dtype=np.float64)
            if belief is None or len(belief) == 0:
                result = False
            else:
                rob_pos = self.robot.pose[:, time].flatten()
                targ_pos = belief[0, 2:].flatten()
                dist = np.linalg.norm(rob_pos - targ_pos)
                result = dist <= NEAR_TOL
        if negated:
            return not result
        return result


class GuessActZero(ExprPredicate):
    """Keep the one-dimensional visible-goal commit signal at 0."""

    def __init__(self, name, params, expected_param_types, env=None, sess=None, debug=False):
        (self.robot,) = params
        attr_inds = OrderedDict(
            [(self.robot, [("guess_act", np.array([0], dtype=np.int_))])]
        )
        e = EqExpr(AffExpr(np.array([[1.0]]), np.zeros((1, 1))), np.zeros((1, 1)))
        super(GuessActZero, self).__init__(
            name,
            e,
            attr_inds,
            params,
            expected_param_types,
            debug=debug,
            priority=-1,
        )


class GuessActOne(ExprPredicate):
    """Set the one-dimensional visible-goal commit signal to 1."""

    def __init__(self, name, params, expected_param_types, env=None, sess=None, debug=False):
        (self.robot,) = params
        attr_inds = OrderedDict(
            [(self.robot, [("guess_act", np.array([0], dtype=np.int_))])]
        )
        e = EqExpr(AffExpr(np.array([[1.0]]), np.zeros((1, 1))), np.ones((1, 1)))
        super(GuessActOne, self).__init__(
            name,
            e,
            attr_inds,
            params,
            expected_param_types,
            debug=debug,
            priority=-1,
        )


class IsStationary(ExprPredicate):
    def __init__(self, name, params, expected_param_types, env=None, sess=None, debug=False):
        (self.robot,) = params
        attr_inds = OrderedDict([(self.robot, [("pose", np.array([0, 1], dtype=np.int_))])])
        
        # Check if robot's pose is [0., 0.]
        A = np.array([[1., 0.], [0., 1.]])
        b = np.zeros((2, 1))
        dummy_expr = AffExpr(A, b)
        val = np.zeros((2, 1))  # pose should be zero
        e = EqExpr(dummy_expr, val)
        
        super(IsStationary, self).__init__(
            name,
            e,
            attr_inds,
            params,
            expected_param_types,
            debug=debug,
            priority=-1
        )


class ParagraphExplainsThesis(ExprPredicate):
    def __init__(self, name, params, expected_param_types, env=None, sess=None, debug=False):
        (self.robot, ) = params
        attr_inds = OrderedDict(
            [(self.robot, [("pose", np.array([0], dtype=np.int_))])]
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
            priority=4
        )
    
    def test(self, time, negated=False, tol=None):
        ## TODO INSERT PARAGRAPH EXPLAINS THESIS LOGIC HERE
        response = 'Hello!'
        curr_response = self.env.state[self.robot.name][-1]
        hello_agree = curr_response == response
        if negated:
            return not hello_agree
        return hello_agree
    
class RobotAtVantage(ExprPredicate):
    """Robot exactly at vantage point (used for arrival at other-room vantage)."""

    def __init__(self, name, params, expected_param_types, env=None, sess=None, debug=False):
        (self.robot, self.vantage) = params
        attr_inds = OrderedDict(
            [(self.robot, [("pose", np.array([0, 1], dtype=np.int_))]),
            (self.vantage, [("value", np.array([0, 1], dtype=np.int_))])]
        )
        A = np.array([[1., 0., -1., 0.], [0., 1., 0., -1.]])
        b = np.zeros((2,1))
        dummy_expr = AffExpr(A, b)
        val = np.zeros((2, 1))
        e = EqExpr(dummy_expr, val)
        super(RobotAtVantage, self).__init__(
            name,
            e,
            attr_inds,
            params,
            expected_param_types,
            debug=debug,
            priority=-1
        )


class RobotAtVantagePermissive(ExprPredicate):
    """Robot within box (0.3 per coordinate) of door vantage on current-room side.
    Used when approaching the door from current room; other-room vantage stays strict."""
    DOOR_VANTAGE_BOX_HALF = 0.3  # within 0.3 in each coordinate of the door vantage

    def __init__(self, name, params, expected_param_types, env=None, sess=None, debug=False):
        (self.robot, self.vantage) = params
        attr_inds = OrderedDict(
            [(self.robot, [("pose", np.array([0, 1], dtype=np.int_))]),
            (self.vantage, [("value", np.array([0, 1], dtype=np.int_))])]
        )
        a = self.DOOR_VANTAGE_BOX_HALF
        A = np.array([[1, 0, -1, 0], [-1, 0, 1, 0], [0, 1, 0, -1], [0, -1, 0, 1]])
        b = np.zeros((4, 1))
        dummy_expr = AffExpr(A, b)
        val = np.ones((4, 1)) * a
        e = LEqExpr(dummy_expr, val)
        super(RobotAtVantagePermissive, self).__init__(
            name,
            e,
            attr_inds,
            params,
            expected_param_types,
            debug=debug,
            priority=-1
        )


class RobotAtVantageApprox(ExprPredicate):
    """Robot within L_infinity ball of radius APPROX_RADIUS around vantage (nav_2d doorway arrival)."""

    APPROX_RADIUS = 0.5

    def __init__(self, name, params, expected_param_types, env=None, sess=None, debug=False):
        (self.robot, self.vantage) = params
        attr_inds = OrderedDict(
            [
                (self.robot, [("pose", np.array([0, 1], dtype=np.int_))]),
                (self.vantage, [("value", np.array([0, 1], dtype=np.int_))]),
            ]
        )
        a = self.APPROX_RADIUS
        A = np.array([[1, 0, -1, 0], [-1, 0, 1, 0], [0, 1, 0, -1], [0, -1, 0, 1]])
        b = np.zeros((4, 1))
        dummy_expr = AffExpr(A, b)
        val = np.ones((4, 1)) * a
        e = LEqExpr(dummy_expr, val)
        super(RobotAtVantageApprox, self).__init__(
            name,
            e,
            attr_inds,
            params,
            expected_param_types,
            debug=debug,
            priority=-1,
        )


class DoorIsBlocked(Predicate):
    """Symbolic: door is blocked (e.g. failed room-change). env/pln_ctx holds _doors_blocked: set of door names."""

    def __init__(self, name, params, expected_param_types, env=None, active_range=(0, 0), priority=10):
        (self.door,) = params
        super(DoorIsBlocked, self).__init__(
            name, params, expected_param_types, env=env, active_range=active_range, priority=priority
        )

    def test(self, time, negated=False, tol=None):
        if not self.is_concrete():
            return False
        blocked = set()
        if self.env is not None:
            blocked = getattr(self.env, "_doors_blocked", set())
        is_b = self.door.name in blocked
        if negated:
            return not is_b
        return is_b


class RobotNearVantage(ExprPredicate):
    """Robot near a vantage along the door axis (see 3-arg form) or tiny box (2-arg legacy)."""

    AXIS_TOL = 1e-6
    ALONG_HALF = 0.5  # meters along the door axis from the reference vantage

    def __init__(self, name, params, expected_param_types, env=None, sess=None, debug=False):
        if len(params) == 2:
            (self.robot, self.vantage) = params
            self.v_ref = self.vantage
            self.v_other = None
            attr_inds = OrderedDict(
                [(self.robot, [("pose", np.array([0, 1], dtype=np.int_))]),
                 (self.vantage, [("value", np.array([0, 1], dtype=np.int_))])]
            )
            a = 0.01
            A = np.array([[1, 0, -1, 0], [-1, 0, 1, 0], [0, 1, 0, -1], [0, -1, 0, 1]])
            b = np.array([[a], [a], [a], [a]])
            dummy_expr = AffExpr(A, b)
            val = np.ones((4, 1)) * a
            e = LEqExpr(dummy_expr, val)
            super(RobotNearVantage, self).__init__(
                name,
                e,
                attr_inds,
                params,
                expected_param_types,
                debug=debug,
                priority=-1
            )
            return

        (self.robot, self.v_ref, self.v_other) = params
        self.vantage = self.v_ref
        attr_inds = OrderedDict(
            [(self.robot, [("pose", np.array([0, 1], dtype=np.int_))]),
             (self.v_ref, [("value", np.array([0, 1], dtype=np.int_))])]
        )

        def _vp2(p):
            v = np.asarray(getattr(p, "value"), dtype=float).reshape(-1)[:2]
            return v

        va = _vp2(self.v_ref)
        vb = _vp2(self.v_other)
        # Door vantages from nav_2d are axis-aligned: same x (vertical axis in x) or same y (horizontal).
        if abs(va[0] - vb[0]) < self.AXIS_TOL:
            # Vertical line through vantages: fixed x, bound |y - vantage_y| along axis.
            A = np.array(
                [
                    [1, 0, -1, 0],
                    [-1, 0, 1, 0],
                    [0, 1, 0, -1],
                    [0, -1, 0, 1],
                ]
            )
            b = np.zeros((4, 1))
            val = np.array([[0.0], [0.0], [self.ALONG_HALF], [self.ALONG_HALF]])
        elif abs(va[1] - vb[1]) < self.AXIS_TOL:
            # Horizontal line: fixed y, bound |x - vantage_x| along axis.
            A = np.array(
                [
                    [0, 1, 0, -1],
                    [0, -1, 0, 1],
                    [1, 0, -1, 0],
                    [-1, 0, 1, 0],
                ]
            )
            b = np.zeros((4, 1))
            val = np.array([[0.0], [0.0], [self.ALONG_HALF], [self.ALONG_HALF]])
        else:
            # Fallback: L_inf box of half-width ALONG_HALF around reference vantage.
            A = np.array([[1, 0, -1, 0], [-1, 0, 1, 0], [0, 1, 0, -1], [0, -1, 0, 1]])
            b = np.zeros((4, 1))
            val = np.ones((4, 1)) * self.ALONG_HALF

        dummy_expr = AffExpr(A, b)
        e = LEqExpr(dummy_expr, val)
        super(RobotNearVantage, self).__init__(
            name,
            e,
            attr_inds,
            params,
            expected_param_types,
            debug=debug,
            priority=-1
        )

# class CertainTargPosition(ExprPredicate):
#     def __init__(self, name, params, expected_param_types, env=None, sess=None, debug=False):
#         (self.robot, ) = params
#         attr_inds = OrderedDict(
#             [(self.robot, [("pose", np.array([0, 1], dtype=np.int_))])]
#         )
#         A = np.zeros((1,2))
#         b = np.zeros((1,1))
#         dummy_expr = AffExpr(A, b)
#         val = np.zeros((1, 1)) # output of fcn should be zero
#         e = EqExpr(dummy_expr, val)
#         super(CertainTargPosition, self).__init__(
#             name,
#             e,
#             attr_inds,
#             params,
#             expected_param_types,
#             debug=debug,
#             priority=3
#         )
    
#     def test(self, time, negated=False, tol=None):
#         # Compute the mean of the robot belief
#         rob_belief = self.env.belief_dict[self.robot.name]

#         # Subsample 100 particles for density computation
#         sample_size = min(100, len(rob_belief))
#         sample_indices = np.random.choice(len(rob_belief), size=sample_size, replace=False)
#         rob_belief_sample = rob_belief[sample_indices]
        
#         # Find the highest density point within ball of radius 0.5 
#         highest_density = 0
#         highest_density_position = np.mean(rob_belief, axis=0)  # fallback to mean
        
#         for particle in rob_belief_sample:
#             # Count particles within radius 0.5 of this particle
#             distances = np.linalg.norm(rob_belief - particle, axis=1)
#             density = np.sum(distances <= 0.5)
            
#             if density > highest_density:
#                 highest_density = density
#                 highest_density_position = particle

#         # Calculate the absolute deviation from the highest density position for each particle
#         deviations = np.abs(rob_belief - highest_density_position)
        
#         # Count particles that deviate by more than 0.1 in either coordinate
#         exceeds_threshold = np.logical_or(
#             deviations[:, 0] > 0.3,
#             deviations[:, 1] > 0.3
#         )
        
#         # Calculate the portion of particles that exceed the threshold
#         portion_deviating = np.sum(exceeds_threshold) / len(rob_belief)

#         # Return True if the belief is certain enough (low deviation)
#         return not negated if portion_deviating < 0.05 else negated

# class CertainTargInRooms(ExprPredicate):
#     def __init__(self, name, params, expected_param_types, env=None, sess=None, debug=False):
#         (self.robot, ) = params
#         attr_inds = OrderedDict(
#             [(self.robot, [("pose", np.array([0, 1], dtype=np.int_))])]
#         )
#         A = np.zeros((1,2))
#         b = np.zeros((1,1))
#         dummy_expr = AffExpr(A, b)
#         val = np.zeros((1, 1)) # output of fcn should be zero
#         e = EqExpr(dummy_expr, val)
#         super(CertainTargInRooms, self).__init__(
#             name,
#             e,
#             attr_inds,
#             params,
#             expected_param_types,
#             debug=debug,
#             priority=3
#         )
    
#     def test(self, time, negated=False, tol=None):
#         # Get the robot belief particles
#         rob_belief = self.env.belief_dict[self.robot.name]
        
#         # Count particles where both x and y coordinates are above 0.0
#         particles_above_zero = np.sum((rob_belief[:, 0] >= 0.0) & (rob_belief[:, 1] >= 0.0))
        
#         # Calculate the portion of particles above 0.0
#         portion_above_zero = particles_above_zero / len(rob_belief)

#         # Return True if 95% or more particles are above 0.0
#         return not negated if portion_above_zero >= 0.95 else negated

# class CertainTargNotInRooms(ExprPredicate):
#     def __init__(self, name, params, expected_param_types, env=None, sess=None, debug=False):
#         (self.robot, ) = params
#         attr_inds = OrderedDict(
#             [(self.robot, [("pose", np.array([0, 1], dtype=np.int_))])]
#         )
#         A = np.zeros((1,2))
#         b = np.zeros((1,1))
#         dummy_expr = AffExpr(A, b)
#         val = np.zeros((1, 1)) # output of fcn should be zero
#         e = EqExpr(dummy_expr, val)
#         super(CertainTargNotInRooms, self).__init__(
#             name,
#             e,
#             attr_inds,
#             params,
#             expected_param_types,
#             debug=debug,
#             priority=3
#         )
    
#     def test(self, time, negated=False, tol=None):
#         # Get the robot belief particles
#         rob_belief = self.env.belief_dict[self.robot.name]
        
#         # Count particles where both x and y coordinates are below 0.0
#         particles_below_zero = np.sum((rob_belief[:, 0] < 0.0) & (rob_belief[:, 1] < 0.0))
        
#         # Calculate the portion of particles below 0.0
#         portion_below_zero = particles_below_zero / len(rob_belief)

#         # Return True if 95% or more particles are below 0.0
#         return not negated if portion_below_zero >= 0.95 else negated


class RobotNearTarget(ExprPredicate):
    def __init__(self, name, params, expected_param_types, env=None, sess=None, debug=False):
        (self.robot, self.target) = params
        attr_inds = OrderedDict(
            [(self.robot, [("pose", np.array([0, 1], dtype=np.int_))]),
             (self.target, [("value", np.array([0, 1], dtype=np.int_))])]
        )
        A = np.array([[1, 0, -1, 0], [0, 1, 0, -1], [-1 , 0, 1, 0], [0, -1, 0, 1]])
        b = np.array([0.0, 0.0, 0.0, 0.0]).reshape(4,1)
        aff_expr = AffExpr(A, b)
        val = np.ones((4, 1)) * 0.05 # output of fcn should be zero
        e = LEqExpr(aff_expr, val)
        super(RobotNearTarget, self).__init__(
            name,
            e,
            attr_inds,
            params,
            expected_param_types,
            debug=debug,
            priority=-1
        )

class RobotInRoom(ExprPredicate):
    def __init__(self, name, params, expected_param_types, env=None, sess=None, debug=False):
        (self.robot, self.room) = params
        attr_inds = OrderedDict(
            [(self.robot, [("pose", np.array([0, 1], dtype=np.int_))]),
             (self.room, [("low_bound", np.array([0, 1], dtype=np.int_)), 
                          ("high_bound", np.array([0, 1], dtype=np.int_))])]
        )

        A = np.array([[-1, 0, 1, 0, 0, 0], [0, -1, 0, 1, 0, 0], [1, 0, 0, 0, -1, 0], [0, 1, 0, 0, 0, -1]])
        b = np.zeros((4, 1))
        dummy_expr = AffExpr(A, b)
        val = np.zeros((4, 1)) # output of fcn should be zero
        e = LEqExpr(dummy_expr, val)
        super(RobotInRoom, self).__init__(
            name,
            e,
            attr_inds,
            params,
            expected_param_types,
            debug=debug,
            priority=-1
        )

class VantageInRoom(ExprPredicate):
    def __init__(self, name, params, expected_param_types, env=None, sess=None, debug=False):
        (self.vantage, self.room) = params
        attr_inds = OrderedDict(
            [(self.vantage, [("value", np.array([0, 1], dtype=np.int_))]),
             (self.room, [("low_bound", np.array([0, 1], dtype=np.int_)), 
                          ("high_bound", np.array([0, 1], dtype=np.int_))])]
        )
        A = np.zeros((4, 6))
        b = np.zeros((4, 1))
        dummy_expr = AffExpr(A, b)
        val = np.zeros((4, 1)) # output of fcn should be zero
        e = LEqExpr(dummy_expr, val)
        super(VantageInRoom, self).__init__(
            name,
            e,
            attr_inds,
            params,
            expected_param_types,
            debug=debug,
            priority=-1
        )

class TargetInRoom(ExprPredicate):
    def __init__(self, name, params, expected_param_types, env=None, sess=None, debug=False):
        (self.target, self.room) = params
        attr_inds = OrderedDict(
            [(self.target, [("value", np.array([0, 1], dtype=np.int_))]),
             (self.room, [("low_bound", np.array([0, 1], dtype=np.int_)), 
                          ("high_bound", np.array([0, 1], dtype=np.int_))])]
        )

        A = np.zeros((4, 6))
        b = np.zeros((4, 1))
        dummy_expr = AffExpr(A, b)
        val = np.zeros((4, 1)) # output of fcn should be zero
        e = LEqExpr(dummy_expr, val)
        super(TargetInRoom, self).__init__(
            name,
            e,
            attr_inds,
            params,
            expected_param_types,
            debug=debug,
            priority=-1
        )

class AtCenterPosition(ExprPredicate):
    def __init__(self, name, params, expected_param_types, env=None, sess=None, debug=False):
        (self.robot, ) = params
        attr_inds = OrderedDict([(self.robot, [("pose", np.array([0, 1], dtype=np.int_))])])
        
        A = np.array([[1, 0], [0, 1], [-1, 0], [0, -1]])      
        b = np.zeros((4, 1))
        dummy_expr = AffExpr(A, b)
        val = np.array([[8.0], [4.75], [8.0], [-3.25]]) # output of fcn should be zero
        e = LEqExpr(dummy_expr, val)
        super(AtCenterPosition, self).__init__(
            name,
            e,
            attr_inds,
            params,
            expected_param_types,
            debug=debug,
            priority=-1
        )


class RobotInDoorway(ExprPredicate):
    def __init__(self, name, params, expected_param_types, env=None, sess=None, debug=False):
        (self.robot, self.door) = params
        print("DOOR", self.door)
        attr_inds = OrderedDict(
            [(self.robot, [("pose", np.array([0, 1], dtype=np.int_))]),
             (self.door, [("low_bound", np.array([0, 1], dtype=np.int_)),
                          ("high_bound", np.array([0, 1], dtype=np.int_))])]
        )
        A = np.array([[1, 0, 0,0,-1, 0], [0, 1, 0,0,0, -1], [-1, 0, 1, 0, 0,0], [0, -1, 0, 1, 0,0]])
        b = np.zeros((4, 1))
        dummy_expr = AffExpr(A, b)
        val = np.array([[0.0], [0.0], [0.0], [0.0]]) # output of fcn should be zero
        e = LEqExpr(dummy_expr, val)
        super(RobotInDoorway, self).__init__(
            name,
            e,
            attr_inds,
            params,
            expected_param_types,
            debug=debug,
            priority=-1
        )
    def test(self, time, negated=False, tol=1e-4):
        # 1. Resolve timestep (validation handles both single ints and ranges)
        t = time if isinstance(time, int) else time[1]
        
        # 2. Get the actual values from the parameters
        # Note: .pose is usually (2, T) and bounds are (2, 1)
        rob_x, rob_y = self.robot.pose[:, t]
        
        # Extract door bounds (low_bound and high_bound are arrays)
        # Format is typically [[x_min], [y_min]]
        min_x = self.door.low_bound[0, 0]
        max_x = self.door.high_bound[0, 0]
        min_y = self.door.low_bound[1, 0]
        max_y = self.door.high_bound[1, 0]

        # 3. Check logic manually
        # Expand bounds slightly by 'tol' to match solver tolerance
        in_x = (min_x - tol) <= rob_x <= (max_x + tol)
        in_y = (min_y - tol) <= rob_y <= (max_y + tol)
        is_inside = in_x and in_y

        # 4. DEBUG PRINT: Only print on failure to avoid log clutter
        if not is_inside and not negated:
            print(f"\n[DEBUG] RobotInDoorway FAILURE at t={t}")
            print(f"  Target Door Name: '{self.door.name}'")
            print(f"  Door X Bounds:    [{min_x:.4f}, {max_x:.4f}]")
            print(f"  Door Y Bounds:    [{min_y:.4f}, {max_y:.4f}]")
            print(f"  Robot Position:   ({rob_x:.4f}, {rob_y:.4f})")
            print(f"  Delta X: {max(min_x - rob_x, rob_x - max_x, 0):.4f}")
            print(f"  Delta Y: {max(min_y - rob_y, rob_y - max_y, 0):.4f}")

        if negated:
            return not is_inside
        return is_inside

class AtRoomCenter(ExprPredicate):
    def __init__(self, name, params, expected_param_types, env=None, sess=None, debug=False):
        (self.robot, self.room) = params
        attr_inds = OrderedDict(
            [(self.robot, [("pose", np.array([0, 1], dtype=np.int_))]),
             (self.room, [("value", np.array([0, 1], dtype=np.int_))])]
        )
        A = np.array([[1, 0, -1, 0], [0, 1, 0, -1]])
        b = np.zeros((2, 1))
        dummy_expr = AffExpr(A, b)
        val = np.array([[0.0], [0.0]]) # output of fcn should be zero
        e = EqExpr(dummy_expr, val)
        super(AtRoomCenter, self).__init__(
            name,
            e,
            attr_inds,
            params,
            expected_param_types,
            debug=debug,
            priority=-1
        )

class DoorConnectsRooms(ExprPredicate):
    def __init__(self, name, params, expected_param_types, env=None, sess=None, debug=False):
        (self.door, self.room1, self.room2) = params
        attr_inds = OrderedDict(
            [(self.door, [("value", np.array([0, 1], dtype=np.int_))]),
             (self.room1, [("value", np.array([0, 1], dtype=np.int_))]),
             (self.room2, [("value", np.array([0, 1], dtype=np.int_))])]
        )
        A = np.zeros((1, 6))
        b = np.zeros((1, 1))
        dummy_expr = AffExpr(A, b)  
        val = np.zeros((1, 1)) # output of fcn should be zero
        e = EqExpr(dummy_expr, val)
        super(DoorConnectsRooms, self).__init__(
            name,
            e,
            attr_inds,
            params,
            expected_param_types,
            debug=debug,
            priority=-1
        )


class CertainTargLoc(ExprPredicate):
    """Target location is certain: belief falls within a 0.25x0.25 grid.
    Uses dummy constraint so refinement never enforces it; test() checks plan_context.belief."""
    CERTAINTY_GRID_SIZE = 0.25

    def __init__(self, name, params, expected_param_types, env=None, sess=None, debug=False):
        (self.target,) = params
        attr_inds = OrderedDict(
            [(self.target, [("value", np.array([0, 1], dtype=np.int_))])]
        )
        A = np.zeros((1, 2))
        b = np.zeros((1, 1))
        dummy_expr = AffExpr(A, b)
        val = np.zeros((1, 1))
        e = EqExpr(dummy_expr, val)
        super(CertainTargLoc, self).__init__(
            name,
            e,
            attr_inds,
            params,
            expected_param_types,
            debug=debug,
            priority=-1
        )

    def test(self, time, negated=False, tol=None):
        """Check if plan_context's belief all falls within a 0.25x0.25 grid."""
        if self.env is None or not hasattr(self.env, "belief"):
            result = False
        else:
            belief = np.asarray(self.env.belief, dtype=np.float64)
            if belief is None or len(belief) == 0:
                result = False
            else:
                x_range = np.max(belief[:, 0]) - np.min(belief[:, 0])
                y_range = np.max(belief[:, 1]) - np.min(belief[:, 1])
                result = x_range <= self.CERTAINTY_GRID_SIZE and y_range <= self.CERTAINTY_GRID_SIZE
        if negated:
            return not result
        return result


class TargetColorKnown(ExprPredicate):
    """Target color is known once target observation has collapsed the belief."""
    CERTAINTY_GRID_SIZE = 0.25

    def __init__(self, name, params, expected_param_types, env=None, sess=None, debug=False):
        (self.target,) = params
        attr_inds = OrderedDict(
            [(self.target, [("color_loc", np.array([0, 1], dtype=np.int_))])]
        )
        A = np.zeros((1, 2))
        b = np.zeros((1, 1))
        e = EqExpr(AffExpr(A, b), np.zeros((1, 1)))
        super(TargetColorKnown, self).__init__(
            name,
            e,
            attr_inds,
            params,
            expected_param_types,
            debug=debug,
            priority=-1,
        )

    def test(self, time, negated=False, tol=None):
        if self.env is None or not hasattr(self.env, "belief"):
            result = False
        else:
            belief = np.asarray(self.env.belief, dtype=np.float64)
            if belief is None or len(belief) == 0:
                result = False
            else:
                x_range = np.max(belief[:, 0]) - np.min(belief[:, 0])
                y_range = np.max(belief[:, 1]) - np.min(belief[:, 1])
                result = x_range <= self.CERTAINTY_GRID_SIZE and y_range <= self.CERTAINTY_GRID_SIZE and np.linalg.norm(belief[:, 2:] - self.target.color_loc.flatten(), axis=1).mean() <= self.CERTAINTY_GRID_SIZE
        if negated:
            return not result
        return result


class PossibleTarg(ExprPredicate):
    """At least 1% of belief supports the target's location and color location."""
    SUPPORT_RADIUS = 0.5
    MIN_SUPPORT_FRAC = 0.01

    def __init__(self, name, params, expected_param_types, env=None, sess=None, debug=False):
        (self.target,) = params
        attr_inds = OrderedDict(
            [
                (
                    self.target,
                    [
                        ("value", np.array([0, 1], dtype=np.int_)),
                        ("color_loc", np.array([0, 1], dtype=np.int_)),
                    ],
                )
            ]
        )
        A = np.zeros((1, 4))
        b = np.zeros((1, 1))
        e = EqExpr(AffExpr(A, b), np.zeros((1, 1)))
        super(PossibleTarg, self).__init__(
            name,
            e,
            attr_inds,
            params,
            expected_param_types,
            debug=debug,
            priority=-1,
        )

    @staticmethod
    def _param_xy(param, attr, t):
        value = np.asarray(getattr(param, attr), dtype=np.float64)
        if value.ndim == 1:
            return value.flatten()[:2]
        col = min(int(t), value.shape[1] - 1)
        return value[:, col].flatten()[:2]

    @staticmethod
    def _belief_color_locs(env, belief):
        if belief.shape[1] >= 4:
            return belief[:, 2:4]
        if env is not None and hasattr(env, "belief_visible_loc_xy"):
            color_locs = np.asarray(env.belief_visible_loc_xy, dtype=np.float64)
            if color_locs.ndim == 2 and len(color_locs) == len(belief) and color_locs.shape[1] >= 2:
                return color_locs[:, :2]
        if belief.shape[1] >= 3 and env is not None and hasattr(env, "visible_locations"):
            visible_locations = getattr(env, "visible_locations")
            if visible_locations:
                locs = np.asarray(visible_locations, dtype=np.float64)
                if locs.ndim == 2 and len(locs) > 0 and locs.shape[1] >= 2:
                    idxs = np.rint(belief[:, 2]).astype(int) % len(locs)
                    return locs[idxs, :2]
        return None

    def test(self, time, negated=False, tol=None):
        t = time if isinstance(time, int) else time[1]
        if self.env is None or not hasattr(self.env, "belief"):
            result = False
        else:
            belief_raw = getattr(self.env, "belief", None)
            if belief_raw is None:
                result = False
            else:
                belief = np.asarray(belief_raw, dtype=np.float64)
                if belief.ndim == 1:
                    belief = belief.reshape(1, -1)
                if len(belief) == 0 or belief.shape[1] < 2:
                    result = False
                else:
                    target_xy = self._param_xy(self.target, "value", t)
                    target_color_xy = self._param_xy(self.target, "color_loc", t)
                    belief_color_xy = self._belief_color_locs(self.env, belief)
                    if belief_color_xy is None:
                        result = False
                    else:
                        loc_close = np.linalg.norm(belief[:, :2] - target_xy, axis=1) <= self.SUPPORT_RADIUS
                        color_close = np.linalg.norm(belief_color_xy - target_color_xy, axis=1) <= self.SUPPORT_RADIUS
                        support_frac = float(np.sum(loc_close & color_close)) / float(len(belief))
                        result = support_frac >= self.MIN_SUPPORT_FRAC
        if negated:
            return not result
        return result


class DoorConnectsVantages(ExprPredicate):
    """Logical predicate: (Door, VantagePoint, VantagePoint) - door connects these two vantages."""
    def __init__(self, name, params, expected_param_types, env=None, sess=None, debug=False):
        (self.door, self.vantage1, self.vantage2) = params
        attr_inds = OrderedDict(
            [(self.door, [("value", np.array([0, 1], dtype=np.int_))]),
             (self.vantage1, [("value", np.array([0, 1], dtype=np.int_))]),
             (self.vantage2, [("value", np.array([0, 1], dtype=np.int_))])]
        )
        A = np.zeros((1, 6))
        b = np.zeros((1, 1))
        dummy_expr = AffExpr(A, b)
        val = np.zeros((1, 1))
        e = EqExpr(dummy_expr, val)
        super(DoorConnectsVantages, self).__init__(
            name,
            e,
            attr_inds,
            params,
            expected_param_types,
            debug=debug,
            priority=-1
        )

class SuccessfulObserve(ExprPredicate):
    def __init__(self, name, params, expected_param_types, env=None, sess=None, debug=False):
        (self.target,) = params
        attr_inds = OrderedDict(
            [(self.target, [("value", np.array([0, 1], dtype=np.int_))])]
        )
        A = np.zeros((1, 2))
        b = np.zeros((1, 1))
        dummy_expr = AffExpr(A, b)
        val = np.zeros((1, 1))
        e = EqExpr(dummy_expr, val)
        super(SuccessfulObserve, self).__init__(
            name,
            e,
            attr_inds,
            params,
            expected_param_types,
            debug=debug,
            priority=-1
        )

    def test(self, time, negated=False, tol=None):
        return not negated

class CertainTargPosition(ExprPredicate):
    """
    UPDATED: Now handles 6D belief particles.
    Checks if belief is concentrated (certain) about target position.
    """
    def __init__(self, name, params, expected_param_types, env=None, sess=None, debug=False):
        (self.robot, ) = params
        attr_inds = OrderedDict(
            [(self.robot, [("pose", np.array([0, 1], dtype=np.int_))])]
        )
        A = np.zeros((1,2))
        b = np.zeros((1,1))
        dummy_expr = AffExpr(A, b)
        val = np.zeros((1, 1))
        e = EqExpr(dummy_expr, val)
        super(CertainTargPosition, self).__init__(
            name,
            e,
            attr_inds,
            params,
            expected_param_types,
            debug=debug,
            priority=3
        )
    
    def test(self, time, negated=False, tol=None):
        # Get belief particles (now 6D: [x, y, z, rotx, roty, rotz])
        rob_belief = self.env.belief_dict[self.robot.name]
        
        # Extract just position (x, z) for 2D floor-based certainty check
        # Columns: 0=x, 2=z (skip 1=y)
        rob_belief_xz = rob_belief[:, [0, 2]]  # Shape: (N, 2)

        # Subsample 100 particles for density computation
        sample_size = min(100, len(rob_belief_xz))
        sample_indices = np.random.choice(len(rob_belief_xz), size=sample_size, replace=False)
        rob_belief_sample = rob_belief_xz[sample_indices]
        
        # Find the highest density point within ball of radius 0.5 
        highest_density = 0
        highest_density_position = np.mean(rob_belief_xz, axis=0)  # fallback to mean
        
        for particle in rob_belief_sample:
            # Count particles within radius 0.5 of this particle
            distances = np.linalg.norm(rob_belief_xz - particle, axis=1)
            density = np.sum(distances <= 0.5)
            
            if density > highest_density:
                highest_density = density
                highest_density_position = particle

        # Calculate the absolute deviation from the highest density position for each particle
        deviations = np.abs(rob_belief_xz - highest_density_position)
        
        # Count particles that deviate by more than 0.3 in either coordinate
        exceeds_threshold = np.logical_or(
            deviations[:, 0] > 0.3,  # x deviation
            deviations[:, 1] > 0.3   # z deviation
        )
        
        # Calculate the portion of particles that exceed the threshold
        portion_deviating = np.sum(exceeds_threshold) / len(rob_belief_xz)

        # Return True if the belief is certain enough (low deviation)
        return not negated if portion_deviating < 0.05 else negated


class CertainTargInRooms(ExprPredicate):
    """
    UPDATED: Now handles 6D belief particles.
    Checks if target belief is concentrated in "rooms" region (x >= 0, z >= 0).
    """
    def __init__(self, name, params, expected_param_types, env=None, sess=None, debug=False):
        (self.robot, ) = params
        attr_inds = OrderedDict(
            [(self.robot, [("pose", np.array([0, 1], dtype=np.int_))])]
        )
        A = np.zeros((1,2))
        b = np.zeros((1,1))
        dummy_expr = AffExpr(A, b)
        val = np.zeros((1, 1))
        e = EqExpr(dummy_expr, val)
        super(CertainTargInRooms, self).__init__(
            name,
            e,
            attr_inds,
            params,
            expected_param_types,
            debug=debug,
            priority=3
        )
    
    def test(self, time, negated=False, tol=None):
        # Get belief particles (6D: [x, y, z, rotx, roty, rotz])
        rob_belief = self.env.belief_dict[self.robot.name]
        
        # Extract x and z positions (columns 0 and 2)
        # Note: Column 1 is y (height), which we skip
        x_positions = rob_belief[:, 0]  # x
        z_positions = rob_belief[:, 2]  # z (not column 1!)
        
        # Count particles where both x and z coordinates are above 0.0
        particles_above_zero = np.sum((x_positions >= 0.0) & (z_positions >= 0.0))
        
        # Calculate the portion of particles above 0.0
        portion_above_zero = particles_above_zero / len(rob_belief)

        # Return True if 95% or more particles are above 0.0
        return not negated if portion_above_zero >= 0.95 else negated


class CertainTargNotInRooms(ExprPredicate):
    """
    UPDATED: Now handles 6D belief particles.
    Checks if target belief is concentrated outside "rooms" region (x < 0, z < 0).
    """
    def __init__(self, name, params, expected_param_types, env=None, sess=None, debug=False):
        (self.robot, ) = params
        attr_inds = OrderedDict(
            [(self.robot, [("pose", np.array([0, 1], dtype=np.int_))])]
        )
        A = np.zeros((1,2))
        b = np.zeros((1,1))
        dummy_expr = AffExpr(A, b)
        val = np.zeros((1, 1))
        e = EqExpr(dummy_expr, val)
        super(CertainTargNotInRooms, self).__init__(
            name,
            e,
            attr_inds,
            params,
            expected_param_types,
            debug=debug,
            priority=3
        )
    
    def test(self, time, negated=False, tol=None):
        # Get belief particles (6D: [x, y, z, rotx, roty, rotz])
        rob_belief = self.env.belief_dict[self.robot.name]
        
        # Extract x and z positions (columns 0 and 2)
        x_positions = rob_belief[:, 0]  # x
        z_positions = rob_belief[:, 2]  # z
        
        # Count particles where both x and z coordinates are below 0.0
        particles_below_zero = np.sum((x_positions < 0.0) & (z_positions < 0.0))
        
        # Calculate the portion of particles below 0.0
        portion_below_zero = particles_below_zero / len(rob_belief)

        # Return True if 95% or more particles are below 0.0
        return not negated if portion_below_zero >= 0.95 else negated
    

# ... existing imports ...
# ... existing imports ...# ... imports ...
class CanInteract(ExprPredicate):
    """
    Tests if robot can interact with target using FULL 6D target pose.
    Now properly queries interactable poses with complete position + rotation.
    """
    def __init__(self, name, params, expected_param_types, env=None, sess=None, debug=False):
        (self.robot, self.target) = params
        attr_inds = OrderedDict(
            [(self.robot, [("pose", np.array([0, 1], dtype=np.int_))]),
             (self.target, [("value", np.array([0, 1, 2, 3, 4, 5], dtype=np.int_))])]  # Now 6D!
        )
        # Dummy constraint (0=0) since we use a manual test
        A = np.zeros((1, 8))  # 2 (robot) + 6 (target) = 8
        b = np.zeros((1, 1))
        e = EqExpr(AffExpr(A, b), np.zeros((1, 1)))
        super(CanInteract, self).__init__(
            name, e, attr_inds, params, expected_param_types, 
            debug=debug, priority=0
        )

    def test(self, time, negated=False, tol=1e-3):
        t = time if isinstance(time, int) else time[1]
        
        # [FIX 1] Use PLAN parameter for Robot
        rob_pos = self.robot.pose[:, t]
        
        # [FIX 2] Get FULL 6D target pose from plan parameter
        # Target.value is now [x, y, z, rotx, roty, rotz]
        target_6d = self.target.value[:, 0]  # Shape: (6,)
        
        target_x = target_6d[0]
        target_y = target_6d[1]
        target_z = target_6d[2]
        target_rotx = target_6d[3]
        target_roty = target_6d[4]
        target_rotz = target_6d[5]

        # [FIX 3] Attempt Truth Override from Controller (if available)
        # This ensures we use the most accurate physics state
        # controller = None
        # real_target_id = None
        
        # if hasattr(self.env, 'wrapper') and self.env.wrapper:
        #     controller = getattr(self.env.wrapper, 'controller', None)
        #     real_target_id = getattr(self.env.wrapper, 'real_target_id', None)
        # elif hasattr(self.env, 'controller'):
        #     controller = self.env.controller
        #     real_target_id = getattr(self.env, 'real_target_id', None)

        # if controller and real_target_id:
        #     for obj in controller.last_event.metadata['objects']:
        #         if obj['objectId'] == real_target_id:
        #             # Override with ground truth from physics engine
        #             target_x = float(obj['position']['x'])
        #             target_y = float(obj['position']['y'])
        #             target_z = float(obj['position']['z'])
        #             target_rotx = float(obj['rotation']['x'])
        #             target_roty = float(obj['rotation']['y'])
        #             target_rotz = float(obj['rotation']['z'])
        #             print(f"[CanInteract] Using ground truth 6D pose from controller")
        #             break
        
        # [FIX 4] Query Valid Poses with FULL 6D pose (no more guessing!)
        if hasattr(self.env, 'get_interactable_poses_from_position'):
            valid_poses = self.env.get_interactable_poses_from_position(
                x=target_x, 
                y=target_y, 
                z=target_z,
                rotx=target_rotx,
                roty=target_roty,
                rotz=target_rotz
            )
            
            if not valid_poses:
                print(f"[CanInteract] ❌ FAIL: Probe returned 0 valid poses.")
                return negated
            
            # Check if robot position is close to any valid interaction pose
            is_valid = False
            for vp in valid_poses:
                # Distance squared check for efficiency (2D distance on floor)
                dist_sq = (vp['x'] - rob_pos[0])**2 + (vp['z'] - rob_pos[1])**2
                if dist_sq < 0.1:  # ~0.316m tolerance (sqrt(0.1))
                    is_valid = True
                    break
            
            if negated: 
                return not is_valid
            return is_valid
        
        print("[CanInteract] Error: env missing 'get_interactable_poses_from_position'")
        return negated


class Interacted(ExprPredicate):
    """
    Tests if target has been interacted with (picked up).
    No changes needed - this is state-based, not pose-based.
    """
    def __init__(self, name, params, expected_param_types, env=None, sess=None, debug=False):
        (self.target, ) = params
        attr_inds = OrderedDict([
            (self.target, [("value", np.array([0, 1, 2, 3, 4, 5], dtype=np.int_))])
        ])
        A = np.zeros((1, 6))
        b = np.zeros((1, 1))
        e = EqExpr(AffExpr(A, b), np.zeros((1, 1)))
        super(Interacted, self).__init__(
            name, e, attr_inds, params, expected_param_types, 
            debug=debug, priority=1
        )

    def test(self, time, negated=False, tol=None):
        # Ask the Wrapper for ground truth
        if hasattr(self.env, 'wrapper') and self.env.wrapper:
            if hasattr(self.env.wrapper, 'is_holding_real_target'):
                is_holding = self.env.wrapper.is_holding_real_target()
                
                if negated: 
                    return not is_holding
                return is_holding
        
        # Fallback: Check controller inventory
        controller = None
        if hasattr(self.env, 'controller'): 
            controller = self.env.controller
        
        is_holding = False
        if controller and controller.last_event:
            try:
                inv = controller.last_event.metadata.get('inventoryObjects', [])
                is_holding = len(inv) > 0
            except: 
                pass
            
        if negated: 
            return not is_holding
        return is_holding