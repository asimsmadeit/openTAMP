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

dmove = 1.0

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
    def __init__(self, name, params, expected_param_types, env=None, sess=None, debug=False):
        # NOTE: Below line is for debugging purposes only, should be commented out
        # and line below should be commented in
        # self._debug = True
        # self._debug = debug

        # if self._debug:
        #     self._env.SetViewer("qtcoin")
        # self._env = env
        (self.robot, self.vantage) = params
        attr_inds = OrderedDict(
            [(self.robot, [("pose", np.array([0, 1], dtype=np.int_))]),
            (self.vantage, [("value", np.array([0, 1], dtype=np.int_))])]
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
        super(RobotAtVantage, self).__init__(
            name,
            e,
            attr_inds,
            params,
            expected_param_types,
            debug=debug,
            priority=-1
        )


class RobotNearVantage(ExprPredicate):
    def __init__(self, name, params, expected_param_types, env=None, sess=None, debug=False):
        (self.robot, self.vantage) = params
        attr_inds = OrderedDict(
            [(self.robot, [("pose", np.array([0, 1], dtype=np.int_))]),
            (self.vantage, [("value", np.array([0, 1], dtype=np.int_))])]
        )
        
        # Create inequality constraints for a box around the vantage point
        # |robot_x - vantage_x| <= a and |robot_y - vantage_y| <= a
        # This translates to 4 constraints:
        # robot_x - vantage_x <= a
        # vantage_x - robot_x <= a  
        # robot_y - vantage_y <= a
        # vantage_y - robot_y <= a
        a = 0.01  # box half-width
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

class CertainTargPosition(ExprPredicate):
    def __init__(self, name, params, expected_param_types, env=None, sess=None, debug=False):
        (self.robot, ) = params
        attr_inds = OrderedDict(
            [(self.robot, [("pose", np.array([0, 1], dtype=np.int_))])]
        )
        A = np.zeros((1,2))
        b = np.zeros((1,1))
        dummy_expr = AffExpr(A, b)
        val = np.zeros((1, 1)) # output of fcn should be zero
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
        # Compute the mean of the robot belief
        rob_belief = self.env.belief_dict[self.robot.name]

        # Subsample 100 particles for density computation
        sample_size = min(100, len(rob_belief))
        sample_indices = np.random.choice(len(rob_belief), size=sample_size, replace=False)
        rob_belief_sample = rob_belief[sample_indices]
        
        # Find the highest density point within ball of radius 0.5 
        highest_density = 0
        highest_density_position = np.mean(rob_belief, axis=0)  # fallback to mean
        
        for particle in rob_belief_sample:
            # Count particles within radius 0.5 of this particle
            distances = np.linalg.norm(rob_belief - particle, axis=1)
            density = np.sum(distances <= 0.5)
            
            if density > highest_density:
                highest_density = density
                highest_density_position = particle

        # Calculate the absolute deviation from the highest density position for each particle
        deviations = np.abs(rob_belief - highest_density_position)
        
        # Count particles that deviate by more than 0.1 in either coordinate
        exceeds_threshold = np.logical_or(
            deviations[:, 0] > 0.3,
            deviations[:, 1] > 0.3
        )
        
        # Calculate the portion of particles that exceed the threshold
        portion_deviating = np.sum(exceeds_threshold) / len(rob_belief)

        # Return True if the belief is certain enough (low deviation)
        return not negated if portion_deviating < 0.05 else negated

class CertainTargInRooms(ExprPredicate):
    def __init__(self, name, params, expected_param_types, env=None, sess=None, debug=False):
        (self.robot, ) = params
        attr_inds = OrderedDict(
            [(self.robot, [("pose", np.array([0, 1], dtype=np.int_))])]
        )
        A = np.zeros((1,2))
        b = np.zeros((1,1))
        dummy_expr = AffExpr(A, b)
        val = np.zeros((1, 1)) # output of fcn should be zero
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
        # Get the robot belief particles
        rob_belief = self.env.belief_dict[self.robot.name]
        
        # Count particles where both x and y coordinates are above 0.0
        particles_above_zero = np.sum((rob_belief[:, 0] >= 0.0) & (rob_belief[:, 1] >= 0.0))
        
        # Calculate the portion of particles above 0.0
        portion_above_zero = particles_above_zero / len(rob_belief)

        # Return True if 95% or more particles are above 0.0
        return not negated if portion_above_zero >= 0.95 else negated

class CertainTargNotInRooms(ExprPredicate):
    def __init__(self, name, params, expected_param_types, env=None, sess=None, debug=False):
        (self.robot, ) = params
        attr_inds = OrderedDict(
            [(self.robot, [("pose", np.array([0, 1], dtype=np.int_))])]
        )
        A = np.zeros((1,2))
        b = np.zeros((1,1))
        dummy_expr = AffExpr(A, b)
        val = np.zeros((1, 1)) # output of fcn should be zero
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
        # Get the robot belief particles
        rob_belief = self.env.belief_dict[self.robot.name]
        
        # Count particles where both x and y coordinates are below 0.0
        particles_below_zero = np.sum((rob_belief[:, 0] < 0.0) & (rob_belief[:, 1] < 0.0))
        
        # Calculate the portion of particles below 0.0
        portion_below_zero = particles_below_zero / len(rob_belief)

        # Return True if 95% or more particles are below 0.0
        return not negated if portion_below_zero >= 0.95 else negated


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