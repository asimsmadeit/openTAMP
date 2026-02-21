import numpy as np
from opentamp.minimal_tamp.common_utils import gather_failure_state_at_anum
IS_OPEN_WORLD = True

def logic_pop_belief_domain(plan, env, a_num):
    action = plan.actions[a_num]
    robot_param = action.params[action.params.index('rob')]
    robot_x, robot_y = robot_param.pose[0, action.active_timesteps[0]], robot_param.pose[1, action.active_timesteps[0]]
    if robot_x < 8 and robot_y < 8:
        current_room = 1
    elif robot_x >= 8 and robot_y < 8:
        current_room = 2
    elif robot_x >= 8 and robot_y >= 8:
        current_room = 3
    else:  # robot_x < 8 and robot_y >= 8
        current_room = 4
    # logic to add failure information in current action --> can customize this
    fail_info = gather_failure_state_at_anum(plan, a_num)
    if IS_OPEN_WORLD:
        # Compute portion of beliefs within 0.3 of [-10, -10]
        unknown_beliefs = np.sum(np.linalg.norm(env.belief_dict['rob'] - np.array([-10., -10.]), axis=1) < 0.3)
        unknown_portion = unknown_beliefs / len(env.belief_dict['rob'])

        if unknown_portion > 0.95:
            fail_info.extend(update_target_room_if_different(plan, env, current_room))
        elif not should_propose_same_room(current_room, env.belief_dict['rob']):
            fail_info.extend(gen_additional_failure_preds(plan, a_num, env, current_room))
        
    elif not should_propose_same_room(current_room, env.belief_dict['rob']):
        fail_info.extend(gen_additional_failure_preds(plan, a_num, env, current_room))

    return fail_info


def should_propose_same_room(curr_room, beliefs):
    if curr_room == 1:
        # Check if 10% of belief samples are in room 1 (x < 8 and y < 8)
        samples_in_room1 = np.sum((beliefs[:, 0] < 8) & (beliefs[:, 1] < 8) & (beliefs[:, 0] >= -9.0) & (beliefs[:, 1] >= -9.0))
        return (samples_in_room1 / len(beliefs)) >= 0.05
    elif curr_room == 2:
        # Check if 10% of belief samples are in room 2 (x >= 8 and y < 8)
        samples_in_room2 = np.sum((beliefs[:, 0] >= 8) & (beliefs[:, 1] < 8))
        return (samples_in_room2 / len(beliefs)) >= 0.05
    elif curr_room == 3:
        # Check if 10% of belief samples are in room 3 (x >= 8 and y >= 8)
        samples_in_room3 = np.sum((beliefs[:, 0] >= 8) & (beliefs[:, 1] >= 8))
        return (samples_in_room3 / len(beliefs)) >= 0.05
    else:  # curr_room == 4
        # Check if 10% of belief samples are in room 4 (x < 8 and y >= 8)
        samples_in_room4 = np.sum((beliefs[:, 0] < 8) & (beliefs[:, 1] >= 8))
        return (samples_in_room4 / len(beliefs)) >= 0.05
    
def gen_additional_failure_preds(plan, act_num, env, current_room_num):
    # Set current room parameter
    current_room_param = plan.params[f'room{current_room_num}']
    
    # Find the room with more than 10% of particles whose center is closest to robot
    total_particles = len(env.belief_dict['rob'])
    min_particles = total_particles * 0.1
    robot_pos = env.state[:2]  # Current robot position
    
    # Check each of the 3 other rooms
    room_candidates = []
    room_centers = [np.array([4.0, 4.0]), np.array([12.0, 4.0]), np.array([12.0, 12.0]), np.array([4.0, 12.0])]
    for room_id in [1, 2, 3, 4]:
        if room_id == current_room_num:
            continue
        
        if room_id == 1:
            room_mask = (env.belief_dict['rob'][:, 0] < 8) & (env.belief_dict['rob'][:, 1] < 8) & (env.belief_dict['rob'][:, 0] >= -9.0) & (env.belief_dict['rob'][:, 1] >= -9.0)
        elif room_id == 2:
            room_mask = (env.belief_dict['rob'][:, 0] >= 8) & (env.belief_dict['rob'][:, 1] < 8)
        elif room_id == 3:
            room_mask = (env.belief_dict['rob'][:, 0] >= 8) & (env.belief_dict['rob'][:, 1] >= 8)
        else:  # room_id == 4
            room_mask = (env.belief_dict['rob'][:, 0] < 8) & (env.belief_dict['rob'][:, 1] >= 8)
        
        room_particles_candidate = env.belief_dict['rob'][room_mask]
        
        if len(room_particles_candidate) >= min_particles:
            room_center = room_centers[room_id - 1]
            distance_to_robot = np.linalg.norm(room_center - robot_pos)
            room_candidates.append((distance_to_robot, room_id))
    
    # Select the room with center closest to robot
    if room_candidates:
        room_candidates.sort(key=lambda x: x[0])
        other_room_id = room_candidates[0][1]
        other_room_param = plan.params[f'room{other_room_id}']
    else:
        # Fallback: use room2 if current is room1, else room1
        fallback_room_id = 2 if current_room_num == 1 else 1
        other_room_param = plan.params[f'room{fallback_room_id}']

    vantage_pred = plan.domain.pred_schemas['VantageInRoom'].pred_class(
                name="vpred%d" % 0,
                params=[plan.params['vantage'], other_room_param],
                expected_param_types=plan.domain.pred_schemas[
                    'VantageInRoom'
                ].expected_params,
                env=env,
            )
        
    negated_vantage_pred = plan.domain.pred_schemas['VantageInRoom'].pred_class(
                name="nvpred%d" % 0,
                params=[plan.params['vantage'], current_room_param],
                expected_param_types=plan.domain.pred_schemas[
                    'VantageInRoom'
                ].expected_params,
                env=env,
            )

    room_pred = plan.domain.pred_schemas['TargetInRoom'].pred_class(
                name="rpred%d" % 0,
                params=[plan.params['ml_targ'],other_room_param],
                expected_param_types=plan.domain.pred_schemas[
                    'TargetInRoom'
                ].expected_params,
                env=env,
            )

    negated_room_pred = plan.domain.pred_schemas['TargetInRoom'].pred_class(
                name="nrpred%d" % 0,
                params=[plan.params['ml_targ'],current_room_param],
                expected_param_types=plan.domain.pred_schemas[
                    'TargetInRoom'
                ].expected_params,
                env=env,
            )

    preds = [vantage_pred, room_pred]
    negated_preds = [negated_vantage_pred, negated_room_pred]
    dict_preds = [{'pred': pred, 'hl_info': 'hl_info', 'active_timesteps': plan.actions[act_num].active_timesteps, 'negated': False} for pred in preds]
    dict_negated_preds = [{'pred': pred, 'hl_info': 'hl_info', 'active_timesteps': plan.actions[act_num].active_timesteps, 'negated': True} for pred in negated_preds]
    all_dict_preds = dict_preds + dict_negated_preds

    return all_dict_preds

def update_target_room_if_different(plan, env, current_room_num):
    # Determine which room the start position is in
    start_pos = plan.params['start'].value[:, 0]
    start_x, start_y = start_pos[0], start_pos[1]
    
    # Determine start room using same logic as current room determination
    if start_x < 8 and start_y < 8:
        start_room = 1
    elif start_x >= 8 and start_y < 8:
        start_room = 2
    elif start_x >= 8 and start_y >= 8:
        start_room = 3
    else:  # start_x < 8 and start_y >= 8
        start_room = 4

    # give predicates corresponding to the fact that (1) become certain that target is not at any spot
    
    certain_targ_pred = plan.domain.pred_schemas['CertainTargPosition'].pred_class(
                    name="ctpred%d" % 0,
                    params=[plan.params['rob']],
                    expected_param_types=plan.domain.pred_schemas[
                        'CertainTargPosition'
                    ].expected_params,
                    env=env,
                )

    certain_targ_not_in_rooms_pred = plan.domain.pred_schemas['CertainTargNotInRooms'].pred_class(
                    name="cntpred%d" % 0,
                    params=[plan.params['rob']],
                    expected_param_types=plan.domain.pred_schemas[
                        'CertainTargNotInRooms'
                    ].expected_params,
                    env=env,
                )

    preds = [certain_targ_pred, certain_targ_not_in_rooms_pred]
    negated_preds = []

    if current_room_num != start_room:
        start_room_param = plan.params[f'room{start_room}']
        current_room_param = plan.params[f'room{current_room_num}']

        room_pred = plan.domain.pred_schemas['TargetInRoom'].pred_class(
                    name="srpred%d" % 0,
                    params=[plan.params['ml_targ'], start_room_param],
                    expected_param_types=plan.domain.pred_schemas[
                        'TargetInRoom'
                    ].expected_params,
                    env=env,
                )

        negated_room_pred = plan.domain.pred_schemas['TargetInRoom'].pred_class(
                    name="nsrpred%d" % 0,
                    params=[plan.params['ml_targ'], current_room_param],
                    expected_param_types=plan.domain.pred_schemas[
                        'TargetInRoom'
                    ].expected_params,
                    env=env,
                )

        preds.extend([room_pred])
        negated_preds.extend([negated_room_pred])
    
    pred_timestep = plan.actions[-1].active_timesteps[0]
    dict_preds = [{'pred': pred, 'hl_info': 'hl_info', 'active_timesteps': [pred_timestep, pred_timestep+1], 'negated': False} for pred in preds]
    dict_negated_preds = [{'pred': pred, 'hl_info': 'hl_info', 'active_timesteps': [pred_timestep, pred_timestep+1], 'negated': True} for pred in negated_preds]
    all_dict_preds = dict_preds + dict_negated_preds

    return all_dict_preds