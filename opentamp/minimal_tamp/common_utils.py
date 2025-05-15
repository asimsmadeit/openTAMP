import random

def get_init_preds(plan):
    init_pred_list = plan.prob.init_state.preds
    init_preds = []

    for pred in init_pred_list:
        init_preds.append({'pred': pred, 'negated': False, 'active_timesteps': (0, 0), 'hl_info': 'hl_state'})
    
    return init_preds

def gather_failure_state_at_anum(plan, a_num):
    op = plan.actions[a_num]
    
    fail_info = get_init_preds(plan)
    for a in plan.actions[:a_num]:
        for pred in a.preds:
            if pred['hl_info'] == 'eff':
                fail_info.append(pred)

    failed_preds = op.get_failed_preds(priority=4)
    failed_pred_dicts = [{'pred': pred[1], 'negated': not pred[0], 'active_timesteps': (pred[2], pred[2]), 'hl_info': 'hl_state'} for pred in failed_preds]
    fail_info.extend(failed_pred_dicts)

    return fail_info

def gather_custom_fail_state_at_anum(plan, a_num, custom_fail_info):
    fail_info = get_init_preds(plan)
    for a in plan.actions[:a_num]:
        fail_info.extend(a.preds)

    fail_info.extend(custom_fail_info)

    return fail_info