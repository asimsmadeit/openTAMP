import random

def get_init_preds(plan):
    init_act = plan.actions[0]
    init_preds = []

    for pred in init_act.preds:
        if pred['active_timesteps'][1] == 0:
            init_preds.append(pred)

    return init_preds

def gather_failure_state_at_anum(plan, a_num):
    op = plan.actions[a_num]
    
    fail_info = get_init_preds(plan)
    for a in plan.actions[:a_num]:
        fail_info.extend(a.preds)

    failed_preds = op.get_failed_preds(priority=4)
    failed_pred_dicts = [{'pred': pred[1], 'negated': not pred[0], 'active_timesteps': (pred[2], pred[2]), 'hl_info': 'hl_state'} for pred in failed_preds]
    fail_info.extend(failed_pred_dicts)

    return fail_info

