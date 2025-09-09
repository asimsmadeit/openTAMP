import os
import sys
import numpy as np


def main():
    try:
        from opentamp.envs.floorplan_env_tworoom_new import FloorplanEnvTworoom
    except Exception as e:
        print("Failed to import FloorplanEnvTworoom:", e)
        sys.exit(1)

    np.random.seed(0)

    steps = 150
    # Create OpenGL and pygame envs
    env_gl = FloorplanEnvTworoom(render_backend='opengl')
    env_gl.reset()

    env_pg = FloorplanEnvTworoom(render_backend='pygame')
    # Sync initial state for a fair comparison
    env_pg.reset_to_state(env_gl.get_state())

    mae_full_list = []
    mae_ego_list = []

    # Trigger GL init early to detect fallback
    _ = env_gl.render(is_egocentric=True)
    print("GL backend active:", env_gl.render_backend == 'opengl')

    for t in range(steps):
        action = env_gl.action_space.sample()

        env_gl.step(action)
        env_pg.step(action)

        gl_full = env_gl.render(is_egocentric=False)
        gl_ego = env_gl.render(is_egocentric=True)

        pg_full = env_pg.render(is_egocentric=False)
        pg_ego = env_pg.render(is_egocentric=True)

        # Convert to float for diff computation
        gl_full_f = gl_full.astype(np.float32)
        gl_ego_f = gl_ego.astype(np.float32)
        pg_full_f = pg_full.astype(np.float32)
        pg_ego_f = pg_ego.astype(np.float32)

        mae_full = float(np.mean(np.abs(gl_full_f - pg_full_f)))
        mae_ego = float(np.mean(np.abs(gl_ego_f - pg_ego_f)))

        mae_full_list.append(mae_full)
        mae_ego_list.append(mae_ego)

        if (t + 1) % 10 == 0 or t == 0:
            print(f"step {t+1:3d} | MAE full={mae_full:7.2f} | MAE ego={mae_ego:7.2f}")

    print("\nSummary over", steps, "steps")
    print("Backend used (GL env):", env_gl.render_backend)
    print("Fullroom: mean MAE=%.2f, std=%.2f" % (np.mean(mae_full_list), np.std(mae_full_list)))
    print("Egocentric: mean MAE=%.2f, std=%.2f" % (np.mean(mae_ego_list), np.std(mae_ego_list)))

    env_gl.close()
    env_pg.close()


if __name__ == "__main__":
    main()


