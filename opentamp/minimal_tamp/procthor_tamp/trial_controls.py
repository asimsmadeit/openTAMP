
# just do uv pip install procthor ai2thor prior
# %%
import json
from ai2thor.controller import Controller
from PIL import Image
import matplotlib.pyplot as plt
import random
import copy
import prior
# %%
# with open("house.json", "r") as f:
#     house = json.load(f)

# controller = Controller(scene=house)
# %%
# instead of loading in the json, you can also load the procthor-10k dataset 
dataset = prior.load_dataset("procthor-10k")
house = dataset["train"][0]
print(type(house), house.keys())
controller = Controller(scene=house)
# switch houses: 
# new_house = dataset["train"][1]
# controller.reset(scene=new_house)
# %%
if "metadata" in house and "agent" in house["metadata"]:
	controller.step(action="TeleportFull", **house["metadata"]["agent"])
# this places your agent into a reachable position first
# %%
# CONTROLS
Image.fromarray(controller.last_event.frame)
event = controller.step(action="RotateRight")
Image.fromarray(event.frame)
# %%
event = controller.step(action="LookUp")
Image.fromarray(event.frame)
# %%
event = controller.step(action="LookDown")
Image.fromarray(event.frame)
# %%
Image.fromarray(controller.last_event.frame) # this helpful to compare w previous frame
event = controller.step(action="MoveAhead")
Image.fromarray(event.frame)
# %%

def get_top_down_frame():
    # Setup the top-down camera
    event = controller.step(action="GetMapViewCameraProperties", raise_for_failure=True)
    pose = copy.deepcopy(event.metadata["actionReturn"])

    bounds = event.metadata["sceneBounds"]["size"]
    max_bound = max(bounds["x"], bounds["z"])

    pose["fieldOfView"] = 50
    pose["position"]["y"] += 1.1 * max_bound
    pose["orthographic"] = False
    pose["farClippingPlane"] = 50
    del pose["orthographicSize"]

    # add the camera to the scene
    event = controller.step(
        action="AddThirdPartyCamera",
        **pose,
        skyboxColor="white",
        raise_for_failure=True,
    )
    top_down_frame = event.third_party_camera_frames[-1]
    return Image.fromarray(top_down_frame)


get_top_down_frame()

# %%
# get all the possible reachable positions
event = controller.step(action="GetReachablePositions")
print("Success:", event.metadata['lastActionSuccess'])
# print("ActionReturn:", event.metadata["actionReturn"])
event.metadata["actionReturn"]
# %%
# shows the scatter plot of reachable positions in the scene
reachable_positions = event.metadata["actionReturn"]
xs = [rp["x"] for rp in reachable_positions]
zs = [rp["z"] for rp in reachable_positions]

fig, ax = plt.subplots(1, 1)
ax.scatter(xs, zs)
ax.set_xlabel("$x$")
ax.set_ylabel("$z$")
ax.set_title("Reachable Positions in the Scene")
ax.set_aspect("equal")
# %%
# teleport to random reachable position
position = random.choice(reachable_positions)
rotation = random.choice(range(360))
print("Teleporting the agent to", position, " with rotation", rotation)

event = controller.step(action="Teleport", position=position, rotation=rotation)

Image.fromarray(event.frame)
# %%
