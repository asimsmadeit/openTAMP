# %%
"""
Extract floorplan metadata and create occupancy grids from procthor-10k houses.
"""
import numpy as np
import matplotlib.pyplot as plt
from ai2thor.controller import Controller
import prior

# %%
def create_occupancy_grid_from_reachable(reachable_positions, grid_size=0.125, padding=1.0):
    """Create an occupancy grid from reachable positions.
    
    Args:
        reachable_positions: List of dicts with 'x' and 'z' keys 
			(u can get this from the controller.step(action="GetReachablePositions") call)
        grid_size: Size of each grid cell in meters (default 0.25, AI2Thor's grid size)
        padding: Padding around the scene in meters
    
    Returns:
        occupancy_grid: 2D numpy array (1 = navigable, 0 = not navigable)
        x_min, z_min: Origin coordinates
    """
    if not reachable_positions:
        return None, None, None
    
    # Filter out positions with NaN values
    valid_positions = [
        rp for rp in reachable_positions 
        if not (np.isnan(rp.get("x", np.nan)) or np.isnan(rp.get("z", np.nan)))
    ]
    
    if not valid_positions:
        return None, None, None

    xs = [rp["x"] for rp in reachable_positions]
    zs = [rp["z"] for rp in reachable_positions]
    
    x_min, x_max = min(xs) - padding, max(xs) + padding
    z_min, z_max = min(zs) - padding, max(zs) + padding
    
    # Create grid
    x_size = int(np.ceil((x_max - x_min) / grid_size))
    z_size = int(np.ceil((z_max - z_min) / grid_size))
    
    occupancy_grid = np.zeros((z_size, x_size), dtype=np.uint8)
    
    # Mark reachable positions as occupied (navigable = 1)
    for pos in reachable_positions:
        x_idx = int((pos["x"] - x_min) / grid_size)
        z_idx = int((pos["z"] - z_min) / grid_size)
        if 0 <= x_idx < x_size and 0 <= z_idx < z_size:
            occupancy_grid[z_idx, x_idx] = 1
    
    return occupancy_grid, x_min, z_min

# %%
def get_room_layout_from_house(house):
    """Extract room layout information from house data.
    
    Returns:
        rooms_info: Dict mapping room_id to room info (type, floor polygon, etc.)
    """
    rooms_info = {}
    if "rooms" in house:
        for room in house["rooms"]:
            room_id = room.get("id", "unknown")
            room_type = room.get("roomType", "Unknown")
            floor_polygon = room.get("floorPolygon", [])
            
            rooms_info[room_id] = {
                "roomType": room_type,
                "floorPolygon": floor_polygon,
                "num_vertices": len(floor_polygon)
            }
    return rooms_info

# %%
# Example usage with procthor-10k dataset (only runs when file is executed directly)
if __name__ == "__main__":
    dataset = prior.load_dataset("procthor-10k")
    house = dataset["train"][1]
    controller = Controller(scene=house)

    # Get room layout metadata
    room_layout = get_room_layout_from_house(house)
    print("Room Layout Metadata:")
    for room_id, info in room_layout.items():
        print(f"  {room_id}: {info['roomType']} ({info['num_vertices']} vertices)")

    # %%
    # Teleport agent to valid position
    if "metadata" in house and "agent" in house["metadata"]:
        controller.step(action="TeleportFull", **house["metadata"]["agent"])

    # %%
    # Get reachable positions and create occupancy grid
    event = controller.step(action="GetReachablePositions")
    print("Success:", event.metadata['lastActionSuccess'])
    reachable_positions = event.metadata["actionReturn"]

    # Create occupancy grid from reachable positions
    occupancy_grid, x_min, z_min = create_occupancy_grid_from_reachable(reachable_positions)
    print(f"Occupancy grid shape: {occupancy_grid.shape}")
    print(f"Grid origin: x={x_min:.2f}, z={z_min:.2f}")
    print(f"Navigable cells: {occupancy_grid.sum()} / {occupancy_grid.size}")

    # %%
    # Visualize occupancy grid
    if occupancy_grid is not None:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # Scatter plot of reachable positions
        xs = [rp["x"] for rp in reachable_positions]
        zs = [rp["z"] for rp in reachable_positions]
        ax1.scatter(xs, zs, s=1, alpha=0.5)
        ax1.set_xlabel("$x$")
        ax1.set_ylabel("$z$")
        ax1.set_title("Reachable Positions")
        ax1.set_aspect("equal")
        
        # Occupancy grid visualization
        # NOTE: In gray_r, 1.0 is black, 0.0 is white, so occupancies==1 (navigable) appear black, occupancies==0 (not navigable) appear white.
        # Thus, WHITE IS NON-NAVIGABLE in this viz!
        ax2.imshow(occupancy_grid, origin='lower', cmap='gray_r', 
                   extent=[x_min, x_min + occupancy_grid.shape[1] * 0.125,
                           z_min, z_min + occupancy_grid.shape[0] * 0.125])
        ax2.set_xlabel("$x$")
        ax2.set_ylabel("$z$")
        ax2.set_title("Occupancy Grid (Black = Navigable)")
        ax2.set_aspect("equal")

        plt.tight_layout()
        plt.show()

# %%

