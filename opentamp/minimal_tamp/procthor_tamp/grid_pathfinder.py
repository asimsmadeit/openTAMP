"""
BFS-based grid pathfinder for Procthor environments.
"""

import numpy as np
from collections import deque
from typing import List, Tuple, Optional


class GridPathfinder:
    """
    BFS pathfinder on a 0.125m grid.
    Waypoints are on grid lines (multiples of 0.125m), not cell centers.
    """
    
    def __init__(self, occupancy_grid: np.ndarray, grid_origin: Tuple[float, float], grid_size: float = 0.125):
        """
        Args:
            occupancy_grid: (Z, X) array, 1=navigable, 0=blocked
            grid_origin: (x0, z0) world coordinates of grid cell (0, 0)
            grid_size: meters per cell (default 0.125m)
        """
        self.occupancy_grid = occupancy_grid
        self.grid_origin = grid_origin
        self.grid_size = grid_size
        print(f"[PATHFINDER INIT] Grid size: {grid_size}m, Origin: {grid_origin}, Shape: {occupancy_grid.shape}")
        # Create safe grid with 0.125m buffer from objects/walls
        self.safe_grid = self._create_safe_grid()
        navigable_cells = np.sum(self.occupancy_grid)
        safe_cells = np.sum(self.safe_grid)
        print(f"[PATHFINDER INIT] Navigable cells: {navigable_cells}, Safe cells: {safe_cells}, Blocked by buffer: {navigable_cells - safe_cells}")
    
    def world_to_grid(self, xz: Tuple[float, float]) -> Tuple[int, int]:
        """
        Convert world coordinates to grid indices.
        Uses floor to get to the nearest grid point (not cell center).
        """
        x, z = xz
        x_idx = int(np.floor((x - self.grid_origin[0]) / self.grid_size))
        z_idx = int(np.floor((z - self.grid_origin[1]) / self.grid_size))
        return z_idx, x_idx
    
    def grid_to_world(self, z_idx: int, x_idx: int) -> Tuple[float, float]:
        """
        Convert grid indices to world coordinates.
        Returns coordinates on grid lines (multiples of grid_size), not cell centers.
        """
        x = self.grid_origin[0] + x_idx * self.grid_size
        z = self.grid_origin[1] + z_idx * self.grid_size
        return (x, z)
    
    def _create_safe_grid(self) -> np.ndarray:
        """Create a safe grid with 0.125m buffer from objects/walls."""
        Z, X = self.occupancy_grid.shape
        safe_grid = self.occupancy_grid.copy()
        
        # Mark cells adjacent to blocked cells as unsafe
        for z in range(Z):
            for x in range(X):
                if self.occupancy_grid[z, x] == 1:  # Only check navigable cells
                    # Check 4-connected neighbors
                    for dz, dx in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
                        nz, nx = z + dz, x + dx
                        if 0 <= nz < Z and 0 <= nx < X:
                            if self.occupancy_grid[nz, nx] == 0:  # Neighbor is blocked
                                safe_grid[z, x] = 0  # Mark current cell as unsafe
                                break
        
        return safe_grid
    
    def is_valid_grid_point(self, z_idx: int, x_idx: int, debug=False) -> bool:
        """
        Check if a grid line intersection (waypoint) is valid.
        A point is valid if it's at least 0.125m (1 grid cell) from any blocked cell.
        
        Since waypoints are at grid line intersections and objects are aligned with grid lines,
        we check the 4 cells that meet at this intersection. If any cell is blocked (0),
        the grid point is exactly on the wall boundary (0m away), so it's invalid.
        """
        Z, X = self.occupancy_grid.shape
        
        # Check the 4 cells that meet at this grid intersection
        # Grid point (z_idx, x_idx) is at the corner where these 4 cells meet
        cells_to_check = [
            (z_idx, x_idx),       # bottom-left cell
            (z_idx, x_idx - 1),   # bottom-right cell
            (z_idx - 1, x_idx),   # top-left cell
            (z_idx - 1, x_idx - 1), # top-right cell
        ]
        
        if debug:
            print(f"  [VALID_CHECK] Grid point ({z_idx}, {x_idx}) - checking 4 adjacent cells:")
        
        # If any of the 4 adjacent cells is blocked, the grid point is on a wall boundary (0m away)
        for i, (cz, cx) in enumerate(cells_to_check):
            if 0 <= cz < Z and 0 <= cx < X:
                cell_value = self.occupancy_grid[cz, cx]
                if debug:
                    print(f"    Cell {i} ({cz}, {cx}): {'BLOCKED' if cell_value == 0 else 'navigable'}")
                if cell_value == 0:  # Blocked cell
                    if debug:
                        print(f"  [VALID_CHECK] ❌ INVALID - blocked cell found at ({cz}, {cx})")
                    return False
            elif debug:
                print(f"    Cell {i} ({cz}, {cx}): OUT OF BOUNDS")
        
        if debug:
            print(f"  [VALID_CHECK] ✓ VALID")
        return True
    
    def get_neighbors(self, z_idx: int, x_idx: int) -> List[Tuple[int, int]]:
        """
        Get 4-connected valid neighbor grid points.
        """
        Z, X = self.occupancy_grid.shape
        neighbors = []
        
        for dz, dx in [(0, 1), (0, -1), (1, 0), (-1, 0)]:  # E, W, S, N
            nz, nx = z_idx + dz, x_idx + dx
            if 0 <= nz < Z and 0 <= nx < X:
                if self.is_valid_grid_point(nz, nx):
                    neighbors.append((nz, nx))
        
        return neighbors
    
    def find_path(self, start_world: Tuple[float, float], goal_world: Tuple[float, float], debug=False) -> Optional[List[Tuple[float, float]]]:
        """
        Find a path from start to goal using BFS on the grid.
        Waypoints are on grid lines (multiples of 0.125m).
        """
        if debug:
            print(f"\n[PATHFINDER] find_path called:")
            print(f"  Start (world): {start_world}")
            print(f"  Goal (world): {goal_world}")
            print(f"  Grid size: {self.grid_size}m")
            print(f"  Grid origin: {self.grid_origin}")
        
        # Convert to grid indices
        start_z, start_x = self.world_to_grid(start_world)
        goal_z, goal_x = self.world_to_grid(goal_world)
        
        if debug:
            print(f"  Start (grid): ({start_z}, {start_x})")
            print(f"  Goal (grid): ({goal_z}, {goal_x})")
        
        Z, X = self.safe_grid.shape
        
        # Clamp to grid bounds
        start_z_clamped = max(0, min(Z - 1, start_z))
        start_x_clamped = max(0, min(X - 1, start_x))
        goal_z_clamped = max(0, min(Z - 1, goal_z))
        goal_x_clamped = max(0, min(X - 1, goal_x))
        
        if debug and (start_z != start_z_clamped or start_x != start_x_clamped):
            print(f"  ⚠️  Start clamped from ({start_z}, {start_x}) to ({start_z_clamped}, {start_x_clamped})")
        if debug and (goal_z != goal_z_clamped or goal_x != goal_x_clamped):
            print(f"  ⚠️  Goal clamped from ({goal_z}, {goal_x}) to ({goal_z_clamped}, {goal_x_clamped})")
        
        start_z, start_x = start_z_clamped, start_x_clamped
        goal_z, goal_x = goal_z_clamped, goal_x_clamped
        
        # Check if start and goal are valid grid points
        if debug:
            print(f"\n  Checking start validity:")
        if not self.is_valid_grid_point(start_z, start_x, debug=debug):
            if debug:
                print(f"[PATHFINDER] ❌ Start position {start_world} at grid ({start_z}, {start_x}) is invalid")
            return None
        
        if debug:
            print(f"\n  Checking goal validity:")
        if not self.is_valid_grid_point(goal_z, goal_x, debug=debug):
            if debug:
                print(f"[PATHFINDER] ❌ Goal position {goal_world} at grid ({goal_z}, {goal_x}) is invalid")
            return None
        
        if debug:
            print(f"\n  Starting BFS search...")
        
        # BFS search
        queue = deque([(start_z, start_x)])
        visited = {(start_z, start_x)}
        parent = {(start_z, start_x): None}
        
        nodes_explored = 0
        while queue:
            z, x = queue.popleft()
            nodes_explored += 1
            
            if (z, x) == (goal_z, goal_x):
                # Reconstruct path
                path_grid = []
                current = (z, x)
                while current is not None:
                    path_grid.append(current)
                    current = parent[current]
                path_grid.reverse()
                
                if debug:
                    print(f"  ✓ Path found! Explored {nodes_explored} nodes, path length: {len(path_grid)} grid cells")
                
                # Convert to world coordinates
                path_world = [self.grid_to_world(z_idx, x_idx) for z_idx, x_idx in path_grid]
                
                # Ensure path starts at exact start_world and ends at exact goal_world
                if len(path_world) > 0:
                    path_world[0] = start_world
                    path_world[-1] = goal_world
                
                # Generate intermediate waypoints in 0.125m steps along cardinal directions
                final_path = self._generate_waypoints(path_world)
                
                if debug:
                    print(f"  Final path has {len(final_path)} waypoints")
                
                return final_path
            
            # Explore neighbors
            neighbors = self.get_neighbors(z, x)
            for nz, nx in neighbors:
                if (nz, nx) not in visited:
                    visited.add((nz, nx))
                    parent[(nz, nx)] = (z, x)
                    queue.append((nz, nx))
        
        # No path found
        if debug:
            print(f"[PATHFINDER] ❌ No path found from {start_world} to {goal_world}")
            print(f"  Explored {nodes_explored} nodes, visited {len(visited)} cells")
            print(f"  Start and goal may be in disconnected regions")
        
        return None
    
    def _generate_waypoints(self, path_world: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
        """
        Generate intermediate waypoints in 0.125m steps along cardinal directions.
        """
        if len(path_world) <= 1:
            return path_world
        
        final_path = [path_world[0]]  # Start with first waypoint
        
        for i in range(len(path_world) - 1):
            x1, z1 = path_world[i]
            x2, z2 = path_world[i + 1]
            
            # Calculate direction and distance
            dx = x2 - x1
            dz = z2 - z1
            
            # Determine cardinal direction
            if abs(dx) > abs(dz):
                # Moving in X direction
                steps = int(abs(dx) / self.grid_size)
                step_x = self.grid_size if dx > 0 else -self.grid_size
                for j in range(1, steps + 1):
                    intermediate_x = x1 + j * step_x
                    final_path.append((intermediate_x, z1))
            else:
                # Moving in Z direction
                steps = int(abs(dz) / self.grid_size)
                step_z = self.grid_size if dz > 0 else -self.grid_size
                for j in range(1, steps + 1):
                    intermediate_z = z1 + j * step_z
                    final_path.append((x1, intermediate_z))
        
        # Ensure last waypoint is exact goal
        if len(final_path) > 0:
            final_path[-1] = path_world[-1]
        
        return final_path