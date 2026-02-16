import numpy as np
import prior
from ai2thor.controller import Controller
from opentamp.minimal_tamp.env import ProcthorEnv
from opentamp.minimal_tamp.procthor_tamp.floorplan_metadata import (
    get_room_layout_from_house,
    create_occupancy_grid_from_reachable
)
import random
import time

class ProcthorGymEnv:
    """
    Singleton Wrapper for ProcthorEnv - NOW WITH 6D TARGET STATES.
    Ensures only ONE controller/house exists even if instantiated multiple times.
    """
    _instance = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            print(f"[ProcthorGymEnv] Creating new Singleton Instance (ID: {id(cls)})")
            cls._instance = super(ProcthorGymEnv, cls).__new__(cls)
            cls._instance._initialized = False
        else:
            print(f"[ProcthorGymEnv] Returning existing Singleton Instance (ID: {id(cls._instance)})")
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
            
        print("[ProcthorGymEnv] Initializing...")
        dataset = prior.load_dataset("procthor-10k")
        house = dataset["train"][3]
        
        self.controller = self._init_controller(house)
        self.reachable_positions = self._get_reachable_positions()
        print(f"[ProcthorGymEnv] Loaded house. {len(self.reachable_positions)} reachable positions.")
        
        self.occupancy_grid, grid_origin_x, grid_origin_z = create_occupancy_grid_from_reachable(
            self.reachable_positions, grid_size=0.125, padding=1.0
        )
        self.grid_origin = (grid_origin_x, grid_origin_z) if grid_origin_x is not None else None
        self.grid_size = 0.125
        
        room_layout = get_room_layout_from_house(house)
        doors = self._extract_all_doors(house, room_layout)
        
        self.metadata = {
            'rooms': [
                {'name': room_id, 'floorPolygon': self._convert_floor_polygon(info['floorPolygon'])}
                for room_id, info in room_layout.items()
                if info.get('floorPolygon')
            ],
            'doors': doors
        }
        
        # Initialize with 26-dimensional state: [rob_x, rob_z, targ_x, targ_y, targ_z, targ_rotx, targ_roty, targ_rotz, start_x, start_z, ...]
        # Added 4 dimensions (y, rotx, roty, rotz) to original 22D state
        x0_dummy = np.zeros(26)  # Expanded from 22
        
        self.procthor_env = ProcthorEnv(
            metadata=self.metadata,
            x0=x0_dummy,
            occupancy_grid=self.occupancy_grid,
            grid_origin=self.grid_origin,
            grid_size=self.grid_size,
            controller=self.controller,
            rot_step_deg=90.0,
            belief_dict=None, 
            wrapper=self
        )
        
        self.pln_ctx = self.procthor_env
        self.probe_id = None
        self.probe_type = None
        
        self._initialized = True
        print("[ProcthorGymEnv] Initialization Complete.")

    def _init_controller(self, house):
        print("Initializing ProcTHOR controller...")
        c = Controller(scene=house, quality="Low", width=300, height=300, renderImage=True, gridSize=0.125)
        if c.last_event.metadata["agent"]: c.step(action="Stand")
        return c

    def reset(self, seed=None):
        print(f"\n[ENV] Resetting Environment... (Wrapper ID: {id(self)})")
        
        # 1. Teleport Robot
        rob_x, rob_z = self._get_valid_start_position()
        print(f"[RESET] Teleporting robot to start: ({rob_x:.2f}, {rob_z:.2f})")
        self._teleport_robot(rob_x, rob_z)
        
        # 2. Select Real Target - NOW WITH FULL 6D POSE
        self.real_target_id, self.real_target_pose_6d, self.real_target_type = self._select_real_target_6d()
        
        # Reset holding state
        self.is_holding = False
        print(f"[RESET DEBUG] self.is_holding set to FALSE")

        # 3. Setup Physics Probe
        self._ensure_probe_object(self.real_target_type)
        
        # 4. Generate Belief (NOW 6D!)
        self.belief_dict = self._initialize_belief_prior(self.real_target_pose_6d, fully_observed=True)
        
        # 5. Update Inner Env State - EXPANDED TO 26D
        # [rob_x, rob_z, targ_x, targ_y, targ_z, targ_rotx, targ_roty, targ_rotz, start_x, start_z, ...]
        x0 = np.array([
            rob_x, rob_z,  # Robot position (2D)
            self.real_target_pose_6d[0],  # target x
            self.real_target_pose_6d[1],  # target y
            self.real_target_pose_6d[2],  # target z
            self.real_target_pose_6d[3],  # target rotx
            self.real_target_pose_6d[4],  # target roty
            self.real_target_pose_6d[5],  # target rotz
            rob_x, rob_z   # Start position
        ], dtype=float)
        x0 = np.pad(x0, (0, 16), mode='constant', constant_values=0.0)  # Pad to 26
        
        self.procthor_env.belief_dict = self.belief_dict
        self.procthor_env.real_target_id = self.real_target_id
        self.procthor_env.real_target_pose_6d = self.real_target_pose_6d
        
        return self.procthor_env.reset_to_state(x0), {}

    def _select_real_target_6d(self):
        """
        Selects a target and returns its FULL 6D pose.
        Returns: (objectId, pose_6d_array, objectType)
        """
        objs = self.controller.last_event.metadata['objects']
        cands = [o for o in objs if o['pickupable']]
        if not cands: 
            raise RuntimeError("No targets!")
        
        t = random.choice(cands)
        
        # Extract full 6D pose
        pos = t['position']
        rot = t['rotation']
        pose_6d = np.array([
            float(pos['x']),
            float(pos['y']),
            float(pos['z']),
            float(rot['x']),
            float(rot['y']),
            float(rot['z'])
        ])
        
        print(f"[RESET] Target Selected: {t['objectType']} ({t['objectId']})")
        print(f"  Position: ({pose_6d[0]:.2f}, {pose_6d[1]:.2f}, {pose_6d[2]:.2f})")
        print(f"  Rotation: ({pose_6d[3]:.1f}°, {pose_6d[4]:.1f}°, {pose_6d[5]:.1f}°)")
        
        return t['objectId'], pose_6d, t['objectType']

    def _ensure_probe_object(self, object_type):
        if self.probe_id and self.probe_type == object_type:
            print(f"[RESET] Reusing existing probe {self.probe_id} for type {object_type}")
            return
        
        print(f"[RESET] Creating Probe for {object_type}...")
        
        ev = self.controller.step(
            action="CreateObject", 
            objectType=object_type, 
            variation=0, 
            position={"x":0,"y":100,"z":0}, 
            rotation={"x":0,"y":0,"z":0}, 
            forceAction=True
        )

        if ev.metadata['lastActionSuccess']:
            action_return = ev.metadata['actionReturn']
            if isinstance(action_return, str):
                self.probe_id = action_return
            elif isinstance(action_return, dict):
                self.probe_id = action_return['objectId']
            self.probe_type = object_type
            self.controller.step(
                action="TeleportObject", 
                objectId=self.probe_id, 
                position={"x":0,"y":-10,"z":0}, 
                rotation={"x":0,"y":0,"z":0}, 
                forceAction=True
            )
            print(f"[RESET] Successfully created new probe: {self.probe_id}")
        else:
            print(f"[RESET] CreateObject failed: {ev.metadata.get('errorMessage')}")
            # Fallback to using duplicates or real target
            objs = self.controller.last_event.metadata['objects']
            dupes = [o for o in objs if o['objectType'] == object_type and o['objectId'] != self.real_target_id]
            if dupes:
                self.probe_id = dupes[0]['objectId']
                self.probe_type = object_type
                self.controller.step(
                    action="TeleportObject", 
                    objectId=self.probe_id, 
                    position={"x":0,"y":-10,"z":0}, 
                    rotation={"x":0,"y":0,"z":0}, 
                    forceAction=True
                )
                print(f"[RESET] Fallback: Using existing duplicate object as probe: {self.probe_id}")
            else:
                print(f"[RESET] Warning: Using Real Target as probe (Risky!)")
                self.probe_id = self.real_target_id
                self.probe_type = object_type

    def _initialize_belief_prior(self, real_pos_6d, fully_observed=True):
        """
        Initialize belief particles for target - NOW 6D!
        Each particle is [x, y, z, rotx, roty, rotz]
        """
        spread_pos = 0.0 if fully_observed else 1.0
        spread_rot = 0.0 if fully_observed else 10.0  # degrees
        
        parts = [
            [
                real_pos_6d[0] + np.random.normal(0, spread_pos),  # x
                real_pos_6d[1] + np.random.normal(0, spread_pos),  # y
                real_pos_6d[2] + np.random.normal(0, spread_pos),  # z
                real_pos_6d[3] + np.random.normal(0, spread_rot),  # rotx
                real_pos_6d[4] + np.random.normal(0, spread_rot),  # roty
                real_pos_6d[5] + np.random.normal(0, spread_rot),  # rotz
            ]
            for _ in range(100)
        ]
        return {'rob': np.array(parts)}  # Shape: (100, 6)

    def get_interactable_poses_from_position(self, x, y, z, rotx=0, roty=0, rotz=0):
        """
        Query interactable poses using FULL 6D pose.
        This removes the hack and uses actual object orientation.
        """
        print(f"[ENV] Querying probe at 6D pose: pos=({x:.2f}, {y:.2f}, {z:.2f}), rot=({rotx:.1f}°, {roty:.1f}°, {rotz:.1f}°)")
        
        # 1. Teleport Probe to Query Location with FULL 6D pose
        self.controller.step(
            action="TeleportObject", 
            objectId=self.probe_id, 
            position={"x": float(x), "y": float(y), "z": float(z)}, 
            rotation={"x": float(rotx), "y": float(roty), "z": float(rotz)}, 
            forceAction=True
        )
        
        # 2. Get Poses
        ev = self.controller.step(action="GetInteractablePoses", objectId=self.probe_id)
        valid_poses = ev.metadata.get("actionReturn", [])

        # 3. CLEANUP: Restore or Hide
        if self.probe_id == getattr(self, 'real_target_id', None):
            # Restore to original 6D pose
            self.controller.step(
                action="TeleportObject", 
                objectId=self.probe_id, 
                position={
                    "x": float(self.real_target_pose_6d[0]), 
                    "y": float(self.real_target_pose_6d[1]), 
                    "z": float(self.real_target_pose_6d[2])
                },
                rotation={
                    "x": float(self.real_target_pose_6d[3]), 
                    "y": float(self.real_target_pose_6d[4]), 
                    "z": float(self.real_target_pose_6d[5])
                },
                forceAction=True
            )
        else:
            # Hide probe underground
            self.controller.step(
                action="TeleportObject", 
                objectId=self.probe_id, 
                position={"x":0,"y":-10,"z":0}, 
                rotation={"x":0,"y":0,"z":0}, 
                forceAction=True
            )
            
        return valid_poses

    def snap_to_rotation(self, yaw_degrees, horizon=30.0, standing=True):
        print(f"[ENV] Snapping robot: Yaw={yaw_degrees}°, Horizon={horizon}°, Standing={standing}")
        if self.controller:
            pos = self.controller.last_event.metadata["agent"]["position"]
            self.controller.step(
                action="TeleportFull", 
                position=pos, 
                rotation={"x":0,"y":yaw_degrees,"z":0}, 
                standing=standing,
                horizon=horizon, 
                forceAction=True
            )

    def execute_interaction(self):
        print(f"\n[ENV DEBUG] execute_interaction called on Wrapper ID: {id(self)}")
        tid = getattr(self, 'real_target_id', None)
        if not tid: 
            print("[ENV] Interaction failed: No real target ID found.")
            return False
        
        print(f"[ENV] Executing Pickup on {tid}")
        ev = self.controller.step(action="PickupObject", objectId=tid, forceAction=False, manualInteract=False)
        self.controller.last_event = ev 
        
        success = ev.metadata['lastActionSuccess']
        if success:
            print("[ENV] Pickup Success!")
            self.is_holding = True
            print(f"[ENV DEBUG] self.is_holding set to TRUE")
            
            inv = self.controller.last_event.metadata.get('inventoryObjects', [])
            print(f"[ENV DEBUG] Immediate Inventory Check: {len(inv)} items. Held: {[x['objectId'] for x in inv]}")
        else:
            print(f"[ENV] Pickup Failed: {ev.metadata.get('errorMessage')}")
        return success
    
    def is_holding_real_target(self):
        print(f"[ENV DEBUG] is_holding_real_target called on Wrapper ID: {id(self)}")
        
        if getattr(self, 'is_holding', False):
            print(f"[ENV DEBUG]   -> Flag self.is_holding is TRUE. Returning True.")
            return True
        else:
            print(f"[ENV DEBUG]   -> Flag self.is_holding is FALSE.")
            
        print(f"[ENV DEBUG]   -> Checking Controller Inventory fallback...")
        if self.controller and self.controller.last_event:
            try:
                inv = self.controller.last_event.metadata.get('inventoryObjects', [])
                holding_ids = [o['objectId'] for o in inv]
                print(f"[ENV DEBUG]   -> Inventory contains: {holding_ids}")
                
                if any(o['objectId'] == self.real_target_id for o in inv):
                    print(f"[ENV DEBUG]   -> Found target in inventory! Correcting flag.")
                    self.is_holding = True
                    return True
                elif len(inv) > 0:
                    print(f"[ENV DEBUG]   -> Inventory NOT empty but target ID mismatch? (Real: {self.real_target_id})")
            except Exception as e:
                print(f"[ENV DEBUG]   -> Error checking inventory: {e}")
        else:
            print(f"[ENV DEBUG]   -> No controller/last_event found.")
             
        return False

    # Delegate methods
    def step(self, action): 
        return self.procthor_env.step(action)
    def render(self): 
        return self.procthor_env.render()
    def get_state(self): 
        return self.procthor_env.state.copy()
    def get_robot_pose(self): 
        return self.procthor_env.get_robot_pose()
    def step_primitive(self, name): 
        return self.procthor_env.step_primitive(name)
    
    def _get_reachable_positions(self): 
        return self.controller.step(action="GetReachablePositions", gridSize=0.125).metadata.get("actionReturn", [])
    
    def _extract_all_doors(self, house, room_layout):
        doors = house.get('doors', [])
        open_wall_doors = self._create_open_wall_doors(house, doors)
        if open_wall_doors:
            print(f"Created {len(open_wall_doors)} door(s) for open walls")
            doors.extend(open_wall_doors)
        return doors
    
    def _convert_floor_polygon(self, fp): 
        return [(float(p.get("x",0)), float(p.get("z",0))) for p in (fp or [])]
    
    def _get_valid_start_position(self):
        print("[DEBUG] Generating Start Position...")
        if not self.reachable_positions: return 0.0, 0.0
        candidates = list(self.reachable_positions)
        random.shuffle(candidates)
        for pos in candidates:
            px, pz = float(pos["x"]), float(pos["z"])
            if self.occupancy_grid is not None:
                gx = int((px - self.grid_origin[0]) / self.grid_size)
                gz = int((pz - self.grid_origin[1]) / self.grid_size)
                H, W = self.occupancy_grid.shape
                safe = True
                for dz in [-1,0,1]:
                    for dx in [-1,0,1]:
                        nz, nx = gz+dz, gx+dx
                        if not (0<=nz<H and 0<=nx<W and self.occupancy_grid[nz,nx]==1):
                            safe = False; break
                    if not safe: break
                if safe: return px, pz
        return float(candidates[0]["x"]), float(candidates[0]["z"])
    
    def _teleport_robot(self, x, z):
        agent = self.controller.last_event.metadata["agent"]
        self.controller.step(
            action="TeleportFull", 
            position={"x":x,"y":agent["position"]["y"],"z":z}, 
            rotation=agent["rotation"], 
            standing=True, 
            horizon=30
        )
    
    def compute_stats_dict(self): 
        return {}
    
    def _create_open_wall_doors(self, house, existing_doors):
        walls = house.get('walls', [])
        if not walls:
            return []
        
        from collections import defaultdict
        wall_pos_to_rooms = defaultdict(list)
        
        for wall in walls:
            if not (wall.get('empty', False) and wall.get('roomId') != 'exterior' and 'roomId' in wall):
                continue
            
            room_id = wall['roomId']
            wall_id = wall.get('id', '')
            if '|' in wall_id:
                parts = wall_id.split('|')
                pos_id = '|'.join(parts[2:]) if len(parts) > 2 else ''
                wall_pos_to_rooms[pos_id].append((room_id, wall))
        
        open_wall_doors = []
        for pos_id, room_walls in wall_pos_to_rooms.items():
            if len(room_walls) < 2:
                continue
            
            for i, (ra_id, wall_a) in enumerate(room_walls):
                for rb_id, wall_b in room_walls[i+1:]:
                    if ra_id == rb_id:
                        continue
                    
                    door_exists = any(
                        (d.get('room0') == ra_id and d.get('room1') == rb_id) or
                        (d.get('room0') == rb_id and d.get('room1') == ra_id)
                        for d in existing_doors
                    )
                    if door_exists:
                        continue
                    
                    door_pos = self._compute_door_position(wall_a)
                    open_wall_doors.append({
                        'id': f'open_wall|{ra_id}|{rb_id}',
                        'assetId': 'OpenWall',
                        'room0': ra_id,
                        'room1': rb_id,
                        'openable': False,
                        'openness': 1.0,
                        'assetPosition': door_pos,
                        'wall0': wall_a.get('id', ''),
                        'wall1': wall_b.get('id', '')
                    })
        
        return open_wall_doors
    
    def _compute_door_position(self, wall):
        wall_poly = wall.get('polygon', [])
        if wall_poly and len(wall_poly) >= 2:
            p0 = wall_poly[0]
            p1 = wall_poly[1] if len(wall_poly) > 1 else wall_poly[0]
            return {
                'x': (p0.get('x', 0.0) + p1.get('x', 0.0)) / 2.0,
                'y': 1.0,
                'z': (p0.get('z', 0.0) + p1.get('z', 0.0)) / 2.0
            }
        return {'x': 0.0, 'y': 1.0, 'z': 0.0}