# ============================================================
# name - Jeeva Joji Changethu
# studentid - 250399192
# DG4RAS robotics and autonomous systems mission 2
# ============================================================

import math
import heapq
import numpy as np

# trying to import opencv just for drawing the map; if it isn't available we just ignore it
try:
    import cv2
    _HAS_CV2 = True
except ImportError:
    cv2 = None
    _HAS_CV2 = False

from controller import Robot
from keyboardreader import KeyboardReader


# ======================================================================
# helper functions
# ======================================================================

def normalise_angle(angle):
    """ normalises an angle to the range [-pi, pi] """
    while angle > np.pi:
        angle -= 2.0 * np.pi
    while angle < -np.pi:
        angle += 2.0 * np.pi
    return angle


# ======================================================================
# world specification (walls + goal positions)
# ======================================================================

WALLS = [
    (0.0,    -0.19,    0.0,    3.8,  0.1),
    (-0.18,  -0.03, 1.5708,    3.1,  0.1),
    (0.0,    -4.78,    0.0,    1.5,  0.1),
    (3.63,   -0.03, 1.5708,    1.5,  0.1),
    (-3.33,   5.20,    0.0,    0.3,  0.1),
    (0.0,     4.35,    0.0,    2.0,  0.1),
    (-3.33,  -0.92,    0.0,    9.1,  0.1),
    (-3.10,  -0.03, 1.5708,    0.5,  0.1),
    (-5.60,  -0.04,    0.0,   10.9,  0.1),
    (4.37,   -0.02,    0.0,   10.9,  0.1),
    (-0.64,   5.38, 1.5708,   10.0,  0.1),
    (-0.59,  -5.44, 1.5708,   10.0,  0.1),
]

# adjusted goal positions so the robot doesn’t drive directly into walls
GOALS = {
    'duck':     [-4.43, -5.00],
    'cat':      [-1.63, -5.00],
    'ball':     [ 3.90,  2.73],
    'computer': [ 1.93,  5.00],
    'gnome':    [ 3.90, -2.26],
    'flower':   [ 2.52, -5.00],
    'chair':    [-2.90, -2.55],
    'phone':    [-1.60,  5.00],
    'dog':      [-2.90,  1.96],
}


# ======================================================================
# grid occupancy map and a* search
# ======================================================================

class Grid:
    UNOCCUPIED = 0
    OCCUPIED = 1
    VISITED = 2
    PATH = 3

    def __init__(self, width=14.0, height=14.0, res=0.2):
        """
        basic occupancy grid for discretising the museum floor. we assume the map roughly spans [-7,7] in both axes.
        """
        self.res = res
        self.cols = int(width / res)
        self.rows = int(height / res)
        self.origin_x = -7.0
        self.origin_y = -7.0
        self._occupancy_grid = np.zeros((self.cols, self.rows), dtype=np.uint8)

    def world_to_grid(self, x, y):
        col = int((x - self.origin_x) / self.res)
        row = int((y - self.origin_y) / self.res)
        return col, row

    def grid_to_world(self, col, row):
        x = (col * self.res) + self.origin_x + (self.res / 2.0)
        y = (row * self.res) + self.origin_y + (self.res / 2.0)
        return x, y

    def is_in_bounds(self, col, row):
        return 0 <= col < self.cols and 0 <= row < self.rows

    def is_occupied(self, col, row):
        if not self.is_in_bounds(col, row):
            return True
        return self._occupancy_grid[col, row] == Grid.OCCUPIED

    def is_visited(self, col, row):
        if not self.is_in_bounds(col, row):
            return False
        return self._occupancy_grid[col, row] == Grid.VISITED

    def mark_visited(self, col, row):
        if self.is_in_bounds(col, row):
            self._occupancy_grid[col, row] = Grid.VISITED

    def reset_visited(self):
        self._occupancy_grid[self._occupancy_grid == Grid.VISITED] = Grid.UNOCCUPIED

    def add_wall(self, cx, cy, rot, length, thick):
        """
        stamps a wall into the grid. thickness inflation ensures the robot doesn’t try to skim exactly along walls.
        """
        inflation = 0.5
        half_L = length / 2.0
        half_T = thick / 2.0
        half_T_infl = half_T + inflation

        if abs(rot) < 1e-3:
            x_min = cx - half_T_infl
            x_max = cx + half_T_infl
            y_min = cy - half_L
            y_max = cy + half_L
        else:
            x_min = cx - half_L
            x_max = cx + half_L
            y_min = cy - half_T_infl
            y_max = cy + half_T_infl

        c1, r1 = self.world_to_grid(x_min, y_min)
        c2, r2 = self.world_to_grid(x_max, y_max)

        c1 = max(0, min(self.cols - 1, c1))
        c2 = max(0, min(self.cols - 1, c2))
        r1 = max(0, min(self.rows - 1, r1))
        r2 = max(0, min(self.rows - 1, r2))

        if c2 < c1:
            c1, c2 = c2, c1
        if r2 < r1:
            r1, r2 = r2, r1

        self._occupancy_grid[c1:c2+1, r1:r2+1] = Grid.OCCUPIED


class Node:
    def __init__(self, pt, dist_from_start, est_to_goal):
        self.pt = pt
        self.dist_from_start = dist_from_start
        self.est_to_goal = est_to_goal

    def __lt__(self, other):
        return (self.dist_from_start + self.est_to_goal) < (other.dist_from_start + other.est_to_goal)


class AStar:
    def __init__(self, grid):
        self.grid = grid

    @staticmethod
    def dist(pt1, pt2):
        return math.hypot(pt1[0] - pt2[0], pt1[1] - pt2[1])

    @staticmethod
    def get_movements():
        s2 = math.sqrt(2.0)
        return [
            ( 1,  0, 1.0),
            ( 0,  1, 1.0),
            (-1,  0, 1.0),
            ( 0, -1, 1.0),
            ( 1,  1, s2),
            (-1,  1, s2),
            (-1, -1, s2),
            ( 1, -1, s2),
        ]

    def get_path(self, start_w, goal_w):
        """
        main a* planner. takes world coordinates, runs search in grid space, returns a smoothed list of waypoints.
        """
        self.grid.reset_visited()

        start_cell = self.grid.world_to_grid(*start_w)
        goal_cell = self.grid.world_to_grid(*goal_w)

        if self.grid.is_occupied(*start_cell):
            start_cell = self.find_nearest_free(*start_cell)
            if start_cell is None:
                return None

        if self.grid.is_occupied(*goal_cell):
            goal_cell = self.find_nearest_free(*goal_cell)
            if goal_cell is None:
                return None

        start_node = Node(start_cell, 0.0, self.dist(start_cell, goal_cell))
        open_heap = []
        heapq.heappush(open_heap, (start_node.dist_from_start + start_node.est_to_goal, start_node))

        came_from = {}
        cost_so_far = {start_cell: 0.0}

        while open_heap:
            _, current_node = heapq.heappop(open_heap)
            cx, cy = current_node.pt

            if (cx, cy) == goal_cell:
                path_grid = []
                curr = (cx, cy)
                while curr is not None:
                    wx, wy = self.grid.grid_to_world(*curr)
                    path_grid.append(np.array([wx, wy]))
                    curr = came_from.get(curr)
                path_grid.reverse()
                return self.smooth_path(path_grid)

            if self.grid.is_visited(cx, cy):
                continue
            self.grid.mark_visited(cx, cy)

            for dx, dy, dcost in self.get_movements():
                nx, ny = cx + dx, cy + dy

                if not self.grid.is_in_bounds(nx, ny):
                    continue
                if self.grid.is_occupied(nx, ny):
                    continue

                new_cost = cost_so_far[(cx, cy)] + dcost

                if (nx, ny) not in cost_so_far or new_cost < cost_so_far[(nx, ny)]:
                    cost_so_far[(nx, ny)] = new_cost
                    h_est = self.dist((nx, ny), goal_cell)
                    new_node = Node((nx, ny), new_cost, h_est)
                    heapq.heappush(open_heap, (new_node.dist_from_start + new_node.est_to_goal, new_node))
                    came_from[(nx, ny)] = (cx, cy)

        return None

    def find_nearest_free(self, col, row):
        """
        simple breadth-first search for finding the closest unoccupied cell if start or goal lands in a wall.
        """
        if not self.grid.is_occupied(col, row):
            return col, row

        queue = [(col, row)]
        visited = set([(col, row)])
        max_steps = 50

        while queue:
            c, r = queue.pop(0)
            if not self.grid.is_occupied(c, r):
                return c, r
            for dx in [-1, 0, 1]:
                for dy in [-1, 0, 1]:
                    if dx == 0 and dy == 0:
                        continue
                    nc, nr = c + dx, r + dy
                    if self.grid.is_in_bounds(nc, nr) and (nc, nr) not in visited:
                        if abs(nc - col) > max_steps or abs(nr - row) > max_steps:
                            continue
                        visited.add((nc, nr))
                        queue.append((nc, nr))
        return None

    def line_of_sight_free(self, p1, p2):
        """
        samples along a straight line and checks that none of the grid cells on the line are blocked.
        """
        dist = np.linalg.norm(np.array(p2) - np.array(p1))
        steps = max(2, int(dist / self.grid.res * 2))
        for t in np.linspace(0.0, 1.0, steps):
            x = p1[0] * (1.0 - t) + p2[0] * t
            y = p1[1] * (1.0 - t) + p2[1] * t
            c, r = self.grid.world_to_grid(x, y)
            if self.grid.is_occupied(c, r):
                return False
        return True

    def smooth_path(self, path):
        """
        tries to remove unnecessary intermediate points by checking if we can travel straight between them.
        """
        if not path or len(path) < 3:
            return path
        smoothed = [path[0]]
        i = 0
        n = len(path)
        while i < n - 1:
            j = n - 1
            while j > i + 1:
                if self.line_of_sight_free(path[i], path[j]):
                    break
                j -= 1
            smoothed.append(path[j])
            i = j
        return smoothed


# ======================================================================
# potential-field controller
# ======================================================================

class PFController:
    def __init__(self, robot,
                 attraction_K=5.0,
                 repulsion_K=0.05,
                 lidar_sector_count=8,
                 max_repulsion=0.8,
                 corridor_threshold=0.8,
                 final_approach_dist=0.5):
        self.robot = robot
        self.timestep = int(self.robot.getBasicTimeStep())

        self.motors = [self.robot.getDevice(n) for n in [
            "front_left_wheel_joint", "front_right_wheel_joint",
            "back_left_wheel_joint", "back_right_wheel_joint"]]

        for m in self.motors:
            m.setPosition(math.inf)
            m.setVelocity(0.0)

        self.gps = self.robot.getDevice("gps")
        self.gps.enable(self.timestep)

        self.compass = self.robot.getDevice("compass")
        self.compass.enable(self.timestep)

        self.lidar = self.robot.getDevice("Hokuyo UTM-30LX")
        self.lidar.enable(self.timestep)

        # core controller tuning parameters (basically the student’s “feel” of the robot)
        self.attraction_K = attraction_K
        self.repulsion_K = repulsion_K
        self.lidar_sector_count = lidar_sector_count
        self.max_repulsion = max_repulsion
        self.corridor_threshold = corridor_threshold
        self.final_approach_dist = final_approach_dist

        # adapted mecanum geometry params for summit xl
        self.WHEEL_RADIUS = 0.123
        self.R = 0.2045 + 0.2225

        # basic motion limits
        self.max_vx = 0.8
        self.max_vy = 0.5
        self.max_w = 1.2
        self.max_wheel_speed = 40.0

        self.debug = False

    def get_pose(self):
        """
        returns gps position and yaw, using same orientation convention as the original working system.
        """
        p = self.gps.getValues()
        c = self.compass.getValues()
        theta = math.atan2(c[0], c[1])
        return np.array([p[0], p[1]]), theta

    def mecanum_drive(self, vx, vy, w):
        """
        maps desired motion in robot frame into individual wheel rotational speeds.
        """
        fl = (vx - vy - self.R * w) / self.WHEEL_RADIUS
        fr = (vx + vy + self.R * w) / self.WHEEL_RADIUS
        bl = (vx + vy - self.R * w) / self.WHEEL_RADIUS
        br = (vx - vy + self.R * w) / self.WHEEL_RADIUS

        fl = max(min(fl, self.max_wheel_speed), -self.max_wheel_speed)
        fr = max(min(fr, self.max_wheel_speed), -self.max_wheel_speed)
        bl = max(min(bl, self.max_wheel_speed), -self.max_wheel_speed)
        br = max(min(br, self.max_wheel_speed), -self.max_wheel_speed)

        return fl, fr, bl, br

    def get_lidar_sector_info(self, current_pos, current_theta):
        """
        groups lidar beams into angular sectors and returns minimum range per sector.
        """
        ranges = np.array(self.lidar.getRangeImage())
        if len(ranges) == 0:
            return None
        fov = self.lidar.getFov()
        n_beams = len(ranges)
        sector_count = self.lidar_sector_count
        beams_per_sector = max(1, n_beams // sector_count)
        sector_mins = []
        sector_angles = []
        angles = np.linspace(fov / 2.0, -fov / 2.0, n_beams)
        for s in range(sector_count):
            start = s * beams_per_sector
            end = min(n_beams, (s + 1) * beams_per_sector)
            sect_ranges = ranges[start:end]
            sect_angles = angles[start:end]
            valid = np.isfinite(sect_ranges) & (sect_ranges > 0.0)
            if not np.any(valid):
                sector_mins.append(np.inf)
                sector_angles.append(np.mean(sect_angles) if len(sect_angles) else 0.0)
            else:
                sector_mins.append(float(np.min(sect_ranges[valid])))
                sector_angles.append(float(np.mean(sect_angles)))
        return np.array(sector_mins), np.array(sector_angles)

    def wall_repulsion(self, current_pos):
        """
        computes a stable repulsion force for static walls. this helps the potential field behave more robustly near corners.
        """
        total = np.array([0.0, 0.0])
    
        influence_radius = 1.2
        inflation = 0.2
        strength = 2.0
    
        p = np.array(current_pos)
    
        for (cx, cy, rot, length, thick) in WALLS:
            is_horiz = abs(abs(rot) - 1.5708) < 0.1
            half_x = (length / 2.0) if is_horiz else (thick / 2.0)
            half_y = (thick / 2.0) if is_horiz else (length / 2.0)
    
            half_x += inflation
            half_y += inflation
    
            dx = p[0] - cx
            dy = p[1] - cy
            cosr = math.cos(-rot)
            sinr = math.sin(-rot)
            lx = cosr * dx - sinr * dy
            ly = sinr * dx + cosr * dy
    
            nx = max(-half_x, min(half_x, lx))
            ny = max(-half_y, min(half_y, ly))
    
            vec_local = np.array([lx - nx, ly - ny], dtype=float)
            dist = np.linalg.norm(vec_local)
            if dist < 1e-6:
                continue
    
            if dist > influence_radius:
                continue
    
            k = (influence_radius - dist) / influence_radius
            mag = strength * (k ** 2)
    
            dir_local = vec_local / dist
    
            wx = math.cos(rot) * dir_local[0] - math.sin(rot) * dir_local[1]
            wy = math.sin(rot) * dir_local[0] + math.cos(rot) * dir_local[1]
    
            total += np.array([wx, wy]) * mag
    
        n = np.linalg.norm(total)
        if n > 1.5:
            total = (total / n) * 1.5
    
        return total

    def step_fields(self, target_pos, dist_thresh=0.2, is_final_approach=False):
        """
        executes one iteration of the potential-field control, moving toward the target while avoiding obstacles.
        returns false if the robot has effectively reached the goal.
        """
        position, theta = self.get_pose()
        diff = np.array(target_pos) - position
        dist = np.linalg.norm(diff)

        if dist < dist_thresh:
            return False

        attraction = diff * self.attraction_K
        static_rep = self.wall_repulsion(position) * 0.6

        lidar_info = self.get_lidar_sector_info(position, theta)
        dynamic_rep_world = np.array([0.0, 0.0])
        slowdown = 0.0

        if lidar_info is not None:
            sector_mins, sector_angles = lidar_info
            n = len(sector_mins)
            forward_sectors = [i for i in range(n) if abs((i - n / 2.0)) < (n / 4.0)]
            if forward_sectors:
                forward_min = np.min(sector_mins[forward_sectors])
                if np.isfinite(forward_min) and forward_min < 1.5:
                    slowdown = max(0.0, 1.0 - (forward_min / 1.5))

            left_idx = (n // 4)
            right_idx = (3 * n // 4)
            left = sector_mins[left_idx] if left_idx < n else np.inf
            right = sector_mins[right_idx] if right_idx < n else np.inf

            for s, rmin in enumerate(sector_mins):
                if not np.isfinite(rmin):
                    continue
                if rmin > 3.0:
                    continue
                angle = sector_angles[s]
                obs_world_x = position[0] + rmin * math.cos(theta + angle)
                obs_world_y = position[1] + rmin * math.sin(theta + angle)
                diff_obs = position - np.array([obs_world_x, obs_world_y])
                d = np.linalg.norm(diff_obs)
                if d < 1e-6:
                    continue
                mag = 1.0 / (d ** 2 + 0.01)
                mag = min(mag, self.max_repulsion)

                heading = np.array([math.cos(theta), math.sin(theta)])
                left_vec = np.array([-heading[1], heading[0]])
                lateral_component = np.dot(diff_obs, left_vec)
                lateral_world = left_vec * (np.sign(lateral_component) * abs(mag))
                dynamic_rep_world += lateral_world

            corridor_detected = (
                np.isfinite(left) and np.isfinite(right) and
                left < self.corridor_threshold and right < self.corridor_threshold
            )
            if corridor_detected:
                dynamic_rep_world *= 0.3

        total_rep_world = static_rep + dynamic_rep_world
        repulsion_weight = 0.0 if is_final_approach else self.repulsion_K

        final_world = attraction - (total_rep_world * repulsion_weight)

        cos_t = math.cos(theta)
        sin_t = math.sin(theta)
        fx, fy = final_world[0], final_world[1]
        vx_robot = cos_t * fx + sin_t * fy
        vy_robot = -sin_t * fx + cos_t * fy

        vx_robot *= max(0.0, 1.0 - slowdown)

        vx = max(min(vx_robot * 0.8, self.max_vx), -self.max_vx)
        vy = max(min(vy_robot * 0.6, self.max_vy), -self.max_vy)

        desired_heading = math.atan2(attraction[1], attraction[0])
        angular_error = normalise_angle(desired_heading - theta)
        w = max(min(angular_error * 2.0, self.max_w), -self.max_w)

        if abs(angular_error) < 0.3:
            w *= 0.4
        elif abs(angular_error) > 1.0:
            vx *= 0.2

        if abs(vx) < 0.08 and abs(vy) < 0.08:
            vx = 0.08 * np.sign(vx) if abs(vx) > 1e-3 else 0.08

        fl, fr, bl, br = self.mecanum_drive(vx, vy, w)

        self.motors[0].setVelocity(fl)
        self.motors[1].setVelocity(fr)
        self.motors[2].setVelocity(bl)
        self.motors[3].setVelocity(br)

        return True

    def stop(self):
        """
        shuts down robot motion
        """
        for m in self.motors:
            m.setVelocity(0.0)


# ======================================================================
# main top-level controller class
# ======================================================================

class SummitController:
    def __init__(self):
        self.robot = Robot()
        self.timestep = int(self.robot.getBasicTimeStep())
        self.keyboard = KeyboardReader(self.timestep)

        self.grid = Grid()
        for w in WALLS:
            self.grid.add_wall(*w)

        self.astar = AStar(self.grid)
        self.pf = PFController(self.robot, attraction_K=2.0, repulsion_K=0.3)

    def visualize(self, path, current_target):
        """
        draws occupancy grid, robot pose and planned path (only works if opencv is installed).
        """
        if not _HAS_CV2:
            return

        img = np.zeros((self.grid.rows, self.grid.cols, 3), dtype=np.uint8)
        img[self.grid._occupancy_grid.T == Grid.OCCUPIED] = (100, 100, 100)

        if path:
            pts = []
            for p in path:
                c, r = self.grid.world_to_grid(p[0], p[1])
                pts.append([c, r])
            if len(pts) > 1:
                cv2.polylines(img, [np.array(pts, np.int32)], False, (0, 255, 0), 1)

        pos, theta = self.pf.get_pose()
        rc, rr = self.grid.world_to_grid(pos[0], pos[1])
        cv2.circle(img, (rc, rr), 2, (0, 0, 255), -1)
        hx = int(rc + 6 * math.cos(theta))
        hy = int(rr + 6 * math.sin(theta))
        cv2.line(img, (rc, rr), (hx, hy), (255, 0, 0), 1)

        if current_target is not None:
            tc, tr = self.grid.world_to_grid(current_target[0], current_target[1])
            cv2.circle(img, (tc, tr), 2, (255, 255, 0), -1)

        img = cv2.flip(img, 0)
        disp = cv2.resize(img, (400, 400), interpolation=cv2.INTER_NEAREST)
        cv2.imshow("Map", disp)
        cv2.waitKey(1)

    def run(self):
        """
        main loop: waits for user input, plans path with a*, and executes with potential-field controller.
        """
        print("system ready. type goal name (duck, chair, dog, phone, cat, computer, flower, ball, gnome).")

        path = []
        current_goal_name = None

        while self.robot.step(self.timestep) != -1:
            cmd = self.keyboard.get_command()
            if cmd:
                cmd = cmd.strip().lower()
                if cmd in GOALS:
                    print(f"calculating path to '{cmd}'...")
                    pos, _ = self.pf.get_pose()
                    new_path = self.astar.get_path(pos, GOALS[cmd])
                    if new_path:
                        path = new_path
                        current_goal_name = cmd
                        print(f"path found: {len(path)} waypoints (smoothed).")
                    else:
                        print(f"no path found to '{cmd}'")
                else:
                    print(f"unknown command '{cmd}'")

            if path:
                target_wp = path[0]
                pos, _ = self.pf.get_pose()
                dist_to_wp = np.linalg.norm(target_wp - pos)

                if dist_to_wp < 0.35:
                    print(f"[main] waypoint reached, {len(path)-1} remaining.")
                    path.pop(0)
                    if not path:
                        print(f"arrived at '{current_goal_name}'.")
                        self.pf.stop()
                        self.visualize(None, None)
                        continue
                    target_wp = path[0]
                    dist_to_wp = np.linalg.norm(target_wp - pos)

                is_final = (len(path) == 1 and dist_to_wp < 0.8)

                still_moving = self.pf.step_fields(
                    target_wp,
                    dist_thresh=0.35,
                    is_final_approach=is_final
                )
                self.visualize(path, target_wp)

                if not still_moving:
                    if path:
                        path.pop(0)
                        if not path:
                            print(f"arrived at '{current_goal_name}'.")
                            self.pf.stop()
                            self.visualize(None, None)
            else:
                self.pf.stop()
                self.visualize(None, None)


# ======================================================================
# program entry point
# ======================================================================

if __name__ == "__main__":
    ctrl = SummitController()
    ctrl.run()
