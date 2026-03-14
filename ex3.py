import ext_plant
import math
import random

id = ["214453821"]


class Controller:
    def __init__(self, game: ext_plant.Game):
        self.game = game
        self.problem = game.get_problem()

        # --- Static Data ---
        self.rows, self.cols = self.problem["Size"]
        self.walls = set(self.problem.get("Walls", []))
        self.max_steps = self.problem["horizon"]
        self.capacities = game.get_capacities()
        self.goal_reward = self.problem.get("goal_reward", 0)
        self.initial_plant_max_rewards = game.get_plants_max_reward()
        self.taps = set(self.problem.get("Taps", {}).keys())

        # --- Milking Strategy Data ---
        self.initial_total_need = sum(self.problem.get("Plants", {}).values())
        self.max_start_roi = 0.0
        self.last_plants_count = len(self.problem.get("Plants", {}))
        self.initial_pure_roi = None

        # --- RL State ---
        self.plant_stats = {}
        for pos, max_r in self.initial_plant_max_rewards.items():
            self.plant_stats[pos] = {
                'count': 0,
                'sum_rewards': 0,
                'est_mean': max_r,  # Optimistic initialization
                'max_possible': max_r
            }

        self.robot_stats = {}
        for rid in self.problem["Robots"]:
            self.robot_stats[rid] = {'success': 5, 'total': 5}

        self.last_action_info = None

    def _get_robot_prob(self, rid):
        """Estimate P(success) with smoothing"""
        s = self.robot_stats[rid]
        return s['success'] / s['total']

    def _update_learning(self):
        """Update beliefs based on what happened in the last step"""
        if not self.last_action_info:
            return

        info = self.last_action_info
        rid = info['rid']
        action_type = info['type']
        target_pos = info.get('target_pos')

        current_state = self.game.get_current_state()
        robots, plants, taps, _ = current_state
        robots_dict = {r[0]: r for r in robots}

        curr_robot = robots_dict.get(rid)
        if not curr_robot: return

        actual_pos = curr_robot[1]
        actual_load = curr_robot[2]
        prev_pos = info['prev_pos']
        prev_load = info['prev_load']

        success = False

        if action_type == 'MOVE':
            if actual_pos == target_pos: success = True
        elif action_type == 'LOAD':
            if actual_load > prev_load: success = True
        elif action_type == 'POUR':
            if actual_load < prev_load:
                success = True
                last_reward = self.game.get_last_gained_reward()
                plant_pos = prev_pos
                if plant_pos in self.plant_stats:
                    stats = self.plant_stats[plant_pos]
                    stats['count'] += 1
                    stats['sum_rewards'] += last_reward
                    n = stats['count']
                    stats['est_mean'] = stats['est_mean'] + (last_reward - stats['est_mean']) / n

        self.robot_stats[rid]['total'] += 1
        if success:
            self.robot_stats[rid]['success'] += 1

    def _bfs(self, start, goals, obstacles):
        """BFS to find the closest distance"""
        if start in goals:
            return 0, None, start

        q = [(start, 0, None)]
        visited = {start}

        while q:
            curr, dist, first_move = q.pop(0)

            if curr in goals:
                return dist, first_move, curr

            for move_name, dr, dc in [("UP", -1, 0), ("DOWN", 1, 0), ("LEFT", 0, -1), ("RIGHT", 0, 1)]:
                nr, nc = curr[0] + dr, curr[1] + dc
                neigh = (nr, nc)

                if 0 <= nr < self.rows and 0 <= nc < self.cols:
                    if neigh not in self.walls and neigh not in obstacles:
                        if neigh not in visited:
                            visited.add(neigh)
                            new_first = first_move if first_move else move_name
                            q.append((neigh, dist + 1, new_first))

        return float('inf'), None, None

    def _get_ucb_score(self, plant_pos, current_step):
        stats = self.plant_stats.get(plant_pos)
        if not stats: return 0
        mean_reward = stats['est_mean']
        count = stats['count']
        if count == 0: return mean_reward
        C = 2.0
        exploration = C * math.sqrt(math.log(current_step + 1) / count)
        return mean_reward + exploration

    def choose_next_action(self, state):
        self._update_learning()

        robots, plants, taps, total_need = state
        plants_dict = dict(plants)
        taps_dict = dict(taps)
        current_step = self.game.get_current_steps()
        remaining_steps = self.max_steps - current_step

        if not plants_dict and remaining_steps > 0:
            return "RESET"
        if remaining_steps <= 0:
            return "RESET"

        robots_list = sorted([r for r in robots], key=lambda x: x[0])
        all_robot_pos = {r[1] for r in robots}

        best_action_str = "RESET"
        best_roi = -float('inf')
        best_pure_roi = 0
        selected_info = {}

        # --- 1. Robot Filtering ---
        for rid, rpos, load in robots_list:
            prob = self._get_robot_prob(rid)
            cap = self.capacities[rid]

            if prob < 0.6 and len(robots_list) > 1:
                continue

            obstacles = all_robot_pos - {rpos}
            targets = []

            if load > 0:
                for p_pos in plants_dict: targets.append((p_pos, False))
            if load < cap and taps_dict:
                for p_pos in plants_dict: targets.append((p_pos, True))

            for p_pos, go_via_tap in targets:
                p_need = plants_dict[p_pos]

                plant_value = self._get_ucb_score(p_pos, current_step)
                amount_to_pour = min(cap if go_via_tap else load, p_need)

                pure_reward = plant_value * amount_to_pour

                fraction_of_goal = 0
                if total_need > 0:
                    fraction_of_goal = (amount_to_pour / total_need) * self.goal_reward

                total_expected_reward = pure_reward + fraction_of_goal

                steps_est = 0
                first_move = None
                curr_calc_pos = rpos

                if go_via_tap:
                    dist_tap, move_tap, closest_tap = self._bfs(curr_calc_pos, set(taps_dict.keys()), obstacles)
                    if dist_tap == float('inf'): continue
                    steps_est += dist_tap + 1
                    curr_calc_pos = closest_tap
                    if not first_move: first_move = move_tap
                    if rpos == closest_tap: first_move = "LOAD"

                dist_plant, move_plant, _ = self._bfs(curr_calc_pos, {p_pos}, obstacles)
                if dist_plant == float('inf'): continue

                steps_est += dist_plant
                if not first_move: first_move = move_plant
                if curr_calc_pos == p_pos:
                    if not (go_via_tap and rpos == closest_tap):
                        first_move = "POUR"

                steps_est += amount_to_pour

                # --- 2. Risk Calculation ---
                risk_factor = prob * prob * prob
                adjusted_steps = steps_est / risk_factor

                if adjusted_steps > remaining_steps:
                    roi = -1
                    curr_pure_roi = 0
                else:
                    roi = total_expected_reward / (adjusted_steps + 0.5)
                    curr_pure_roi = pure_reward / (adjusted_steps + 0.5)

                if roi > best_roi:
                    best_roi = roi
                    best_pure_roi = curr_pure_roi
                    if first_move == "LOAD":
                        best_action_str = f"LOAD ({rid})"
                        selected_info = {'rid': rid, 'type': 'LOAD', 'prev_pos': rpos, 'prev_load': load}
                    elif first_move == "POUR":
                        best_action_str = f"POUR ({rid})"
                        selected_info = {'rid': rid, 'type': 'POUR', 'prev_pos': rpos, 'prev_load': load}
                    else:
                        best_action_str = f"{first_move} ({rid})"
                        dr, dc = {"UP": (-1, 0), "DOWN": (1, 0), "LEFT": (0, -1), "RIGHT": (0, 1)}[first_move]
                        t_pos = (rpos[0] + dr, rpos[1] + dc)
                        selected_info = {'rid': rid, 'type': 'MOVE', 'target_pos': t_pos, 'prev_pos': rpos,
                                         'prev_load': load}

        self.last_action_info = selected_info

        # --- 3. Reset Logic ---

        if self.initial_pure_roi is None and best_pure_roi > 0:
            self.initial_pure_roi = best_pure_roi

        current_plants_count = len(plants)
        just_finished_plant = current_plants_count < self.last_plants_count
        self.last_plants_count = current_plants_count

        if best_roi == -float('inf'):
            return "RESET"

        # prefer trajectory's to goal when total reward is high (>= 50)
        is_high_stakes = self.goal_reward >= 50

        if not is_high_stakes and just_finished_plant and self.initial_pure_roi is not None and remaining_steps > 10:

            efficiency_ratio = best_pure_roi / self.initial_pure_roi

            if efficiency_ratio < 0.2:
                if best_roi < self.initial_pure_roi:
                    return "RESET"

        return best_action_str