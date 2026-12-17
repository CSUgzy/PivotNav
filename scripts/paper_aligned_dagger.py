"""Paper-aligned takeover state, waypoint following and rollout measurements."""

import math

import numpy as np

PARKING_RADIUS = .25
TERMINAL_RESCUE_RADIUS = .35
WAYPOINT_RADIUS = 1.8


class PaperTakeover:
    def __init__(self, dataset, gt_steps, waypoint_count):
        self.dataset = dataset
        self.avg_steps = max(1, gt_steps // max(1, waypoint_count - 1))
        self.accumulated_error = 0
        self.model_success = True
        self.active = None
        self.takeover_count = 0

    def decide(self, proposed, teacher, dtg, progress, waypoint, terminal):
        if self.active is not None and waypoint > self.active:
            self.active = None
        autonomous = self.active is None
        mismatch = autonomous and proposed is not None and proposed != teacher
        self.accumulated_error += mismatch
        janus_stop = autonomous and proposed == 0 and dtg >= 3.
        progress_guard = autonomous and proposed == 0 and self.dataset == "rxr" and progress < .80
        premature = janus_stop or progress_guard
        error = self.accumulated_error
        trigger = autonomous and (premature or error / self.avg_steps > .8 or error > 12)
        if trigger:
            self.model_success = False
            self.active = waypoint
            self.takeover_count += 1
            self.accumulated_error = 0
        forced = self.active is not None
        invalid = proposed is None
        # At the final parking point, the teacher commits STOP even if the
        # student continues. Earlier eligible student STOPs are kept in the
        # proposal log for offline correction.
        stop_override = autonomous and not premature and (
            (proposed == 0 and teacher != 0) or (terminal and teacher == 0 and proposed != 0))
        flags = dict(invalid_policy=invalid, near_goal_stop=stop_override, expert=forced)
        return dict(executed_action=teacher if any(flags.values()) else proposed,
                    intervention=next((name for name, active in flags.items() if active), "policy"),
                    interventions=flags, takeover_id=self.takeover_count if forced else None,
                    autonomous_proposal=autonomous, force_expert=forced, takeover_triggered=trigger,
                    model_success=self.model_success, accumulated_error=self.accumulated_error,
                    accumulated_error_before_takeover=error, premature_stop=premature,
                    janus_premature_stop=janus_stop, rxr_progress_guard_triggered=progress_guard)


class PaperRouteExpert:
    """Follow one sparse waypoint at a time and measure progress on the dense path."""

    def __init__(self, env, dataset, sparse, dense, exception_type):
        from habitat.tasks.nav.shortest_path_follower import ShortestPathFollower

        self.env, self.dataset, self.dense = env, dataset, dense
        self.exception_type = exception_type
        self.sparse = np.asarray(sparse, dtype=np.float32)
        if (self.sparse.ndim != 2 or self.sparse.shape[1] != 3 or len(self.sparse) < 2
                or not np.isfinite(self.sparse).all()):
            raise ValueError("Paper collection requires an ordered official sparse reference")
        self.follower = ShortestPathFollower(env.sim, goal_radius=PARKING_RADIUS,
                                             return_one_hot=False, stop_on_error=False)
        self.waypoint = 1
        self.audit = {}
        self.waypoint_arcs = self.align_waypoints()

    def align_waypoints(self):
        # Map sparse vertices to monotonically ordered dense locations. The
        # minimum-cost alignment resolves repeated locations by path order.
        distances = np.linalg.norm(self.sparse[:, None] - self.dense.reference[None, :], axis=-1)
        cost = np.full(len(self.dense.reference), np.inf)
        cost[0] = distances[0, 0]
        predecessors = []
        for row in distances[1:]:
            best, indices = 0, []
            for col in range(len(cost)):
                if cost[col] < cost[best]:
                    best = col
                indices.append(best)
            predecessors.append(indices)
            cost = cost[indices] + row
        index = len(cost) - 1
        indices = [index]
        for links in reversed(predecessors):
            index = links[index]
            indices.append(index)
        return self.dense.arc[indices[::-1]]

    def match(self, position):
        dense = self.dense
        previous = dense.distance_along
        motion = dense.motion(position)
        along, residual = dense.local_projection(position, motion)
        corridors = dense.candidates(position, 0., float(dense.arc[-1]), 1.5, 1.5)
        # Nearby passes with substantially different arc positions make
        # relocation unsafe, including different traversable floors.
        ambiguous = bool(len(corridors) > 1 and corridors[1][0] - corridors[0][0] < .5)
        if motion >= 1e-4 and corridors and not ambiguous:
            distance, arc, *_ = corridors[0]
            if along < arc <= previous + 12. and distance + .15 < residual:
                along, residual = arc, distance
        reliable = residual <= 1.5
        if reliable and (not ambiguous or along <= previous + 2 * motion + .15):
            dense.distance_along = along
        self.audit = dict(previous_arc_m=previous, matched_arc_m=dense.distance_along,
                          local_residual_m=residual, route_match_reliable=reliable,
                          loop_ambiguous=ambiguous, reference_remaining_m=float(dense.arc[-1] - dense.distance_along))
        return dense.progress()

    def action(self, position, dtg):
        previous_arc = self.dense.distance_along
        before = self.waypoint
        reached = []
        geodesic = self.dense.geodesic
        while self.waypoint < len(self.sparse) - 1:
            target = self.sparse[self.waypoint]
            distance = geodesic(position, target)
            floor_delta = abs(float(position[1] - target[1]))
            waypoint_arc = float(self.waypoint_arcs[self.waypoint])
            ahead = waypoint_arc - self.dense.distance_along
            if not (distance <= WAYPOINT_RADIUS and floor_delta <= .75):
                break
            # Large jumps to additional waypoints need a direct arrival within
            # the follower's own parking radius.
            if reached and ahead > WAYPOINT_RADIUS and distance > PARKING_RADIUS:
                break
            reached.append(dict(index=self.waypoint, dtw_m=float(distance), floor_delta_m=floor_delta,
                                dense_ahead_m=ahead, dense_arc_m=waypoint_arc))
            self.dense.distance_along = max(self.dense.distance_along, waypoint_arc)
            self.waypoint += 1

        synced_arc = self.dense.distance_along
        cursor, progress = self.match(position)
        self.audit.update(previous_arc_m=previous_arc, waypoint_synced_arc_m=synced_arc)
        final = self.waypoint == len(self.sparse) - 1
        # The goal follower uses the true episode goal at the final waypoint.
        goals = self.dense.goals
        goal = goals[0] if len(goals) == 1 else min(goals, key=lambda point: geodesic(position, point))
        target = goal if final else self.sparse[self.waypoint]
        self.audit.update(waypoint_before=before, waypoint_index=self.waypoint, waypoints_reached=reached,
                          waypoint_arc_m=float(self.waypoint_arcs[self.waypoint]),
                          final_waypoint_active=final, terminal_geometry_verified=False)
        try:
            action = self.follower.get_next_action(target)
            if final and dtg <= TERMINAL_RESCUE_RADIUS:
                terminal = self.dense.reference[-1]
                endpoints = (terminal, self.sparse[-1], goal)
                geometry = (self.audit["route_match_reliable"] and not self.audit["loop_ambiguous"]
                            and all(abs(float(position[1] - point[1])) <= TERMINAL_RESCUE_RADIUS
                                    and geodesic(position, point) <= TERMINAL_RESCUE_RADIUS for point in endpoints))
                if geometry:
                    terminal_action = self.dense.follower.get_next_action(terminal)
                    goal_action = self.dense.follower.get_next_action(goal)
                    self.audit["terminal_geometry_verified"] = terminal_action == goal_action == 0
                    if self.audit["terminal_geometry_verified"] and (action != 0 or dtg > PARKING_RADIUS):
                        self.audit["source"] = "terminal_follower_stop"
                        return 0, cursor, progress
        except self.dense.follower_error as exc:
            raise self.exception_type(f"No movement toward sparse waypoint {self.waypoint}, DTG {dtg}") from exc
        self.audit["source"] = "final_waypoint" if final else "sparse_waypoint"
        if action in (1, 2, 3) or (final and action == 0 and dtg <= PARKING_RADIUS):
            return int(action), cursor, progress
        raise self.exception_type(f"Invalid expert action {action} toward sparse waypoint {self.waypoint}, DTG {dtg}")


def path_length(positions):
    return sum(math.dist(a, b) for a, b in zip(positions, positions[1:]))


def ndtw(positions, reference):
    path = np.asarray(positions, dtype=np.float32)
    path = path[np.r_[True, np.linalg.norm(np.diff(path, axis=0), axis=1) > 1e-6]]
    distance = np.linalg.norm(path[:, None] - reference[None, :], axis=-1)
    previous = np.full(len(reference) + 1, np.inf)
    previous[0] = 0.
    for row in distance:
        current = np.full_like(previous, np.inf)
        for j, value in enumerate(row, start=1):
            current[j] = value + min(previous[j], previous[j-1], current[j-1])
        previous = current
    return math.exp(-previous[-1] / (3. * len(reference)))


def raw_metrics(rows, final_position, final_dtg, reference, model_success):
    positions = [row["position"] for row in rows] + [final_position]
    length = path_length(positions)
    gt_length = path_length(reference)
    shortest = rows[0]["dtg_m"]
    pl = shortest / max(shortest, length) if max(shortest, length) else 1.
    pl_gt = shortest / max(shortest, gt_length) if max(shortest, gt_length) else 1.
    keep = final_dtg < .5 and ((not model_success and pl < .93) or pl < .85)
    reason = None
    if keep:
        reason = "gt_pl_below_085" if pl_gt < .85 else (
            "forced_expert_pl_below_093" if not model_success else "autonomous_pl_below_085")
    return dict(keep=keep, keep_reason=reason, model_success=model_success, raw_final_dtg=final_dtg,
                start_goal_distance_m=shortest, executed_length_m=length, gt_length_m=gt_length,
                excess_length=length - shortest, pl_rollout=pl, pl_gt=pl_gt, ndtw=ndtw(positions, reference))
