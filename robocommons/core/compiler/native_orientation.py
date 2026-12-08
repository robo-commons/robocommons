"""Source of the task-local methods that place and check orientation goals
through a framework's own API.

``bindings`` comes from the framework's ``orientation_codegen()``: code
strings with ``{prop}``, ``{surface}``, ``{quat}`` and ``{position}``
placeholders. ``support`` gives the measured fraction of the prop's footprint
on the surface, or None when unmeasured. ``stable_poses`` gives wxyz
sequences or dicts with a ``quat`` key. The optional ``height`` gives the
collision Z extent at a candidate quaternion without changing state. The
emitted code uses NumPy as ``np`` and MuJoCo as ``mujoco``; the compiler adds
those imports.
"""
from textwrap import dedent, indent


def native_orientation_methods(bindings: dict) -> list[str]:
    """Method sources for placing props in a requested orientation and for
    read-only orientation checks. Raises ValueError for a missing binding."""
    keys = {"quaternion", "position", "stable_poses", "place", "settle", "support", "contact"}
    missing = [key for key in sorted(keys) if not isinstance(bindings.get(key), str)
               or not bindings[key].strip()]
    if missing:
        raise ValueError(f"Native orientation bindings missing: {', '.join(missing)}")
    values = {key: bindings[key].format(prop="prop", surface="surface", quat="quat",
                                        position="position") for key in keys}
    height = bindings.get("height")
    values["height"] = (height.format(prop="prop", quat="quat")
                        if isinstance(height, str) and height.strip() else "None")
    templates = [
        '''
        def _orientation_quaternion(self, value):
            quat = np.asarray(value, dtype=float)
            if quat.shape != (4,) or not np.all(np.isfinite(quat)):
                raise ValueError("Orientation requires a finite wxyz quaternion")
            scale = float(np.max(np.abs(quat)))
            if scale == 0:
                raise ValueError("Orientation quaternion must be nonzero")
            quat = quat / scale
            return quat / np.linalg.norm(quat)
        ''',
        '''
        def _orientation_up(self, value):
            quat = self._orientation_quaternion(value)
            inverse, up = np.empty(4), np.empty(3)
            mujoco.mju_negQuat(inverse, quat)
            mujoco.mju_rotVecQuat(up, np.array([0., 0., 1.]), inverse)
            return up
        ''',
        '''
        def _orientation_reference(self, prop):
            try:
                return self._orientation_refs[id(prop)]
            except (AttributeError, KeyError) as exc:
                raise RuntimeError("Capture the settled initial orientation before staging or checking a goal") from exc
        ''',
        '''
        def _orientation_capture(self, props):
            @SETTLE@
            self._orientation_refs = {
                id(prop): self._orientation_quaternion(@QUATERNION@).copy()
                for prop in props
            }
        ''',
        '''
        def _orientation_proposals(self, prop):
            proposals = []
            poses = @STABLE_POSES@
            for pose in (() if poses is None else poses):
                try:
                    proposals.append(self._orientation_quaternion(
                        pose.get("quat") if isinstance(pose, dict) else pose))
                except (TypeError, ValueError):
                    continue
            return proposals
        ''',
        '''
        def _orientation_matches(self, value, reference, request, *, rotated=False, tolerance=8.0, signed=False, poses=()):
            tolerance = float(tolerance)
            if not np.isfinite(tolerance) or not 0 <= tolerance < 90:
                raise ValueError("Orientation tolerance must be finite and in [0, 90) degrees")
            quat = self._orientation_quaternion(value)
            reference = self._orientation_quaternion(reference)
            up, initial_up = self._orientation_up(quat), self._orientation_up(reference)
            angle = float(np.degrees(np.arccos(np.clip(np.dot(up, initial_up), -1., 1.))))
            if rotated:
                degrees = float(request)
                if not np.isfinite(degrees):
                    raise ValueError("Rotation degrees must be finite")
                degrees %= 360
                if angle > tolerance:
                    return False
                inverse, relative = np.empty(4), np.empty(4)
                mujoco.mju_negQuat(inverse, reference)
                mujoco.mju_mulQuat(relative, quat, inverse)
                yaw = float(np.degrees(2 * np.arctan2(relative[3], relative[0])))
                error = abs((yaw - degrees + 180) % 360 - 180)
                reverse = abs((yaw + degrees + 180) % 360 - 180)
                return bool(error <= tolerance or (not signed and reverse <= tolerance))
            if isinstance(request, str):
                token = request.strip().lower().replace("-", "_").replace(" ", "_")
                targets = {"upside_down": 180., "on_side": 90.}
                if token not in targets:
                    raise ValueError(f"Unsupported orientation token: {request!r}")
                # Native geometry interprets semantic tokens independently of
                # the constructed goal. Yaw duplicates are one up-axis proposal.
                ups = [initial_up]
                for pose in poses:
                    candidate_up = self._orientation_up(pose)
                    if not any(float(np.dot(candidate_up, known)) > 1 - 1e-10 for known in ups):
                        ups.append(candidate_up)
                ups = np.asarray(ups)
                angles = np.degrees(np.arccos(np.clip(ups @ initial_up, -1., 1.)))
                separations = np.degrees(np.arccos(np.clip(ups @ ups.T, -1., 1.)))
                np.fill_diagonal(separations, np.inf)
                nearest = float(np.min(separations))
                if token == "upside_down":
                    eligible = (angles > 90) & np.isclose(angles, np.max(angles), atol=1e-6, rtol=0)
                else:
                    distances = np.abs(angles - 90)
                    eligible = ((angles > 0) & (angles < 180) & (distances < nearest / 2)
                                & np.isclose(distances, np.min(distances), atol=1e-6, rtol=0))
                indices = np.flatnonzero(eligible)
                if not len(indices):
                    # Incomplete native proposals authorize only the literal
                    # geometry, never an arbitrary tilted result of goal staging.
                    return bool(abs(angle - targets[token]) <= tolerance)
                semantic_side = angle > 90 if token == "upside_down" else 0 < angle < 180
                for index in indices:
                    error = float(np.degrees(np.arccos(np.clip(np.dot(up, ups[index]), -1., 1.))))
                    limit = min(tolerance, float(np.min(separations[index])) / 2)
                    if semantic_side and error <= limit:
                        return True
                return False
            target_up = self._orientation_up(request)
            error = float(np.degrees(np.arccos(np.clip(np.dot(up, target_up), -1., 1.))))
            return bool(error <= tolerance)
        ''',
        '''
        def _orientation_check(self, prop, request, *, rotated=False, tolerance=8.0, signed=False):
            return self._orientation_matches(
                @QUATERNION@, self._orientation_reference(prop), request,
                rotated=rotated, tolerance=tolerance, signed=signed,
                poses=() if rotated else self._orientation_proposals(prop))
        ''',
        '''
        def _orientation_support(self, prop, surface):
            fraction = @SUPPORT@
            if fraction is None:
                return None
            fraction = float(fraction)
            if not np.isfinite(fraction) or not 0 <= fraction <= 1:
                raise ValueError("Native support fraction must be finite and in [0, 1]")
            return fraction
        ''',
        '''
        def _orientation_on(self, prop, surface):
            fraction = self._orientation_support(prop, surface)
            return bool(@CONTACT@ and fraction is not None and fraction >= 1 - 1e-6)
        ''',
        '''
        def _orientation_flat(self, prop, surface):
            poses = self._orientation_proposals(prop)
            if not poses:
                raise ValueError("Native flat initialization requires stable orientation proposals")
            position = np.asarray(@POSITION@, dtype=float)
            if position.shape != (3,) or not np.all(np.isfinite(position)):
                raise ValueError("Flat initialization requires a finite native position")
            position = position[:2].copy()
            measured = []
            for quat in poses:
                height = @HEIGHT@
                if height is None:
                    raise ValueError("Native flat initialization requires a collision-height binding")
                height = float(height)
                if not np.isfinite(height) or height <= 0:
                    raise ValueError("Native collision height must be finite and positive")
                measured.append(height)
            index = int(np.argmin(measured))
            quat = poses[index]
            @PLACE@
            @SETTLE@
            actual = self._orientation_quaternion(@QUATERNION@)
            orientation_ok = self._orientation_matches(actual, quat, quat)
            support_ok = self._orientation_on(prop, surface)
            evidence = {"collision_height": measured[index], "target_quaternion": quat.tolist(),
                        "quaternion": actual.tolist(), "orientation_ok": orientation_ok,
                        "support_ok": support_ok}
            if not orientation_ok or not support_ok:
                raise RuntimeError(f"Native flat initialization did not settle as requested: {evidence}")
            return evidence
        ''',
        '''
        def _orientation_place(self, prop, surface, request, *, rotated=False, settle=True, tolerance=8.0, signed=False):
            if not settle:
                raise ValueError("Orientation construction requires native settling")
            reference = self._orientation_reference(prop)
            poses = [] if rotated else self._orientation_proposals(prop)
            self._orientation_matches(reference, reference, request, rotated=rotated, poses=poses,
                                      tolerance=tolerance, signed=signed)
            position = np.asarray(@POSITION@, dtype=float)
            if position.shape != (3,) or not np.all(np.isfinite(position)):
                raise ValueError("Orientation placement requires a finite native position")
            position = position[:2].copy()
            candidates = []
            if rotated:
                turns = [float(request)] if signed else [float(request), -float(request)]
                for degrees in turns:
                    half = np.deg2rad(degrees % 360) / 2
                    yaw = np.array([np.cos(half), 0., 0., np.sin(half)])
                    quat = np.empty(4)
                    mujoco.mju_mulQuat(quat, yaw, reference)
                    candidates.append(quat)
            else:
                if not isinstance(request, str):
                    candidates.append(self._orientation_quaternion(request))
                candidates.extend(poses)
                if isinstance(request, str):
                    token = request.strip().lower().replace("-", "_").replace(" ", "_")
                    angle = np.pi if token == "upside_down" else np.pi / 2
                    for axis in ([1., 0., 0.], [-1., 0., 0.], [0., 1., 0.], [0., -1., 0.]):
                        turn = np.r_[np.cos(angle / 2), np.asarray(axis) * np.sin(angle / 2)]
                        quat = np.empty(4)
                        mujoco.mju_mulQuat(quat, turn, reference)
                        candidates.append(quat)
            tested, errors = [], []
            for candidate in candidates:
                quat = self._orientation_quaternion(candidate)
                if any(abs(float(np.dot(quat, previous))) > 1 - 1e-10 for previous in tested):
                    continue
                if not self._orientation_matches(quat, reference, request, rotated=rotated, poses=poses,
                                                 tolerance=tolerance, signed=signed):
                    continue
                tested.append(quat)
                try:
                    @PLACE@
                    @SETTLE@
                    orientation_ok = self._orientation_check(prop, request, rotated=rotated,
                                                             tolerance=tolerance, signed=signed)
                    support_ok = self._orientation_on(prop, surface)
                    if orientation_ok and support_ok:
                        return
                    errors.append(str({
                        "orientation_ok": orientation_ok, "support_ok": support_ok,
                        "quaternion": np.asarray(@QUATERNION@).tolist(),
                        "reference": reference.tolist(),
                        "support_fraction": self._orientation_support(prop, surface),
                        "direct_contact": bool(@CONTACT@),
                        "final_position": np.asarray(@POSITION@).tolist(),
                    }))
                except (ValueError, RuntimeError) as exc:
                    errors.append(str(exc))
            detail = errors[-1] if errors else "no native or geometric proposal matched the request"
            raise RuntimeError(f"No tested orientation satisfied {request!r} after native settling ({len(tested)} candidates): {detail}")
        ''',
    ]
    methods = []
    for template in templates:
        source = dedent(template).strip()
        for key, value in values.items():
            marker = f"@{key.upper()}@"
            lines = source.splitlines()
            source = "\n".join(
                line.replace(marker, indent(value, " " * (len(line) - len(line.lstrip()))).lstrip())
                if marker in line else line for line in lines)
        methods.append(source)
    return methods
