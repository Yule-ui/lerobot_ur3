"""Z-ERG-20C control through a Flexiv Parallel Program's global variables."""

import time
from typing import Any


ZERG_VARIABLES = (
    "zerg_cmd",
    "zerg_cmd_seq",
    "zerg_ack_seq",
    "zerg_result",
    "zerg_init",
    "zerg_motor",
    "zerg_state",
    "zerg_pos_hi",
    "zerg_pos_lo",
)

ZERG_RESULT_MESSAGES = {
    -1: "unsupported command",
    -2: "unable to open the flexiv_wib Modbus RTU port",
    -3: "invalid status or motor response from the gripper",
    -4: "gripper is not initialized",
    -5: "gripper is in a state that cannot accept a motion command",
    -6: "gripper motor is not enabled",
    -7: "motion cannot start from the current position (open fully before closing)",
    -8: "unable to set the gripper velocity profile",
    -9: "unable to set the gripper current profile",
    -10: "unable to send the target position",
    -11: "gripper did not reach its target before the program timeout",
    -12: "unable to read gripper completion status",
}


class ZergGlobalVariableGripper:
    """Use the deployed flexiv_wib/Modbus Parallel Program, never Modbus directly."""

    def __init__(self, robot: Any, timeout_s: float, poll_period_s: float):
        self.robot = robot
        self.timeout_s = timeout_s
        self.poll_period_s = poll_period_s

    @staticmethod
    def _as_int(variables: dict[str, Any], name: str) -> int:
        if name not in variables:
            raise RuntimeError(f"Z-ERG Parallel Program global variable '{name}' is missing.")
        value = variables[name]
        if isinstance(value, bool):
            return int(value)
        if isinstance(value, (int, float)):
            return int(value)
        raise TypeError(f"Z-ERG global variable '{name}' must be numeric, got {value!r}.")

    def get_state(self) -> dict[str, Any]:
        variables = self.robot.global_variables()
        if not isinstance(variables, dict):
            raise TypeError(f"RDK global_variables() returned {type(variables).__name__}, expected dict.")
        missing = [name for name in ZERG_VARIABLES if name not in variables]
        if missing:
            raise RuntimeError(f"Z-ERG Parallel Program globals are unavailable: {missing}")
        return {name: variables[name] for name in ZERG_VARIABLES}

    def _command(self, command: int) -> dict[str, Any]:
        state = self.get_state()
        sequence = self._as_int(state, "zerg_cmd_seq") + 1
        self.robot.SetGlobalVariables({"zerg_cmd": command, "zerg_cmd_seq": sequence})

        deadline = time.monotonic() + self.timeout_s
        while time.monotonic() < deadline:
            state = self.get_state()
            if self._as_int(state, "zerg_ack_seq") == sequence:
                result = self._as_int(state, "zerg_result")
                if result != 1:
                    description = ZERG_RESULT_MESSAGES.get(result, "unknown Parallel Program error")
                    raise RuntimeError(
                        f"Z-ERG command seq={sequence} failed: zerg_result={result} ({description})."
                    )
                return state
            time.sleep(self.poll_period_s)

        state = self.get_state()
        raise TimeoutError(
            f"Z-ERG command seq={sequence} timed out after {self.timeout_s:.1f}s "
            f"(ack={state['zerg_ack_seq']!r}, result={state['zerg_result']!r})."
        )

    def open(self) -> dict[str, Any]:
        return self._command(1)

    def close(self) -> dict[str, Any]:
        return self._command(2)
