"""Read-only browser replay of verified, held-out NASA FD001 trajectories."""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from faultwatch.data import CYCLE, ENGINE, read_fd001_telemetry, read_test_rul, verify_fd001

REPLAY_DATA_ENV = "FAULTWATCH_FD001_DIR"


@dataclass(frozen=True)
class ReplayDataset:
    trajectories: dict[int, pd.DataFrame]
    failure_cycles: dict[int, int]

    @classmethod
    def load(cls, directory: Path) -> "ReplayDataset":
        telemetry_file = "test_FD001.txt"
        labels_file = "RUL_FD001.txt"
        verify_fd001(directory, telemetry_file)
        frame = read_fd001_telemetry(directory / telemetry_file)
        trajectories = {engine: rows for engine, rows in frame.groupby(ENGINE, sort=True)}
        failure_cycles = {}
        if (directory / labels_file).is_file():
            verify_fd001(directory, labels_file)
            endpoint_rul = read_test_rul(directory / labels_file)
            # NASA supplies RUL at the last recorded cycle. Earlier labels count back from it.
            failure_cycles = {
                engine: int(trajectory[CYCLE].iat[-1] + endpoint_rul.at[engine])
                for engine, trajectory in trajectories.items()
            }
        return cls(trajectories, failure_cycles)
