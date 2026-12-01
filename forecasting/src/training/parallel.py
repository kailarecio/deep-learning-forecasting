"""Run independent single-threaded jobs (network trainings, bandit runs) in parallel processes."""
import multiprocessing as mp
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any


def _init_worker() -> None:
    import torch
    torch.set_num_threads(1)


def run_parallel(fn: Callable, jobs: dict[Any, tuple], n_workers: int) -> Iterator[tuple[Any, Any]]:
    """
    Call fn(*args) for every job, n_workers processes at a time; yields (key, result) as jobs finish.

    fn must be a module-level function (spawned processes import it). With n_workers <= 1 the jobs run in this process,
    which is easier to debug.
    """
    if n_workers <= 1 or len(jobs) <= 1:
        for key, args in jobs.items():
            yield key, fn(*args)
        return
    with ProcessPoolExecutor(max_workers=min(n_workers, len(jobs)), mp_context=mp.get_context('spawn'),
                             initializer=_init_worker) as pool:
        futures = {pool.submit(fn, *args): key for key, args in jobs.items()}
        for future in as_completed(futures):
            yield futures[future], future.result()
