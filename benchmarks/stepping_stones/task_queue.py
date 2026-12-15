"""
The controller's submission loop for distwq tasks, shared by both jobs.

A :class:`TaskQueue` holds tasks not yet submitted and keeps a bounded number
of them running on the workers. When a task finishes, its callback runs on
the controller and may queue further tasks, for example a refit once every
fold of a group is in. A :class:`TaskBudget` caps the number of tasks a job
submits across all its sessions, so a job can stop early at a clean point and
continue on the next submission.
"""

import argparse
import logging
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

from distwq.future import FIRST_COMPLETED, wait

logger = logging.getLogger("stepping_stones.task_queue")


class TaskBudget:
    """
    How many more tasks a job may submit.

    Args:
        max_tasks: Total allowed; ``None`` for no limit.
    """

    def __init__(self, max_tasks: int | None = None) -> None:
        self.max_tasks = None if max_tasks is None else int(max_tasks)
        self.submitted = 0

    @property
    def exhausted(self) -> bool:
        return self.max_tasks is not None and self.submitted >= self.max_tasks

    def take(self) -> None:
        self.submitted += 1


@dataclass
class _Task:
    func: Callable
    args: tuple
    on_done: Callable
    on_error: Callable | None
    label: str


class TaskQueue:
    """
    Submit queued tasks to distwq workers, at most ``window`` at a time.

    Results are handled as they arrive, in completion order. A task whose
    function raises reports the exception to its ``on_error`` callback (or
    to the log when it has none) and the queue goes on with the others.

    Args:
        ctl: The distwq task controller of the current session.
        window: Most tasks in flight at once.
        budget: Shared cap on submitted tasks.
    """

    def __init__(self, ctl, window: int, budget: TaskBudget) -> None:
        self.ctl = ctl
        self.window = max(1, int(window))
        self.budget = budget
        self._queue: deque[_Task] = deque()
        self.stopped = False

    def push(
        self,
        func: Callable,
        args: tuple,
        on_done: Callable,
        on_error: Callable | None = None,
        *,
        label: str = "",
        front: bool = False,
    ) -> None:
        """
        Queue ``func(*args)``.

        Args:
            func: Module-level task function.
            args: Its arguments; they must be picklable.
            on_done: Called on the controller with the task's return value.
            on_error: Called on the controller with the task's exception.
            label: Name of the task in log messages.
            front: Queue ahead of the tasks already waiting.
        """
        task = _Task(func, tuple(args), on_done, on_error, label or func.__name__)
        if front:
            self._queue.appendleft(task)
        else:
            self._queue.append(task)

    def run(self) -> None:
        """
        Run until the queue is empty and every task has finished, or until
        the budget is spent. ``stopped`` then tells whether tasks were left
        unsubmitted.
        """
        pending: dict = {}
        order = 0
        while self._queue or pending:
            while self._queue and len(pending) < self.window:
                if self.budget.exhausted:
                    break
                task = self._queue.popleft()
                self.budget.take()
                pending[self.ctl.submit(task.func, *task.args)] = (order, task)
                order += 1
            if not pending:
                break
            done, _ = wait(list(pending), return_when=FIRST_COMPLETED)
            # Handle finished tasks in submission order, so callbacks run in
            # the same order whenever several finish together.
            for future in sorted(done, key=lambda f: pending[f][0]):
                _, task = pending.pop(future)
                try:
                    result = future.result()
                except Exception as exc:
                    if task.on_error is None:
                        logger.error("task %s failed: %r", task.label, exc)
                    else:
                        task.on_error(exc)
                else:
                    task.on_done(result)
        self.stopped = bool(self._queue)
        if self.stopped:
            logger.warning(
                "task budget of %d spent; %d tasks left for the next submission",
                self.budget.max_tasks,
                len(self._queue),
            )


def add_queue_options(parser: argparse.ArgumentParser) -> None:
    """
    Add ``--max-tasks`` and ``--window`` to a job's command line.
    """
    parser.add_argument(
        "--max-tasks",
        type=int,
        default=None,
        help="stop after submitting this many tasks; submit again to continue",
    )
    parser.add_argument(
        "--window",
        type=int,
        default=None,
        help="most tasks in flight (default: twice the number of workers)",
    )


def window_size(requested: int | None, n_workers: int) -> int:
    """
    The queue window: ``requested`` if given, else twice the workers, and
    at least 1.
    """
    if requested is not None:
        return max(1, int(requested))
    return max(1, 2 * int(n_workers))
