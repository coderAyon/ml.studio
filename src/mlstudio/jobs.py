"""Cooperative cancellation for local worker operations."""
from contextvars import ContextVar
from threading import Event


class JobCancelled(Exception):
    """The user requested cancellation at a safe stopping point."""


_active_cancel = ContextVar('mlstudio_cancel', default=None)


def checkpoint():
    cancel = _active_cancel.get()
    if cancel is not None and cancel.is_set():
        raise JobCancelled()


def run_cancellable(function, cancel: Event):
    context = _active_cancel.set(cancel)
    try:
        checkpoint()
        value = function()
        checkpoint()
        return value
    finally:
        _active_cancel.reset(context)
