"""argparse types for paths that a tool reads: what is named on the command line has to be there.

With a mistyped path a tool finds nothing, and what it then prints or writes looks like a result.
"""
import argparse
import os


def file(path):
    if not os.path.isfile(path):
        raise argparse.ArgumentTypeError(f"there is no file {path}")
    return path


def directory(path):
    if not os.path.isdir(path):
        raise argparse.ArgumentTypeError(f"there is no directory {path}")
    return path


def state_root(path):
    """The directory in which the scheduler keeps a campaign."""
    if not os.path.isfile(os.path.join(path, "job_queue.json")):
        raise argparse.ArgumentTypeError(f"there is no job_queue.json in {path}")
    return path
