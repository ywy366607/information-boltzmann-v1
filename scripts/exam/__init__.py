"""Shared exam for MengLi bodies: fact ledger, membrane, world, runner and checkers.

Layering (one direction only): ledger <- membrane <- world <- runner.  Bodies
never import this package's internals; they run in their own process and talk
to the runner through ``body_host``.  See docs/information_boltzmann/
EXAM_AND_CURRICULUM.md for the specification.
"""
