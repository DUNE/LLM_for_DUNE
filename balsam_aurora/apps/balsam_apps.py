"""Balsam definitions; deliberately not registered until paths are configured.

To be integrated with installed Balsam API after checking command-template
parameter interpolation and ensuring code is importable on compute nodes.
"""
from balsam.api import ApplicationDefinition

class AskDUNEDocDB(ApplicationDefinition):
    site = 'AskDUNE_Aurora'
    command_template = "echo 'Not configured: do not submit' >&2; exit 64"

class AskDUNEIndico(ApplicationDefinition):
    site = 'AskDUNE_Aurora'
    command_template = "echo 'Not configured: do not submit' >&2; exit 64"
