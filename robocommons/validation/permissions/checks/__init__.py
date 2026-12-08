"""Static shell, path and URL checks run before sandbox spawn.

Each is independent; :func:`robocommons.validation.permissions.prefilter_chain`
combines them. The sandbox's runtime limits remain the real defence.
"""
from robocommons.validation.permissions.checks.shell import CheckResult, check as shell_check
from robocommons.validation.permissions.checks.path import check as path_check
from robocommons.validation.permissions.checks.url import check as url_check

__all__ = ["CheckResult", "shell_check", "path_check", "url_check"]
