"""Errors reported to clients as ``{"type": class name, "msg": text}``.

The class names are part of the wire format.
"""


class OntologyError(Exception):
    """Base class for errors raised by the skill interface."""


class UnknownSkillError(OntologyError):
    """The requested skill id is not in the skill registry."""


class MissingPoolLabelsError(OntologyError):
    """The robot pose pool has no sample for any of a skill's labels."""


class SkillsConfigError(OntologyError):
    """The skill registry file is malformed."""
