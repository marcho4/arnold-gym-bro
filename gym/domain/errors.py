"""Rule violations. Messages are written for the user and safe to show as is."""


class DomainError(ValueError):
    """A request the journal rules do not allow."""
