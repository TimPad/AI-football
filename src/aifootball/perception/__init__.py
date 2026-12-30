"""Shared defaults for fresh tracking runs and the offline processor."""

DEFAULT_IDENTITY_VERSION = 'v54'
IDENTITY_VERSIONS = tuple(f'v{i}' for i in range(31, 55))
INTERVAL_ROLE_VERSIONS = frozenset({'v47', 'v48', 'v49', 'v50', 'v51', 'v52', 'v53', 'v54'})
