"""Persisted versions of shared revision learning and their introduction points."""
from enum import IntEnum


class Revision(IntEnum):
    OFF = 0
    TRAINING = 1
    SHARED_ACQUISITION = 2
    ACQUISITION_FUTURE = 3
    OPEN_APPLICATIONS = 4
    RESPONSE_DISTINCTIONS = 5
    GOAL_COMPOSITION = 6
    FORWARD_ADAPTATION = 7
    SELECTIVE_INHERITANCE = 8
    VERSIONED_SUPPORT = 9
    FAMILY_SUPPORT = 10
    GROUNDED_BINDINGS = 11
    LAW_CONSOLIDATION = 12
    FAMILY_PROBE = 13
    OPERATOR_GEOMETRY = 14
    THREE_TIER = 15
    RESPONSE_WRITE = 16
    VALIDATED_READ = 17
    CHOICE_CONTRAST = 18
    EARLIER_CONTRAST = 19
    RECIPIENT_FAMILY_USE = 20
    OPERATOR_ENVELOPE = 21
    FAMILY_REOPEN = 22
    ACTIVE_SECOND_CONTACT = 23
    GENERATIVE_DISCOVERY = 24



SUPPORTED_REVISIONS = range(Revision.TRAINING, Revision.GENERATIVE_DISCOVERY + 1)


def revision_of(body) -> int:
    """Resolve the restored version on an engine or a model without mutating either."""
    schema = getattr(body, 'shared_revision_learning_schema', None)
    if schema is None:
        schema = getattr(body, '_shared_revision_learning_schema', None)
    return int(schema or 0)


def inherited_model_revision(model) -> int:
    """Resolve model-only relation reads that can inherit their active owner."""
    schema = getattr(model, '_shared_revision_learning_schema', None)
    if schema is not None:
        return int(schema)
    owner = getattr(model, '_epistemic_value_engine', None) or getattr(
        getattr(model, '_causal_archive', None), 'engine', None)
    return revision_of(owner)


def issued_revision(record, engine) -> int:
    """Older records inherit the restored rule, newer ones keep their issued rule."""
    schema = record.get('issued_revision')
    return revision_of(engine) if schema is None else int(schema)
