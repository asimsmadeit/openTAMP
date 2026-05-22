"""Per-run state shared across copied planning contexts."""


class AttemptState:
    """Mutable state for one planning attempt.

    OpenTAMP deep-copies planning contexts before sampler calls. Returning self
    from __deepcopy__ lets copied contexts share only this explicit attempt
    state while regular context fields remain copyable.
    """

    def __deepcopy__(self, memo):
        return self
