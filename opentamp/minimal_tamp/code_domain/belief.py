"""Theory-of-mind belief state for the OpenTAMP code domain."""


class IntentHypothesis:
    """A single hypothesis about what the user wants fixed.

    Analogous to one particle in nav2D's belief array. Where a particle
    is (x, y) coordinates, a hypothesis is a structured guess about
    which files to change and what strategy to use.
    """

    def __init__(self, description, target_files, fix_strategy, confidence=1.0):
        self.description = description
        self.target_files = target_files if target_files is not None else []
        self.fix_strategy = fix_strategy
        self.confidence = confidence

    def __repr__(self):
        return (f"IntentHypothesis(strategy={self.fix_strategy!r}, "
                f"confidence={self.confidence:.3f}, "
                f"files={self.target_files})")


class IntentBelief:
    """Distribution over user intent hypotheses.

    Analogous to nav2D's particle filter:
      - Particles (N x 2 array)  ->  Hypotheses (list of IntentHypothesis)
      - Particle weight          ->  hypothesis.confidence
      - _update_belief()         ->  update_from_test_results()
      - CertainTargLoc.test()    ->  is_certain()
      - Collapse on observation  ->  boost on passing tests
    """

    def __init__(self, hypotheses=None):
        self.hypotheses = hypotheses if hypotheses is not None else []
        self.update_history = []

    def top_hypothesis(self):
        """Return the highest-confidence hypothesis, or None."""
        if not self.hypotheses:
            return None
        return max(self.hypotheses, key=lambda h: h.confidence)

    def is_certain(self, threshold=0.7):
        """Check if belief is concentrated on a single hypothesis."""
        if not self.hypotheses:
            return False
        sorted_h = sorted(
            self.hypotheses,
            key=lambda h: h.confidence,
            reverse=True,
        )
        top = sorted_h[0]
        if top.confidence < threshold:
            return False
        if len(sorted_h) > 1 and sorted_h[1].confidence > 0:
            return top.confidence / sorted_h[1].confidence >= 2.0
        return True

    def update_from_test_results(self, test_results, code_state):
        """Bayesian-style update from test outcomes."""
        if not self.hypotheses:
            return

        for h in self.hypotheses:
            for _, passed in test_results.items():
                if passed:
                    h.confidence *= 1.2
                else:
                    h.confidence *= 0.8

        self._normalize()
        self.update_history.append(
            ("test_update", dict(test_results),
             [h.confidence for h in self.hypotheses])
        )

    def update_from_llm_feedback(self, score, reason):
        """Update belief from LLM-as-judge evaluation."""
        top = self.top_hypothesis()
        if top is None or score is None:
            return

        if score >= 0.7:
            top.confidence *= 1.5
        elif score < 0.3:
            top.confidence *= 0.5
            for h in self.hypotheses:
                if h is not top:
                    h.confidence *= 1.3

        self._normalize()
        self.update_history.append(
            ("llm_feedback", score,
             [h.confidence for h in self.hypotheses])
        )

    def _normalize(self):
        """Normalize hypothesis confidences to sum to 1."""
        total = sum(h.confidence for h in self.hypotheses)
        if total > 0:
            for h in self.hypotheses:
                h.confidence /= total

    def __repr__(self):
        return (f"IntentBelief(n={len(self.hypotheses)}, "
                f"certain={self.is_certain()}, "
                f"top={self.top_hypothesis()})")
