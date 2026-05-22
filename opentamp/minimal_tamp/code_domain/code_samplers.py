"""Public sampler facade for the OpenTAMP code domain.

The JSON domain spec imports this module directly to find the three sampler
entrypoints. The actual implementation lives in ``localize_samplers``,
``repair_samplers``, and ``sampler_common``; tests and new callers should
import private helpers from those modules directly rather than through this
facade.

The private ``_``-prefixed re-exports below remain available only so existing
tests continue to pass during the migration; they are not part of the public
API and may be removed without notice.
"""

from opentamp.minimal_tamp.code_domain.localize_samplers import (
    _build_localization_context,
    _candidate_file_context,
    _format_localize_sampler_prompt,
    _important_tokens,
    _localization_score,
    _localization_test_names,
    _match_reason,
    _merge_localization_candidates,
    localize_sampler,
)
from opentamp.minimal_tamp.code_domain.repair_samplers import (
    _build_repair_context,
    _compact_execution_record,
    _exact_identifiers,
    _failing_test_records,
    _format_repair_sampler_prompt,
    _has_post_patch_failure,
    _maybe_analyze_failure,
    _related_identifier_snippets,
    _repair_evidence_text,
    _repair_test_names,
    _snippet_for_symbol,
    _test_method_name,
    _test_path_for_name,
    _test_source_snippets,
    _unittest_label_match,
    _valid_repair_target,
    repair_sampler,
)
from opentamp.minimal_tamp.code_domain.sampler_common import (
    SKIP_DIRS,
    SOURCE_SUFFIXES,
    STOPWORDS,
    get_sampled_filename,
    get_sampled_patch,
    reset_sampler_cache,
    validate_sampler,
    _apply_belief_to_request,
    _contains_identifier_assignment,
    _first_param_of_type,
    _float_confidence,
    _get_attempt_state,
    _get_backend,
    _head_text,
    _is_test_path,
    _matched_excerpt,
    _passthrough_param_dict,
    _pick_untried_candidate,
    _read_file_from_repo,
    _source_files,
    _store_artifact,
    _tail_text,
    _task_id,
)


# Public API. Anything not listed here is implementation detail and may
# move or be removed. New callers should import private helpers from
# ``localize_samplers``, ``repair_samplers``, or ``sampler_common``.
__all__ = [
    "localize_sampler",
    "repair_sampler",
    "validate_sampler",
    "reset_sampler_cache",
    "get_sampled_filename",
    "get_sampled_patch",
]
