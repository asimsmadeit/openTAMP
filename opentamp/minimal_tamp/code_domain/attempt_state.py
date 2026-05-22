"""Per-run attempt state for code-domain samplers."""

from opentamp.minimal_tamp.core.attempt_state import AttemptState


class CodeAttemptState(AttemptState):
    """Sampler outputs and retry memory for one code-domain planning run."""

    def __init__(self):
        self.selected_filename_by_param = {}
        self.sampled_patch_by_param = {}
        self.tried_files = set()
        self.previous_patches = []
        self.patch_failures = []
        self.candidate_files = []
        self.candidate_file_context = {}
        self.artifact_ids = {}

    def reset(self):
        self.selected_filename_by_param.clear()
        self.sampled_patch_by_param.clear()
        self.tried_files.clear()
        self.previous_patches.clear()
        self.patch_failures.clear()
        self.candidate_files.clear()
        self.candidate_file_context.clear()
        self.artifact_ids.clear()

    def record_filename(self, param_name, filename):
        self.selected_filename_by_param[param_name] = filename
        self.tried_files.add(filename)

    def get_filename(self, param_name):
        return self.selected_filename_by_param.get(param_name)

    def clear_filenames(self):
        self.selected_filename_by_param.clear()

    def record_patch(self, param_name, patch, artifact_id=None):
        self.sampled_patch_by_param[param_name] = patch
        self.previous_patches.append(patch)
        if artifact_id is not None:
            self.record_artifact(f"patch:{param_name}", artifact_id)
            self.record_artifact("repair_patch", artifact_id)

    def record_patch_failure(self, patch, validation, artifact_id=None):
        if patch:
            self.previous_patches.append(patch)
        self.patch_failures.append(dict(validation or {}))
        if artifact_id is not None:
            self.record_artifact("patch_validation_failure", artifact_id)

    def get_patch(self, param_name):
        return self.sampled_patch_by_param.get(param_name)

    def has_patch(self):
        return bool(self.sampled_patch_by_param)

    def clear_patches(self):
        self.sampled_patch_by_param.clear()

    def record_candidate_files(self, candidates):
        self.candidate_files = list(candidates or [])

    def record_candidate_file_context(self, context_by_file):
        self.candidate_file_context = dict(context_by_file or {})

    def record_artifact(self, key, artifact_id):
        self.artifact_ids[key] = artifact_id

    def get_artifact(self, key):
        return self.artifact_ids.get(key)
