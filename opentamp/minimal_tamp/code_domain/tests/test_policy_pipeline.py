"""Distillation dataset, training, evaluation, and policy-backend tests."""

import numpy as np

def _write_policy_trace(out_dir):
    from opentamp.minimal_tamp.core.sample_encoder import JSONLWriter

    out_dir.mkdir(parents=True, exist_ok=True)
    writer = JSONLWriter(out_dir / "events.jsonl")
    belief = {
        "confidence": 1.0,
        "num_hypotheses": 1,
        "certain": True,
        "top_strategy": "fix_logic",
    }
    writer.write({
        "task_id": "task-alpha",
        "action_name": "localize",
        "user_request": "Fix alpha parser",
        "belief": belief,
        "candidate_files": ["alpha.py", "beta.py"],
        "candidate_file_context": {
            "alpha.py": "def parse_alpha(): return 'broken'",
            "beta.py": "def parse_beta(): return 'ok'",
        },
        "fail_to_pass_tests": ["tests/test_alpha.py::test_parser"],
        "selected_file": "alpha.py",
        "selected_file_index": 0,
        "obs": np.zeros(72, dtype=np.float32),
    })
    writer.write({
        "task_id": "task-alpha",
        "action_name": "repair",
        "user_request": "Fix alpha parser",
        "belief": belief,
        "selected_file": "alpha.py",
        "strategy_label": "fix_logic",
        "patch_label": "--- a/alpha.py\n+++ b/alpha.py\n@@\n-    return 'broken'\n+    return 'fixed'\n",
        "outcome": {"patch_applied": True, "compile_observed": True, "compiles": True},
        "obs": np.zeros(72, dtype=np.float32),
    })
    writer.write({
        "task_id": "task-alpha",
        "action_name": "validate",
        "user_request": "Fix alpha parser",
        "belief": belief,
        "selected_file": "alpha.py",
        "all_tests_pass": True,
        "test_results": {"test_alpha": True},
        "outcome": {"all_tests_pass": True},
        "obs": np.zeros(72, dtype=np.float32),
    })
    writer.write({
        "task_id": "task-beta",
        "action_name": "localize",
        "user_request": "Fix beta parser",
        "belief": belief,
        "candidate_files": ["alpha.py", "beta.py"],
        "candidate_file_context": {
            "alpha.py": "def parse_alpha(): return 'ok'",
            "beta.py": "def parse_beta(): return 'broken'",
        },
        "fail_to_pass_tests": ["tests/test_beta.py::test_parser"],
        "selected_file": "beta.py",
        "selected_file_index": 1,
        "obs": np.ones(72, dtype=np.float32),
    })
    writer.write({
        "task_id": "task-beta",
        "action_name": "repair",
        "user_request": "Fix beta parser",
        "belief": {**belief, "top_strategy": "add_guard"},
        "selected_file": "beta.py",
        "strategy_label": "add_guard",
        "patch_label": "--- a/beta.py\n+++ b/beta.py\n@@\n-    return 'broken'\n+    return 'fixed'\n",
        "outcome": {"patch_applied": True, "compile_observed": True, "compiles": True},
        "obs": np.ones(72, dtype=np.float32),
    })
    writer.write({
        "task_id": "task-beta",
        "action_name": "validate",
        "user_request": "Fix beta parser",
        "belief": {**belief, "top_strategy": "add_guard"},
        "selected_file": "beta.py",
        "all_tests_pass": False,
        "test_results": {"test_beta": False},
        "outcome": {"all_tests_pass": False},
        "obs": np.ones(72, dtype=np.float32),
    })


def test_code_trace_dataset_extracts_file_selection_samples(tmp_path):
    """Trace dataset exposes stable file-ranking samples from JSONL events."""
    from opentamp.minimal_tamp.code_domain.dataset import (
        CodeDecisionFeatureBuilder,
        CodeTraceDataset,
    )

    _write_policy_trace(tmp_path)
    dataset = CodeTraceDataset.from_path(tmp_path)
    assert len(dataset.file_samples) == 2
    assert len(dataset.strategy_samples) == 2
    assert len(dataset.failure_samples) == 4
    assert dataset.task_ids == ["task-alpha", "task-beta"]
    assert dataset.file_samples[1].selected_file == "beta.py"
    assert dataset.file_samples[1].selected_file_index == 1

    builder = CodeDecisionFeatureBuilder(text_dim=8)
    features = builder.file_candidate_features(dataset.file_samples[0])
    assert features.shape == (2, 36)
    assert np.allclose(
        features,
        builder.file_candidate_features(dataset.file_samples[0]),
    )
    assert not np.allclose(features[0], features[1])
    split_datasets, split_ids = dataset.split_by_task_id(test_frac=0.5, seed=0)
    assert set(split_ids) == {"train", "validation", "test"}
    assert len(split_datasets["train"].task_ids) == 1
    assert len(split_datasets["test"].task_ids) == 1


def test_code_task_split_script_writes_fixed_train_and_heldout_files(tmp_path):
    """Split generator writes reproducible train and held-out task-id files."""
    from opentamp.minimal_tamp.code_domain.scripts.make_code_task_splits import (
        make_code_task_splits,
    )

    out_dir = tmp_path / "splits"
    manifest = make_code_task_splits(
        dataset="mock",
        split="test",
        limit=5,
        out=str(out_dir),
        seed=7,
        heldout_frac=0.2,
    )

    assert (out_dir / "train_task_ids.txt").exists()
    assert (out_dir / "heldout_task_ids.txt").exists()
    assert (out_dir / "task_split_manifest.json").exists()
    assert manifest["tasks_total"] == 5
    assert manifest["train_count"] == 4
    assert manifest["heldout_count"] == 1
    assert set(manifest["task_ids"]["train"]).isdisjoint(
        manifest["task_ids"]["heldout"]
    )


def test_train_and_evaluate_code_policy_scripts(tmp_path):
    """Offline file-selection policy trains and reports planner agreement."""
    from opentamp.minimal_tamp.code_domain.scripts.evaluate_code_policy import (
        evaluate_code_policy,
    )
    from opentamp.minimal_tamp.code_domain.scripts.train_code_policy import (
        train_code_policy,
    )

    data_dir = tmp_path / "trace"
    model_dir = tmp_path / "model"
    metrics_path = tmp_path / "eval" / "metrics.json"
    _write_policy_trace(data_dir)

    train_metrics = train_code_policy(
        data=str(data_dir),
        out=str(model_dir),
        epochs=60,
        lr=0.03,
        hidden_dim=16,
        text_dim=8,
        seed=0,
        test_frac=0.5,
    )
    eval_metrics = evaluate_code_policy(
        data=str(data_dir),
        model=str(model_dir),
        out=str(metrics_path),
        split="test",
    )

    assert (model_dir / "file_ranker.pt").exists()
    assert (model_dir / "strategy_classifier.pt").exists()
    assert (model_dir / "failure_classifier.pt").exists()
    assert (model_dir / "patch_bank.json").exists()
    assert (model_dir / "metrics.json").exists()
    assert metrics_path.exists()
    assert train_metrics["file_samples"] == 2
    assert train_metrics["failure_samples"] == 4
    assert train_metrics["patch_bank_size"] == 1
    assert train_metrics["policy_kind"] == "sha256_bag_of_words_baseline"
    assert train_metrics["metric_scope"] == "heldout_test_by_task_id"
    assert "strategy_classifier" in train_metrics["heads"]
    assert "failure_classifier" in train_metrics["heads"]
    assert "patch_retriever" in train_metrics["heads"]
    assert eval_metrics["file_samples"] == 1
    assert eval_metrics["metric_scope"] == "same_trace_test_by_task_id"
    assert 0.0 <= eval_metrics["planner_agreement_rate"] <= 1.0
    assert "strategy_classifier" in eval_metrics
    assert "failure_classifier" in eval_metrics
    assert "predictions" in eval_metrics


def test_train_code_policy_observation_only_ablation(tmp_path):
    """Observation-only training omits request/path/context/belief features."""
    from opentamp.minimal_tamp.code_domain.policy import load_file_ranker
    from opentamp.minimal_tamp.code_domain.scripts.train_code_policy import (
        train_code_policy,
    )

    data_dir = tmp_path / "trace"
    model_dir = tmp_path / "obs_model"
    _write_policy_trace(data_dir)

    metrics = train_code_policy(
        data=str(data_dir),
        out=str(model_dir),
        head="file",
        observation_only=True,
        epochs=5,
        hidden_dim=16,
        text_dim=8,
        seed=0,
        test_frac=0.5,
    )
    _, feature_builder, _ = load_file_ranker(model_dir)

    assert metrics["observation_only"] is True
    assert metrics["ablation"] == {"observation_only": True}
    assert feature_builder.observation_only is True
    assert feature_builder.feature_dim == 72


def test_train_code_policy_supports_individual_heads(tmp_path):
    """Each distillation head can be trained and saved independently."""
    from opentamp.minimal_tamp.code_domain.scripts.train_code_policy import (
        train_code_policy,
    )

    data_dir = tmp_path / "trace"
    _write_policy_trace(data_dir)

    file_dir = tmp_path / "file_model"
    file_metrics = train_code_policy(
        data=str(data_dir),
        out=str(file_dir),
        head="file",
        epochs=5,
        hidden_dim=16,
        text_dim=8,
        seed=0,
        test_frac=0.5,
    )
    assert (file_dir / "file_ranker.pt").exists()
    assert file_metrics["requested_head"] == "file"
    assert "file_random_top1_baseline" in file_metrics["file_ranker"]["test"]

    strategy_dir = tmp_path / "strategy_model"
    strategy_metrics = train_code_policy(
        data=str(data_dir),
        out=str(strategy_dir),
        head="strategy",
        epochs=5,
        hidden_dim=16,
        text_dim=8,
        seed=0,
        test_frac=0.5,
    )
    assert (strategy_dir / "strategy_classifier.pt").exists()
    assert (strategy_dir / "metrics.json").exists()
    assert strategy_metrics["requested_head"] == "strategy"
    assert "strategy_random_top1_baseline" in (
        strategy_metrics["strategy_classifier"]["test"]
    )

    retry_dir = tmp_path / "retry_model"
    retry_metrics = train_code_policy(
        data=str(data_dir),
        out=str(retry_dir),
        head="retry",
        epochs=5,
        hidden_dim=16,
        text_dim=8,
        seed=0,
        test_frac=0.5,
    )
    assert (retry_dir / "failure_classifier.pt").exists()
    assert (retry_dir / "retry_classifier.pt").exists()
    assert (retry_dir / "metrics.json").exists()
    assert retry_metrics["requested_head"] == "retry"
    assert "retry_random_top1_baseline" in (
        retry_metrics["failure_classifier"]["test"]
    )


def test_distilled_policy_rejects_patch_for_different_file():
    """Patch retrieval should not apply a trace patch to a different file."""
    from opentamp.minimal_tamp.code_domain.policy_backend import _record_targets_file

    assert _record_targets_file({
        "selected_file": "alpha.py",
        "patch": "--- a/alpha.py\n+++ b/alpha.py\n@@\n-pass\n+return 1\n",
    }, "alpha.py")
    assert not _record_targets_file({
        "selected_file": "alpha.py",
        "patch": "--- a/alpha.py\n+++ b/alpha.py\n@@\n-pass\n+return 1\n",
    }, "beta.py")
    assert not _record_targets_file({
        "selected_file": "alpha.py",
        "patch": "--- a/beta.py\n+++ b/beta.py\n@@\n-pass\n+return 1\n",
    }, "alpha.py")


def test_distilled_policy_backend_runs_mock_collection_without_llm(tmp_path):
    """A saved policy artifact can drive localize/repair without LLM calls."""
    from opentamp.minimal_tamp.code_domain.scripts.check_code_data import check_code_data
    from opentamp.minimal_tamp.code_domain.scripts.collect_code_data import collect_code_data
    from opentamp.minimal_tamp.code_domain.scripts.train_code_policy import (
        train_code_policy,
    )

    train_dir = tmp_path / "train_trace"
    model_dir = tmp_path / "policy_model"
    policy_run_dir = tmp_path / "policy_run"
    collect_code_data(
        dataset="mock",
        split="test",
        limit=2,
        out=str(train_dir),
        force=True,
        runner="direct",
        mock_llm=True,
        no_docker=True,
    )
    train_code_policy(
        data=str(train_dir),
        out=str(model_dir),
        epochs=5,
        hidden_dim=16,
        text_dim=8,
        seed=0,
        test_frac=0.5,
    )

    manifest = collect_code_data(
        dataset="mock",
        split="test",
        limit=1,
        out=str(policy_run_dir),
        force=True,
        runner="policy",
        no_docker=True,
        policy_model=str(model_dir),
    )
    report = check_code_data(policy_run_dir)

    assert manifest["inference_mode"] == "distilled_policy"
    assert manifest["runner"] == "policy"
    assert manifest["mock_llm"] is False
    assert manifest["tasks_solved"] == 1
    assert report["ok"] is True
    assert report["events_by_action"] == {
        "localize": 1,
        "repair": 1,
        "validate": 1,
    }


# ===================================================================
# Step 5: Experiment suite
# ===================================================================
