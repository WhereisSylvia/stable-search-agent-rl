"""CPU regressions for the one-GPU deployment entry points."""

import subprocess
import sys
import unittest


class G00Tests(unittest.TestCase):
    def test_trainer_runs_exact_steps_and_saves_final_checkpoint(self):
        self._check("check_training_step_boundary")

    def test_retrieval_api_cpu_encoder_and_missing_faiss_neighbors(self):
        self._check("check_cpu_retrieval")

    def test_observation_cap_keeps_each_rows_real_prefix(self):
        self._check("check_observation_cap")

    def _check(self, helper):
        command = f"from {__name__} import {helper}; {helper}()"
        result = subprocess.run([sys.executable, "-B", "-c", command], capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


def check_training_step_boundary():
    from types import SimpleNamespace
    from unittest.mock import Mock, patch

    import numpy as np
    import torch
    from omegaconf import OmegaConf

    from verl import DataProto
    from verl.trainer.ppo import ray_trainer
    from verl.trainer.ppo.ray_trainer import RayPPOTrainer

    config = OmegaConf.load("verl/trainer/config/ppo_trainer.yaml")
    config.do_search = False
    config.algorithm.adv_estimator = "grpo"
    config.actor_rollout_ref.actor.use_kl_loss = True
    config.trainer.val_before_train = False
    config.trainer.val_after_train = False
    config.trainer.total_epochs = 5
    config.trainer.n_gpus_per_node = 1
    one = torch.ones((2, 1), dtype=torch.long)
    batch = {"input_ids": one, "attention_mask": one, "position_ids": one,
             "data_source": np.array(["hotpotqa"] * 2, dtype=object)}
    for steps in (1, 5):
        worker = SimpleNamespace(
            generate_sequences=lambda _: DataProto.from_dict(
                {"responses": one, "prompts": one, "attention_mask": one.expand(-1, 2).clone()}
            ),
            update_actor=Mock(return_value=DataProto(meta_info={"metrics": {"actor/optimizer_steps": 1}})),
        )
        config.trainer.save_freq = steps
        trainer = SimpleNamespace(
            config=config, tokenizer=None, logger=Mock(), val_reward_fn=Mock(),
            _validate=Mock(), actor_rollout_wg=worker, train_dataloader=[batch],
            _balance_batch=Mock(), _save_checkpoint=Mock(), use_critic=False, use_rm=False,
            use_reference_policy=False, reward_fn=lambda _: one.float(), total_training_steps=steps,
        )
        with patch.object(ray_trainer, "LLMGenerationManager"):
            RayPPOTrainer.fit(trainer)
        assert worker.update_actor.call_count == steps
        assert [call.kwargs["step"] for call in trainer.logger.log.call_args_list] == list(range(1, steps + 1))
        trainer._save_checkpoint.assert_called_once()
        trainer._validate.assert_not_called()


def check_cpu_retrieval():
    import sys
    from importlib.machinery import ModuleSpec
    from types import ModuleType, SimpleNamespace
    from unittest.mock import Mock, patch

    import numpy as np
    import torch
    from fastapi import HTTPException

    index = SimpleNamespace(ntotal=1, search=lambda _emb, k: (np.array([[1., -1.]]), np.array([[0, -1]])))
    fake_faiss = ModuleType("faiss")
    fake_faiss.__spec__ = ModuleSpec("faiss", loader=None)
    fake_faiss.read_index = lambda _: index
    sys.modules["faiss"] = fake_faiss
    from search_r1.search import retrieval_server as server

    model = Mock()
    model.return_value = SimpleNamespace(pooler_output=None, last_hidden_state=torch.tensor([[[1., 2.]]]))
    tokenizer = Mock(return_value={"input_ids": torch.ones((1, 1), dtype=torch.long),
                                   "attention_mask": torch.ones((1, 1), dtype=torch.long)})
    with patch.object(server, "load_model", return_value=(model, tokenizer)):
        encoder = server.Encoder("e5", "fixture", "mean", 256, False, device="cpu")
        np.testing.assert_allclose(encoder.encode(["Wikipedia"]), [[1 / np.sqrt(5), 2 / np.sqrt(5)]])
        assert model.call_args.kwargs["input_ids"].device.type == "cpu"

    config = server.Config(retrieval_method="e5", faiss_gpu=False, retrieval_encoder_device="cpu")
    document = {"id": "0", "contents": "example"}
    with patch.object(server, "load_corpus", return_value=[document]), patch.object(server, "Encoder", return_value=encoder):
        retriever = server.DenseRetriever(config)
    with patch.object(server, "config", config, create=True), patch.object(server, "retriever", retriever, create=True):
        for scores, expected in ((True, {"document": document, "score": 1.}), (False, document)):
            request = server.QueryRequest(queries=["q"], topk=2, return_scores=scores)
            assert server.retrieve_endpoint(request) == {"result": [[expected]]}
        try:
            server.retrieve_endpoint(server.QueryRequest(queries=["q"], topk=0))
        except HTTPException as error:
            assert error.status_code == 422
        else:
            raise AssertionError("topk=0 was accepted")


def check_observation_cap():
    from search_r1.llm_agent.generation import GenerationConfig, LLMGenerationManager
    from tests.stable_search.test_search_action_mask import make_fast_tokenizer

    tokenizer = make_fast_tokenizer()
    tokenizer.padding_side = "left"
    manager = LLMGenerationManager(tokenizer, None, GenerationConfig(2, 8, 32, 8, 4, 1))
    result = manager._process_next_obs(["abcdefgh", "xy"])
    assert tokenizer.batch_decode(result, skip_special_tokens=True) == ["abcd", "xy"]
