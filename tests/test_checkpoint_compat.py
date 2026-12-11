"""Verify existing trained checkpoints load and execute deterministic inference."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT, ROOT / "environment", ROOT / "agent"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from baselines.external_rl.trainer import ExternalTrainer
from data_models import POOL_D
from dynamic_event_manager import DynamicEventManager
from dynamic_validator import load_dynamic_orders_and_events
from experiments.ablations.single_actor.train_single_actor import load_single_actor_trainer
from hppo_trainer import HPPOTrainer
from scope_selector import DEFAULT_SCOPE_MODE


class CheckpointCompatibilityTests(unittest.TestCase):
    def test_existing_checkpoints_load_and_infer(self) -> None:
        val_file = ROOT / "data" / "dynamic_scenarios" / "stage1" / "val" / "scenario_val_000.xlsx"
        if not val_file.is_file():
            self.skipTest("Validation scenario not present.")

        init_orders, events = load_dynamic_orders_and_events(str(val_file), "Sheet1")
        all_orders = [*init_orders, *(ev.order for ev in events)]

        main_ckpt = ROOT / "result" / "主算法" / "stage1" / "seed_1" / "stage1_best.pt"
        if main_ckpt.is_file():
            trainer = HPPOTrainer(orders=all_orders, pool_type=POOL_D, device=torch.device("cpu"))
            trainer.load_checkpoint(str(main_ckpt), load_optimizer=False)
            mgr = DynamicEventManager(POOL_D, init_orders, events, instance_name="Sheet1", formal_mode=True, scope_mode=DEFAULT_SCOPE_MODE)
            with torch.inference_mode():
                decisions = trainer.collect_dynamic_episode(mgr, deterministic=True, clear_buffer=False, record_rollout=False)
            self.assertEqual(len(decisions), len(events))
            self.assertTrue(all(d.committed for d in decisions))
            self.assertGreater(float(mgr.current_solution.makespan), 0.0)

        sa_ckpt = ROOT / "result" / "消融实验" / "stage1" / "seed_1" / "stage1_best.pt"
        if sa_ckpt.is_file():
            sa_trainer = load_single_actor_trainer(sa_ckpt, all_orders, device=torch.device("cpu"))
            mgr = DynamicEventManager(POOL_D, init_orders, events, instance_name="Sheet1", formal_mode=True, scope_mode=DEFAULT_SCOPE_MODE)
            with torch.inference_mode():
                decisions = sa_trainer.collect_dynamic_episode(mgr, deterministic=True, clear_buffer=False, record_rollout=False)
            self.assertEqual(len(decisions), len(events))
            self.assertTrue(all(d.committed for d in decisions))
            self.assertGreater(float(mgr.current_solution.makespan), 0.0)

        ext_ckpt = ROOT / "result" / "external_rl" / "am_a2c" / "stage1" / "seed_1" / "best.pt"
        if ext_ckpt.is_file():
            ext_trainer, _ = ExternalTrainer.load(ext_ckpt, device="cpu")
            mgr = DynamicEventManager(POOL_D, init_orders, events, instance_name="Sheet1", formal_mode=True, scope_mode=DEFAULT_SCOPE_MODE)
            with torch.inference_mode():
                decisions = ext_trainer.collect_dynamic_episode(mgr, deterministic=True, record_rollout=False)
            self.assertEqual(len(decisions), len(events))
            self.assertTrue(all(d.committed for d in decisions))
            self.assertGreater(float(mgr.current_solution.makespan), 0.0)


if __name__ == "__main__":
    unittest.main()
