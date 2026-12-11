"""Core regression tests for environment, HGNN, PPO, and training lifecycle."""
from __future__ import annotations

import copy
import json
import random
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT, ROOT / "environment", ROOT / "agent"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from data_models import Batch, GlobalResult, Machine, Order, MACHINE_CONFIGS, POOL_D, allocate_uid  # noqa: E402
from decoder import decode_machine, full_decode  # noqa: E402
from solution_lifecycle import create_empty_solution, validate_solution  # noqa: E402
from atomic_transaction import OptionTransaction  # noqa: E402
from batch_hgnn import PCBBatchHGNN  # noqa: E402
from critics import SharedValueCritic  # noqa: E402
from graph_builder import PCBGraphBuilder  # noqa: E402
from reward import compute_micro_step_reward  # noqa: E402
from rollout_buffer import ManagerRolloutBuffer, WorkerRolloutBuffer  # noqa: E402
from scope_selector import _waterfill_lower_bound  # noqa: E402
from worker_policy import WorkerPolicy  # noqa: E402
from manager_policy import ManagerPolicy  # noqa: E402
from baselines.baseline_config import BaselineConfig  # noqa: E402
from baselines.baseline_runtime import run_rule_scenario  # noqa: E402
from baselines.baseline_statistics import aggregate_reports  # noqa: E402
from baselines.unified_evaluator import evaluate as unified_evaluate  # noqa: E402
from baselines.external_rl.trainer import Config as ExtConfig, ExternalTrainer  # noqa: E402
from baselines.external_rl.evolution import teach_event  # noqa: E402
from baselines.external_rl.run import manager_for  # noqa: E402
from experiments.ablations.ablation_common import compute_perturbation_metrics  # noqa: E402


def _make_order(oid: str, q: int = 6, s: int = 3, n: int = 4400, grade: str = "S/A/B/C") -> Order:
    from eligibility_builder import build_eligible_machines
    import math
    w = math.ceil(q / s)
    o = Order(
        order_id=oid,
        process_type="钻孔",
        Q=q,
        S=s,
        W=w,
        N=n,
        efficiency=220.0,
        H=1500,
        raw_machine_grade=grade,
    )
    o.eligible_machines = build_eligible_machines(o, strict=True)
    return o


class CoreRegressionsTest(unittest.TestCase):
    def test_dataset_zero_cross_split_leakage_and_distinct_factor_cells(self):
        manifest = json.loads(
            (ROOT / "data" / "dynamic_scenarios" / "dataset_manifest.json").read_text(encoding="utf-8")
        )
        audit = manifest["leakage_audit"]
        self.assertEqual(audit["authentic_drill_lots"], 94)
        self.assertEqual(audit["excluded_backdrill_lots"], 6)
        self.assertEqual(audit["cross_split_shared_models"], 0)
        self.assertEqual(audit["cross_split_shared_source_uids"], 0)
        self.assertEqual(audit["cross_split_shared_physical_tuples"], 0)



    def test_decoder_auto_freeze_does_not_freeze_displaced_post_event_batches(self):
        o1 = _make_order("ORD1", q=6, s=3, n=4400)
        o2 = _make_order("ORD2", q=6, s=3, n=4400)
        orders = {"ORD1": o1, "ORD2": o2}
        sol = create_empty_solution(POOL_D)
        b1 = Batch("ORD1", allocate_uid(), 2, "D4")
        b2 = Batch("ORD2", allocate_uid(), 2, "D4")
        sol.machine_queues["D4"].append(b1)
        sol.machine_queues["D4"].append(b2)
        full_decode(sol, orders)

        # Shift event time well past b1 start, leaving b2 starting after event_time=10.0.
        # Then move b2 AFTER a newly delayed batch that finishes at t=200 > event_time;
        # auto-freeze must NOT wrongly freeze b2 just because its stale start_time - s <= event_time.
        sol.machine_queues["D4"].batches[1].start_time = 15.0
        sol.machine_queues["D4"].batches[1].finish_time = 35.0
        b0 = Batch("ORD1", allocate_uid(), 2, "D4")
        b0.start_time = 2.0
        b0.finish_time = 200.0
        sol.machine_queues["D4"].insert_at(0, b0)
        m_d4 = Machine(**next(c for c in MACHINE_CONFIGS if c["machine_id"] == "D4"))
        end_t = decode_machine(sol.machine_queues["D4"], orders, m_d4, event_time=10.0, frozen_uids=None)
        self.assertGreater(sol.machine_queues["D4"].batches[2].start_time, 200.0)
        self.assertAlmostEqual(end_t, sol.machine_queues["D4"].batches[-1].finish_time, places=5)

    def test_machine_queue_invalidates_prefix_cache_and_global_result_single_pool(self):
        sol = create_empty_solution(POOL_D)
        q = sol.machine_queues["D4"]
        b1 = Batch("O1", allocate_uid(), 1, "D4")
        b2 = Batch("O2", allocate_uid(), 1, "D4")
        q.append(b1)
        q.prefix_cache = [50.0]
        q.insert_at(0, b2)
        self.assertEqual(q.prefix_cache, [])
        gres = GlobalResult(solution_D=sol, makespan_D=123.4)
        self.assertAlmostEqual(gres.global_makespan, 123.4)

    def test_validate_solution_rejects_mismatched_machine_id(self):
        o1 = _make_order("ORD1", q=2, s=2, n=2200)
        sol = create_empty_solution(POOL_D)
        b = Batch("ORD1", allocate_uid(), 1, "D5")
        sol.machine_queues["D4"].append(b)
        valid, errs = validate_solution(sol, {"ORD1": o1}, raise_exception=False, verify_time_recurrence=False)
        self.assertFalse(valid)
        self.assertTrue(any("队列归属冲突" in e for e in errs))

    def test_micro_reward_clamps_non_positive(self):
        r_light = compute_micro_step_reward(predicted_machine_cmax=20.0, pool_mean_cmax=100.0, current_actor_makespan=120.0)
        self.assertEqual(r_light, 0.0)
        r_heavy = compute_micro_step_reward(predicted_machine_cmax=150.0, pool_mean_cmax=100.0, current_actor_makespan=150.0)
        self.assertLess(r_heavy, 0.0)

    def test_waterfill_continuity_and_option_transaction_demand_conservation(self):
        self.assertAlmostEqual(_waterfill_lower_bound([10.0, 50.0], 0.0), 10.0)
        self.assertAlmostEqual(_waterfill_lower_bound([10.0, 50.0], 5.0), 15.0)

        o1 = _make_order("ORD1", q=6, s=3)
        sol = create_empty_solution(POOL_D)
        tx = OptionTransaction(sol, o1, (1, 1), {"ORD1": o1})
        self.assertTrue(tx.step_assign("D4", 0))
        ok, errs = tx.validate_snapshot_integrity()
        self.assertFalse(ok)
        self.assertTrue(any("需求不守恒" in e for e in errs))

    def test_hgnn_directional_precedence_and_worker_1d_validation(self):
        o1 = _make_order("ORD1", q=6, s=3)
        o2 = _make_order("ORD2", q=6, s=3)
        orders = [o1, o2]
        sol = create_empty_solution(POOL_D)
        b1 = Batch("ORD1", allocate_uid(), 2, "D4")
        b2 = Batch("ORD2", allocate_uid(), 2, "D4")
        sol.machine_queues["D4"].append(b1)
        sol.machine_queues["D4"].append(b2)
        full_decode(sol, {o.order_id: o for o in orders})

        gb = PCBGraphBuilder(orders=orders, pool_type=POOL_D)
        g_empty = PCBGraphBuilder(orders=[], pool_type=POOL_D)
        self.assertEqual(g_empty._static_order_features_base.shape, (0, 10))

        hgnn = PCBBatchHGNN(d_h=16)
        self.assertIsNot(hgnn.w_subbatch_precedence, hgnn.w_subbatch_follows)
        self.assertIsNot(hgnn.w_machine_slot, hgnn.w_slot_to_machine)

        graph = gb.build_graph(
            solution=sol,
            current_frontier_idx=0,
            active_sub_batches=[b1, b2, Batch("ORD1", allocate_uid(), 2, "")],
            current_sub_batch_idx=2,
            candidate_templates=[(2,), (1, 1)],
            template_mask={(2,): 1, (1, 1): 1},
            stage="placement",
        )
        embs, g_out = hgnn(graph)
        self.assertEqual(g_out.shape, (1, 32))

        mp = ManagerPolicy(d_g=32, d_order=16, d_template_node=16, d_hidden=16)
        dist_m, _ = mp(g_out.squeeze(0), embs["order"][0], embs["template"], [(2,), (1, 1)], {(2,): 1, (1, 1): 1}, 2)
        self.assertEqual(dist_m.probs.shape, (2,))

        wp = WorkerPolicy(d_batch=16, d_slot=16, d_hidden=16)
        with self.assertRaises(ValueError):
            wp(embs["subbatch"][0], embs["slot"], [("D4", 0)], [("D4", 0)])

        critic = SharedValueCritic(d_g=32, d_order=16, d_batch=16, d_hidden=16, dual_heads=True)
        val = critic(g_out.squeeze(0), embs["order"][0], None)
        self.assertEqual(val.shape, (1, 1))

    def test_rollout_failure_penalty_avoids_positive_advantage_trap(self):
        mbuf = ManagerRolloutBuffer(gamma=1.0, gae_lambda=0.95)
        wbuf = WorkerRolloutBuffer(gamma=1.0, gae_lambda=0.95)
        g = torch.zeros(1, 4)
        ho = torch.zeros(1, 2)
        mbuf.add(g, ho, [(1,)], {(1,): 1}, 1, 0, reward=-2.0, tau=1, log_prob=torch.tensor(0.0), value=torch.tensor(-10.0), done=False)
        mbuf.mark_last_done(terminal_penalty=-25.0)
        mbuf.compute_returns_and_advantages()
        self.assertLess(mbuf.advantages[0], 0.0)

        wbuf.record_temporary_step(torch.zeros(1, 2), torch.zeros(1, 2), [("D4", 0)], [("D4", 0)], 0, -1.0, torch.tensor(0.0), torch.tensor(-8.0), g, ho)
        wbuf.commit_transaction(done=False, terminal_reward=0.0)
        wbuf.mark_last_done(terminal_penalty=-20.0)
        wbuf.compute_returns_and_advantages()
        self.assertLess(wbuf.advantages[0], 0.0)

    def test_perturbation_metrics_tracks_resplit_old_orders(self):
        init_sol = create_empty_solution(POOL_D)
        b_orig = Batch("ORD1", allocate_uid(), 3, "D4")
        b_orig.start_time = 10.0
        b_orig.finish_time = 50.0
        init_sol.machine_queues["D4"].append(b_orig)

        final_sol = create_empty_solution(POOL_D)
        b_new1 = Batch("ORD1", allocate_uid(), 2, "D5")
        b_new1.start_time = 25.0
        b_new1.finish_time = 65.0
        b_new2 = Batch("ORD1", allocate_uid(), 1, "D6")
        b_new2.start_time = 40.0
        b_new2.finish_time = 80.0
        final_sol.machine_queues["D5"].append(b_new1)
        final_sol.machine_queues["D6"].append(b_new2)

        moved, reassigned, _, mean_dev, total_delay = compute_perturbation_metrics(
            init_sol, final_sol, {b_orig.u_id}
        )
        self.assertGreaterEqual(moved, 2)
        self.assertGreaterEqual(reassigned, 2)
        self.assertGreater(mean_dev, 0.0)
        self.assertGreater(total_delay, 0.0)

    def test_ect_rule_is_non_pathological_on_stage3_scenario(self):
        cfg = BaselineConfig(create_output_dirs=False)
        path = str(ROOT / "data" / "dynamic_scenarios" / "stage3" / "test" / "scenario_test_004.xlsx")
        res_ect = run_rule_scenario(path, "ECT", cfg)
        res_spt = run_rule_scenario(path, "SPT", cfg)
        self.assertTrue(res_ect.completed)
        self.assertTrue(res_spt.completed)
        # Machine-completion ECT must stay competitive relative to SPT.
        self.assertLess(float(res_ect.final_cmax), 1.25 * float(res_spt.final_cmax))

    def test_etdqn_large_margin_avoids_q_inversion_under_negative_return(self):
        random.seed(1)
        torch.manual_seed(1)
        t = ExternalTrainer("etdqn", ExtConfig(ga_population=2, ga_generations=1, updates=8), device="cpu")
        sc_path = ROOT / "data" / "dynamic_scenarios" / "stage1" / "train" / "scenario_train_000.xlsx"
        m = manager_for(sc_path, 1)
        teach_event(t, m)
        self.assertTrue(t.replay)
        sample_r = next(r for r, _ in t.replay if sum(x == x for x in [0]) and (r["role"] == "placement" and len(r["valid_slots"]) > 1 or r["role"] == "split" and sum(r["mask"].values()) > 1))
        t.replay = [(sample_r, None)]
        for _ in range(4):
            t.update_policies()
        with torch.no_grad():
            _, q, _ = t.forward_row(sample_r)
        self.assertEqual(int(q.argmax().item()), int(sample_r["action"]))

    def test_wilcoxon_nonzero_constant_diffs_and_multistage_unified_evaluator(self):
        reports = []
        records_for_unified = []
        for s in (1, 2, 3, 4, 5):
            reports.append({
                "seed": s,
                "scenario_files": ["scenario_test_000.xlsx", "scenario_test_002.xlsx"],
                "checkpoint_types": {"AD-HG-DAPPO": "best", "S_BASE": "not_applicable"},
                "details": {
                    "AD-HG-DAPPO": [
                        {"scenario": "scenario_test_000.xlsx", "completed": True, "final_cmax": 90.0},
                        {"scenario": "scenario_test_002.xlsx", "completed": True, "final_cmax": 190.0},
                    ],
                    "S_BASE": [
                        {"scenario": "scenario_test_000.xlsx", "completed": True, "final_cmax": 100.0},
                        {"scenario": "scenario_test_002.xlsx", "completed": True, "final_cmax": 200.0},
                    ],
                },
            })
            for sc, st, dc, sc_base in (("scenario_test_000.xlsx", "1", 90.0, 100.0), ("scenario_test_002.xlsx", "2", 190.0, 200.0)):
                records_for_unified.append({
                    "method": "AD-HG-DAPPO", "split": "test", "stage": st,
                    "scenario_path": sc, "seed": s, "completed": True,
                    "final_cmax": dc, "elapsed_seconds": 0.1,
                    "controlled_failures": 0, "checkpoint_type": "best",
                })
                records_for_unified.append({
                    "method": "S_BASE", "split": "test", "stage": st,
                    "scenario_path": sc, "seed": s, "completed": True,
                    "final_cmax": sc_base, "elapsed_seconds": 0.1,
                    "controlled_failures": 0, "checkpoint_type": "not_applicable",
                })

        stats_out = aggregate_reports(reports, reference_method="S_BASE", evaluation_split="test", evaluation_stage=None, required_seeds=(1, 2, 3, 4, 5))
        pt = next(p for p in stats_out["paired_tests"] if p["method"] == "AD-HG-DAPPO")
        self.assertAlmostEqual(pt["wilcoxon_two_sided_p"], 0.0625, places=6)
        self.assertTrue(stats_out["formal_ready_for_paired_inference"])

        u_out = unified_evaluate(records_for_unified, reference_method="S_BASE", required_seeds=(1, 2, 3, 4, 5))
        self.assertTrue(u_out["formal_ready_for_paired_inference"])

    def test_hgnn_all_subbatch_layers_receive_nonzero_gradient(self):
        from dynamic_validator import load_dynamic_orders_and_events
        from dynamic_event_manager import DynamicEventManager
        from hppo_trainer import HPPOTrainer

        sc_path = ROOT / "data" / "dynamic_scenarios" / "stage1" / "train" / "scenario_train_000.xlsx"
        init_orders, events = load_dynamic_orders_and_events(str(sc_path), "Sheet1")
        random.seed(1)
        torch.manual_seed(1)
        trainer = HPPOTrainer(orders=[*init_orders, *(e.order for e in events)], pool_type=POOL_D, d_h=16, device=torch.device("cpu"))
        mgr = DynamicEventManager(pool_type=POOL_D, initial_orders=init_orders, events=events, instance_name="Sheet1")
        trainer.collect_dynamic_episode(mgr, deterministic=False)
        loss = trainer.update_policies()
        self.assertTrue(all(torch.isfinite(torch.tensor(v)) for v in loss.values() if isinstance(v, (int, float))))
        zero_grads = [
            name
            for name, param in trainer.hgnn.named_parameters()
            if param.grad is None or float(param.grad.abs().sum().item()) == 0.0
        ]
        self.assertEqual(zero_grads, [])

    def test_ppo_kl_gate_rejects_bad_minibatch_before_step_and_metrics(self):
        from dynamic_validator import load_dynamic_orders_and_events
        from dynamic_event_manager import DynamicEventManager
        from hppo_trainer import HPPOTrainer
        from experiments.ablations.single_actor.single_actor_ppo_trainer import SingleActorPPOTrainer

        sc_path = ROOT / "data" / "dynamic_scenarios" / "stage1" / "train" / "scenario_train_000.xlsx"
        init_orders, events = load_dynamic_orders_and_events(str(sc_path), "Sheet1")
        short_events = events[:1]

        hppo = HPPOTrainer(orders=[*init_orders, *(e.order for e in short_events)], pool_type=POOL_D, d_h=16, max_kl=0.15, device=torch.device("cpu"))
        mgr = DynamicEventManager(pool_type=POOL_D, initial_orders=init_orders, events=short_events, instance_name="Sheet1")
        hppo.collect_dynamic_episode(mgr, deterministic=False)
        hppo.manager_buffer.log_probs = [lp - 5.0 for lp in hppo.manager_buffer.log_probs]
        hppo.worker_buffer.log_probs = [lp - 5.0 for lp in hppo.worker_buffer.log_probs]
        before_m = [p.detach().clone() for p in hppo.manager_policy.parameters()]
        before_w = [p.detach().clone() for p in hppo.worker_policy.parameters()]
        m_metrics = hppo.update_policies()
        for b, a in zip(before_m, hppo.manager_policy.parameters()):
            self.assertTrue(torch.equal(b, a))
        for b, a in zip(before_w, hppo.worker_policy.parameters()):
            self.assertTrue(torch.equal(b, a))
        self.assertEqual(m_metrics["kl_early_stopped"], 1.0)
        self.assertGreater(m_metrics["m_approx_kl"], 0.15)
        self.assertGreater(m_metrics["w_approx_kl"], 0.15)

        sa = SingleActorPPOTrainer(orders=[*init_orders, *(e.order for e in short_events)], pool_type=POOL_D, d_h=16, max_kl=0.15, device=torch.device("cpu"))
        mgr_sa = DynamicEventManager(pool_type=POOL_D, initial_orders=init_orders, events=short_events, instance_name="Sheet1")
        sa.collect_dynamic_episode(mgr_sa, deterministic=False)
        for tr in sa.rollout_buffer.transitions:
            tr["log_prob"] = tr["log_prob"] - 5.0
        before_sa = [p.detach().clone() for p in sa.single_actor_policy.parameters()]
        sa_metrics = sa.update_policies()
        for b, a in zip(before_sa, sa.single_actor_policy.parameters()):
            self.assertTrue(torch.equal(b, a))
        self.assertEqual(sa_metrics["kl_early_stopped"], 1.0)
        self.assertGreater(sa_metrics["single_approx_kl"], 0.15)

    def test_resume_rollback_resets_worst_std_and_locks_and_stage_seeds(self):
        import re
        import tempfile
        from unittest import mock
        from dynamic_multi_scenario_trainer import (
            DynamicMultiScenarioTrainer,
            _acquire_single_training_process_lock,
            _release_all_training_process_locks,
        )
        from experiments.ablations.single_actor import train_single_actor

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            _acquire_single_training_process_lock(str(tmp_path / "a"))
            _acquire_single_training_process_lock(str(tmp_path / "a"))
            _acquire_single_training_process_lock(str(tmp_path / "b"))
            _release_all_training_process_locks()

            fake_log = tmp_path / "stage1_train_log.json"
            fake_ckpt = tmp_path / "stage1_latest.pt"
            fake_contract = tmp_path / "experiment_contract.json"
            fake_best = tmp_path / "stage1_best.pt"
            fake_tb = tmp_path / "tensorboard"

            driver = DynamicMultiScenarioTrainer(stage_only=1, rollout_scenarios=2, device=torch.device("cpu"))
            driver.stage_quota_override = None
            driver.trainer.save_checkpoint(
                str(fake_ckpt),
                extra_meta={
                    "stage": 1,
                    "episode": 2,
                    "train_file": Path(driver.train_files[0]).name,
                    "ppo_updated": True,
                    "last_committed_ep": 2,
                },
            )
            fake_log.write_text(json.dumps({
                "template_mode": driver.template_mode,
                "scope_mode": driver.scope_mode,
                "stage_only": 1,
                "model_selection_protocol": driver.model_selection_protocol,
                "model_selection_val_files": driver.model_selection_val_files,
                "current_episode": 1,
                "best_autonomous_feasibility_rate": 1.0,
                "best_val_cmax": 300.0,
                "best_worst_val_cmax": 320.0,
                "best_std_val_cmax": 10.0,
                "training_history": [{"episode": 1, "train_file": Path(driver.train_files[0]).name, "ppo_updated": False}],
                "validation_history": [],
            }), encoding="utf-8")
            driver.checkpoint_payload = driver.trainer.load_checkpoint(str(fake_ckpt), load_optimizer=True)
            res = driver.train(
                total_episodes=2,
                eval_interval=10,
                latest_checkpoint_out=str(fake_ckpt),
                log_out=str(fake_log),
                resume=True,
                seed=1,
            )
            self.assertEqual(res["completed_episodes"], 2)

            # Verify rollback resets best_worst_val_cmax and best_std_val_cmax
            driver2 = DynamicMultiScenarioTrainer(stage_only=1, rollout_scenarios=2, device=torch.device("cpu"))
            driver2.stage_quota_override = None
            fake_ckpt2 = tmp_path / "stage1_latest2.pt"
            fake_log2 = tmp_path / "stage1_log2.json"
            driver2.trainer.save_checkpoint(str(fake_ckpt2), extra_meta={"stage": 1, "episode": 3, "ppo_updated": False, "last_committed_ep": 2})
            fake_log2.write_text(json.dumps({
                "template_mode": driver2.template_mode,
                "scope_mode": driver2.scope_mode,
                "stage_only": 1,
                "model_selection_protocol": driver2.model_selection_protocol,
                "model_selection_val_files": driver2.model_selection_val_files,
                "current_episode": 3,
                "best_autonomous_feasibility_rate": 1.0,
                "best_val_cmax": 250.0,
                "best_worst_val_cmax": 260.0,
                "best_std_val_cmax": 5.0,
                "training_history": [
                    {"episode": 1, "train_file": Path(driver2.train_files[0]).name, "ppo_updated": False},
                    {"episode": 2, "train_file": Path(driver2.train_files[1]).name, "ppo_updated": True},
                    {"episode": 3, "train_file": Path(driver2.train_files[0]).name, "ppo_updated": False},
                ],
                "validation_history": [
                    {
                        "episode": 2,
                        "autonomous_feasibility_rate": 1.0,
                        "mean_actor_cmax": 290.0,
                        "selection_summary": {"feasibility_rate": 1.0, "mean_cmax": 290.0, "worst_cmax": 310.0, "std_cmax": 20.0},
                    },
                    {
                        "episode": 3,
                        "autonomous_feasibility_rate": 1.0,
                        "mean_actor_cmax": 250.0,
                        "selection_summary": {"feasibility_rate": 1.0, "mean_cmax": 250.0, "worst_cmax": 260.0, "std_cmax": 5.0},
                    },
                ],
            }), encoding="utf-8")
            driver2.checkpoint_payload = driver2.trainer.load_checkpoint(str(fake_ckpt2), load_optimizer=True)
            res2 = driver2.train(
                total_episodes=2,
                eval_interval=10,
                latest_checkpoint_out=str(fake_ckpt2),
                log_out=str(fake_log2),
                resume=True,
                seed=1,
            )
            self.assertAlmostEqual(res2["best_val_cmax"], 290.0)
            self.assertAlmostEqual(res2["best_worst_val_cmax"], 310.0)
            self.assertAlmostEqual(res2["best_std_val_cmax"], 20.0)

            # Fresh start (resume=False) must initialize sampler state without UnboundLocalError
            driver_fresh = DynamicMultiScenarioTrainer(stage_only=1, rollout_scenarios=2, device=torch.device("cpu"))
            driver_fresh.stage_quota_override = None
            res_fresh = driver_fresh.train(
                total_episodes=2,
                eval_interval=10,
                checkpoint_out=str(tmp_path / "fresh_best.pt"),
                latest_checkpoint_out=str(tmp_path / "fresh_latest.pt"),
                log_out=str(tmp_path / "fresh_log.json"),
                resume=False,
                seed=1,
            )
            self.assertEqual(res_fresh["completed_episodes"], 2)
            self.assertEqual([h["episode"] for h in res_fresh["training_history"]], [1, 2])

            # Resume when checkpoint_episode == log_episode + 1 and ppo_updated=False must replay Ep 3
            driver3 = DynamicMultiScenarioTrainer(stage_only=1, rollout_scenarios=2, device=torch.device("cpu"))
            driver3.stage_quota_override = None
            fake_ckpt3 = tmp_path / "stage1_latest3.pt"
            fake_log3 = tmp_path / "stage1_log3.json"
            driver3.trainer.save_checkpoint(
                str(fake_ckpt3),
                extra_meta={
                    "stage": 1,
                    "episode": 3,
                    "train_file": Path(driver3.train_files[2]).name,
                    "ppo_updated": False,
                    "last_committed_ep": 2,
                },
            )
            fake_log3.write_text(json.dumps({
                "template_mode": driver3.template_mode,
                "scope_mode": driver3.scope_mode,
                "stage_only": 1,
                "model_selection_protocol": driver3.model_selection_protocol,
                "model_selection_val_files": driver3.model_selection_val_files,
                "current_episode": 2,
                "training_history": [
                    {"episode": 1, "train_file": Path(driver3.train_files[0]).name, "ppo_updated": False},
                    {"episode": 2, "train_file": Path(driver3.train_files[1]).name, "ppo_updated": True},
                ],
                "validation_history": [],
            }), encoding="utf-8")
            driver3.checkpoint_payload = driver3.trainer.load_checkpoint(str(fake_ckpt3), load_optimizer=True)
            res3 = driver3.train(
                total_episodes=3,
                eval_interval=10,
                latest_checkpoint_out=str(fake_ckpt3),
                log_out=str(fake_log3),
                resume=True,
                seed=1,
            )
            self.assertEqual([h["episode"] for h in res3["training_history"]], [1, 2, 3])

            import typing
            from experiments.statistical_comparison.paired_inference import friedman_nemenyi
            self.assertIn("methods", typing.get_type_hints(friedman_nemenyi))

            # Single-Actor mismatched resume must not overwrite contract.json
            sa_log = tmp_path / "sa_log.json"
            sa_latest = tmp_path / "sa_latest.pt"
            sa_contract = tmp_path / "sa_contract.json"
            sa_contract.write_text('{"sentinel": true}', encoding="utf-8")
            sa_log.write_text(json.dumps({"scope_mode": "zero", "stage_only": 1, "model_selection_protocol": "wrong"}), encoding="utf-8")
            from experiments.ablations.single_actor.single_actor_ppo_trainer import SingleActorPPOTrainer
            from dynamic_validator import load_dynamic_orders_and_events
            s_orders, _ = load_dynamic_orders_and_events(driver.train_files[0], "Sheet1")
            SingleActorPPOTrainer(orders=s_orders, pool_type=POOL_D, d_h=32).save_checkpoint(str(sa_latest))
            paths = {
                "run_dir": tmp_path,
                "best_checkpoint": fake_best,
                "latest_checkpoint": sa_latest,
                "log": sa_log,
                "contract": sa_contract,
                "tensorboard": fake_tb,
            }
            with mock.patch.object(train_single_actor, "resolve_single_actor_run_paths", return_value=paths):
                with self.assertRaises(RuntimeError):
                    train_single_actor.train_single_actor_stage(stage=1, seed=1, episodes=10, device="cpu", resume=True)
            self.assertEqual(sa_contract.read_text(encoding="utf-8"), '{"sentinel": true}')
            _release_all_training_process_locks()

        for stage_script in list(ROOT.glob("train_stage*.py")) + list((ROOT / "experiments" / "ablations" / "single_actor").glob("train_stage*.py")) + list((ROOT / "baselines" / "external_rl").rglob("train_stage*.py")):
            m = re.search(r"SELECTED_SEED\s*=\s*(\d+)", stage_script.read_text(encoding="utf-8"))
            self.assertIsNotNone(m, f"Missing SELECTED_SEED in {stage_script}")
            self.assertEqual(int(m.group(1)), 1, f"Seed mismatch in {stage_script}")

    def test_pyg_batch_hgnn_and_ppo_update_exact_parity(self):
        from torch_geometric.data import Batch as PyGBatch
        from hppo_trainer import HPPOTrainer
        from dynamic_event_manager import DynamicEventManager
        from dynamic_validator import load_dynamic_orders_and_events
        from dynamic_multi_scenario_trainer import DynamicMultiScenarioTrainer

        drv = DynamicMultiScenarioTrainer(stage_only=1, seed=1, device=torch.device("cpu"), rollout_scenarios=1)
        init_orders, events = load_dynamic_orders_and_events(drv.train_files[0], drv.sheet_name)
        mgr = DynamicEventManager(
            pool_type=drv.pool_type,
            initial_orders=init_orders,
            events=events,
            instance_name=drv.sheet_name,
            formal_mode=True,
            scope_mode=drv.scope_mode,
        )
        drv.trainer.collect_dynamic_episode(mgr, deterministic=False, reward_scale=drv.reward_scale, clear_buffer=True)
        w_graphs = drv.trainer.worker_buffer.graph_list[:12]
        m_graphs = drv.trainer.manager_buffer.graph_list
        self.assertGreater(len(w_graphs), 2)
        self.assertGreater(len(m_graphs), 1)
        # Ensure our test graphs actually exercise mixed edge presence (e.g. precedes 0 vs >0)
        prec_counts = [g[("subbatch", "precedes", "subbatch")].edge_index.shape[1] for g in w_graphs]
        self.assertIn(0, prec_counts)
        self.assertTrue(any(c > 0 for c in prec_counts))

        # 1. Mixed-edge forward + backward gradient parity on PCBBatchHGNN
        hgnn_single = copy.deepcopy(drv.trainer.hgnn).train()
        hgnn_batch = copy.deepcopy(drv.trainer.hgnn).train()
        hgnn_single.zero_grad()
        hgnn_batch.zero_grad()

        loss_s = torch.tensor(0.0)
        for g in w_graphs:
            ek, gk = hgnn_single(g)
            loss_s = loss_s + gk.mean() + ek["subbatch"].mean() + ek["slot"].mean()
        (loss_s / len(w_graphs)).backward()

        bw = PyGBatch.from_data_list(w_graphs)
        eb, gb = hgnn_batch(bw)
        s_ptr = bw["subbatch"].ptr
        slot_ptr = bw["slot"].ptr
        loss_b = torch.tensor(0.0)
        for k in range(len(w_graphs)):
            loss_b = (
                loss_b
                + gb[k : k + 1].mean()
                + eb["subbatch"][s_ptr[k] : s_ptr[k + 1]].mean()
                + eb["slot"][slot_ptr[k] : slot_ptr[k + 1]].mean()
            )
        (loss_b / len(w_graphs)).backward()

        for k, g in enumerate(w_graphs):
            ek, gk = hgnn_single(g)
            self.assertLess((gb[k : k + 1] - gk).abs().max().item(), 1e-5)
            self.assertLess((eb["subbatch"][s_ptr[k] : s_ptr[k + 1]] - ek["subbatch"]).abs().max().item(), 1e-5)
            self.assertLess((eb["slot"][slot_ptr[k] : slot_ptr[k + 1]] - ek["slot"]).abs().max().item(), 1e-5)

        for p1, p2 in zip(hgnn_single.parameters(), hgnn_batch.parameters()):
            if p1.grad is not None or p2.grad is not None:
                self.assertLess((p1.grad - p2.grad).abs().max().item(), 1e-5)

        # 2. Full HPPOTrainer.update_policies() parity (batched vs single-graph fallback)
        trainer_batched = drv.trainer
        trainer_single = copy.deepcopy(trainer_batched)

        def _force_single_encode(graphs):
            return None, [trainer_single.hgnn(g.to(trainer_single.device)) for g in graphs], None

        trainer_single._encode_graph_batch = _force_single_encode

        m_f0 = trainer_batched.manager_buffer.frontier_idx_list[0]
        m_tpls0 = list(trainer_batched.manager_buffer.templates_list[0])
        m_mask0 = dict(trainer_batched.manager_buffer.mask_list[0])
        m_w0 = trainer_batched.manager_buffer.order_W_list[0]
        w_o0 = trainer_batched.worker_buffer.order_idx_list[0]
        w_s0 = trainer_batched.worker_buffer.sub_idx_list[0]
        w_sk0 = list(trainer_batched.worker_buffer.slot_keys_list[0])
        w_vs0 = list(trainer_batched.worker_buffer.valid_slots_list[0])

        with torch.no_grad():
            gm_b, om_b = trainer_batched._current_manager_critic_inputs()
            gm_s, om_s = trainer_single._current_manager_critic_inputs()
            self.assertLess((gm_b - gm_s).abs().max().item(), 1e-5)
            self.assertLess((om_b - om_s).abs().max().item(), 1e-5)
            gw_b, ow_b, bw_b = trainer_batched._current_worker_critic_inputs()
            gw_s, ow_s, bw_s = trainer_single._current_worker_critic_inputs()
            self.assertLess((gw_b - gw_s).abs().max().item(), 1e-5)
            self.assertLess((ow_b - ow_s).abs().max().item(), 1e-5)
            self.assertLess((bw_b - bw_s).abs().max().item(), 1e-5)

        torch.manual_seed(12345)
        metrics_batched = trainer_batched.update_policies()
        torch.manual_seed(12345)
        metrics_single = trainer_single.update_policies()

        for key in ("total_loss", "m_policy_loss", "m_val_loss", "w_policy_loss", "w_val_loss", "m_approx_kl", "w_approx_kl", "grad_norm"):
            self.assertAlmostEqual(metrics_batched[key], metrics_single[key], places=5, msg=f"Metric mismatch for {key}")

        # Compare encoder/critic parameters tightly; softmax logit output bias
        # is shift-invariant (zero analytical gradient -> Adam noise on eps=1e-8),
        # so also assert post-update policy probabilities and critic values match.
        for p1, p2 in zip(trainer_batched.encoder_params + trainer_batched.critic_params, trainer_single.encoder_params + trainer_single.critic_params):
            self.assertLess((p1 - p2).abs().max().item(), 1e-5)
        for p1, p2 in zip(trainer_batched.all_params, trainer_single.all_params):
            self.assertLess((p1 - p2).abs().max().item(), 5e-4)

        with torch.no_grad():
            emb_mb, g_mb = trainer_batched.hgnn(m_graphs[0])
            emb_ms, g_ms = trainer_single.hgnn(m_graphs[0])
            f0 = m_f0
            dm_b, _ = trainer_batched.manager_policy(g_mb, emb_mb["order"][f0 : f0 + 1], emb_mb["template"], m_tpls0, m_mask0, m_w0)
            dm_s, _ = trainer_single.manager_policy(g_ms, emb_ms["order"][f0 : f0 + 1], emb_ms["template"], m_tpls0, m_mask0, m_w0)
            self.assertLess((dm_b.probs - dm_s.probs).abs().max().item(), 1e-5)
            self.assertLess((trainer_batched.shared_critic(g_mb, emb_mb["order"][f0 : f0 + 1]) - trainer_single.shared_critic(g_ms, emb_ms["order"][f0 : f0 + 1])).abs().max().item(), 1e-5)

            emb_wb, g_wb = trainer_batched.hgnn(w_graphs[0])
            emb_ws, g_ws = trainer_single.hgnn(w_graphs[0])
            s0 = w_s0
            dw_b, _ = trainer_batched.worker_policy(emb_wb["subbatch"][s0 : s0 + 1], emb_wb["slot"], w_sk0, w_vs0)
            dw_s, _ = trainer_single.worker_policy(emb_ws["subbatch"][s0 : s0 + 1], emb_ws["slot"], w_sk0, w_vs0)
            self.assertLess((dw_b.probs - dw_s.probs).abs().max().item(), 1e-5)
            self.assertLess((trainer_batched.shared_critic(g_wb, emb_wb["order"][w_o0 : w_o0 + 1], emb_wb["subbatch"][s0 : s0 + 1]) - trainer_single.shared_critic(g_ws, emb_ws["order"][w_o0 : w_o0 + 1], emb_ws["subbatch"][s0 : s0 + 1])).abs().max().item(), 1e-5)

    def test_single_actor_pyg_batch_exact_parity(self):
        from torch_geometric.data import Batch as PyGBatch
        from dynamic_event_manager import DynamicEventManager
        from dynamic_validator import load_dynamic_orders_and_events
        from dynamic_multi_scenario_trainer import load_active_dataset_contract
        from experiments.ablations.single_actor.single_actor_ppo_trainer import SingleActorPPOTrainer
        from experiments.ablations.single_actor.single_actor_policy import SPLIT_ACTION, PLACEMENT_ACTION

        contract = load_active_dataset_contract()
        train_file = sorted((Path(contract["resolved_dataset_dir"]) / "stage1" / "train").glob("*.xlsx"))[0]
        init_orders, events = load_dynamic_orders_and_events(str(train_file), "Sheet1")
        mgr = DynamicEventManager(
            pool_type=POOL_D,
            initial_orders=init_orders,
            events=events,
            instance_name="Sheet1",
            formal_mode=True,
        )
        trainer_batched = SingleActorPPOTrainer(orders=init_orders, pool_type=POOL_D, device=torch.device("cpu"))
        trainer_batched.collect_dynamic_episode(mgr, deterministic=False, clear_buffer=True)

        transitions = trainer_batched.rollout_buffer.transitions
        has_split = any(t["decision_type"] == SPLIT_ACTION for t in transitions)
        has_place = any(t["decision_type"] == PLACEMENT_ACTION for t in transitions)
        self.assertTrue(has_split and has_place)

        # Mixed Split + Placement graph batch parity on PCBBatchHGNN
        mixed_graphs = [t["graph"] for t in transitions[:16]]
        with torch.no_grad():
            bg = PyGBatch.from_data_list(mixed_graphs)
            emb_b, g_b = trainer_batched.hgnn(bg)
            o_ptr = bg["order"].ptr
            s_ptr = bg["subbatch"].ptr
            slot_ptr = bg["slot"].ptr
            t_ptr = bg["template"].ptr
            for k, g in enumerate(mixed_graphs):
                ek, gk = trainer_batched.hgnn(g)
                self.assertLess((g_b[k : k + 1] - gk).abs().max().item(), 1e-5)
                self.assertLess((emb_b["order"][o_ptr[k] : o_ptr[k + 1]] - ek["order"]).abs().max().item(), 1e-5)
                self.assertLess((emb_b["slot"][slot_ptr[k] : slot_ptr[k + 1]] - ek["slot"]).abs().max().item(), 1e-5)
                if ek["template"].numel():
                    self.assertLess((emb_b["template"][t_ptr[k] : t_ptr[k + 1]] - ek["template"]).abs().max().item(), 1e-5)
                if ek["subbatch"].numel():
                    self.assertLess((emb_b["subbatch"][s_ptr[k] : s_ptr[k + 1]] - ek["subbatch"]).abs().max().item(), 1e-5)

        trainer_single = copy.deepcopy(trainer_batched)
        trainer_single._encode_graph_batch = lambda graphs: (
            None,
            [trainer_single.hgnn(g.to(trainer_single.device)) for g in graphs],
            None,
        )

        with torch.no_grad():
            gb, ob, bb = trainer_batched._current_critic_inputs()
            gs, os_, bs = trainer_single._current_critic_inputs()
            self.assertLess((gb - gs).abs().max().item(), 1e-5)
            self.assertLess((ob - os_).abs().max().item(), 1e-5)
            self.assertLess((bb - bs).abs().max().item(), 1e-5)

        split_sample = copy.deepcopy(next(t for t in transitions if t["decision_type"] == SPLIT_ACTION))
        place_sample = copy.deepcopy(next(t for t in transitions if t["decision_type"] == PLACEMENT_ACTION))

        torch.manual_seed(54321)
        m_batched = trainer_batched.update_policies()
        torch.manual_seed(54321)
        m_single = trainer_single.update_policies()

        for key in (
            "total_loss",
            "single_policy_loss",
            "single_value_loss",
            "single_approx_kl",
            "split_policy_loss_diagnostic",
            "placement_policy_loss_diagnostic",
            "grad_norm",
        ):
            self.assertAlmostEqual(m_batched[key], m_single[key], places=5, msg=f"SingleActor mismatch for {key}")

        # SingleActor steps hgnn via Adam on every mini-batch (lr=3e-4), so float32
        # scatter rounding (~1e-7) scales to ~1e-5 after multiple Adam steps; keep
        # tight 5e-5 parameter parity and < 1e-5 probability distribution parity.
        for p1, p2 in zip(list(trainer_batched.hgnn.parameters()) + trainer_batched.critic_params, list(trainer_single.hgnn.parameters()) + trainer_single.critic_params):
            self.assertLess((p1 - p2).abs().max().item(), 5e-5)

        with torch.no_grad():
            ds_b, _ = trainer_batched._recompute_distribution(split_sample)
            ds_s, _ = trainer_single._recompute_distribution(split_sample)
            self.assertLess((ds_b.probs - ds_s.probs).abs().max().item(), 1e-5)
            dp_b, _ = trainer_batched._recompute_distribution(place_sample)
            dp_s, _ = trainer_single._recompute_distribution(place_sample)
            self.assertLess((dp_b.probs - dp_s.probs).abs().max().item(), 1e-5)

    def test_refactored_cli_aliases_and_dataset_generator_contracts(self):
        import tempfile
        import openpyxl
        from dynamic_multi_scenario_trainer import main as trainer_main
        from baselines.unified_evaluator import canonical_method, register_methods
        from data.generators import build_three_group_dynamic_dataset as gen

        with self.assertRaises(SystemExit) as ctx:
            trainer_main(["--help"])
        self.assertEqual(ctx.exception.code, 0)

        register_methods(extra_aliases={"TEST_ALIAS": "S_BASE"})
        self.assertEqual(canonical_method("test_alias"), "S_BASE")

        with tempfile.TemporaryDirectory() as tmp:
            wb_path = Path(tmp) / "missing_sheet.xlsx"
            wb = openpyxl.Workbook()
            wb.save(wb_path)
            with self.assertRaises(ValueError):
                gen._load_split_isolated_pools(wb_path)


if __name__ == "__main__":
    unittest.main()
