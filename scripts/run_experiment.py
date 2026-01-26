#!/usr/bin/env python
import argparse
import json
import time
from pathlib import Path
from typing import Optional

import torch

from experiments import constants
from experiments import curriculum as curriculum_lib
from experiments import training
from experiments import evaluation
from experiments import utils


def _parse_int_list(value: Optional[str]) -> list[int]:
    if value is None:
        return []
    items = [item.strip() for item in value.split(",") if item.strip()]
    return [int(item) for item in items]


def _parse_float_list(value: Optional[str]) -> list[float]:
    if value is None:
        return []
    items = [item.strip() for item in value.split(",") if item.strip()]
    return [float(item) for item in items]


def _parse_depth_range(value: Optional[str]) -> Optional[tuple[int, int]]:
    if value is None:
        return None
    items = [item.strip() for item in value.split(",") if item.strip()]
    if len(items) != 2:
        return None
    return int(items[0]), int(items[1])


def build_task(name: str, args):
    if name not in constants.TASK_BUILDERS:
        raise ValueError(f"Unknown task {name}. Available: {list(constants.TASK_BUILDERS.keys())}")
    if name == "dyck":
        hard_probs = {
            "mismatch": args.dyck_hard_mismatch_prob,
            "swap": args.dyck_hard_swap_prob,
            "underflow": args.dyck_hard_underflow_prob,
        }
        eval_hard_probs = None
        if (
            args.dyck_eval_hard_mismatch_prob is not None
            or args.dyck_eval_hard_swap_prob is not None
            or args.dyck_eval_hard_underflow_prob is not None
        ):
            eval_hard_probs = {
                "mismatch": args.dyck_eval_hard_mismatch_prob
                if args.dyck_eval_hard_mismatch_prob is not None
                else args.dyck_hard_mismatch_prob,
                "swap": args.dyck_eval_hard_swap_prob
                if args.dyck_eval_hard_swap_prob is not None
                else args.dyck_hard_swap_prob,
                "underflow": args.dyck_eval_hard_underflow_prob
                if args.dyck_eval_hard_underflow_prob is not None
                else args.dyck_hard_underflow_prob,
            }
        swap_steps = [int(s) for s in args.dyck_swap_steps.split(",") if s.strip()]
        if not swap_steps:
            swap_steps = [1]
        swap_steps_choices = _parse_int_list(args.dyck_swap_steps_choices)
        mismatch_count_choices = _parse_int_list(args.dyck_mismatch_count_choices)
        underflow_severity_choices = _parse_int_list(args.dyck_underflow_severity_choices)
        swap_steps_probs = _parse_float_list(args.dyck_swap_steps_probs)
        mismatch_count_probs = _parse_float_list(args.dyck_mismatch_count_probs)
        underflow_severity_probs = _parse_float_list(args.dyck_underflow_severity_probs)
        pos_target_depth_range = _parse_depth_range(args.dyck_pos_target_depth_range)
        return constants.TASK_BUILDERS[name](
            k=args.dyck_k,
            p_hard_neg=args.dyck_p_hard_neg,
            p_easy_neg=args.dyck_p_easy_neg,
            hard_neg_probs=hard_probs,
            max_tries=args.dyck_max_tries,
            p_open_base=args.dyck_p_open_base,
            pos_depth_mode=args.dyck_pos_depth_mode,
            pos_target_depth_range=pos_target_depth_range,
            pos_target_depth_prob=args.dyck_pos_target_depth_prob,
            eval_min_length=args.dyck_eval_min_length,
            eval_bin_size=args.dyck_eval_bin_size,
            eval_p_hard_neg=args.dyck_eval_p_hard_neg,
            eval_p_easy_neg=args.dyck_eval_p_easy_neg,
            eval_hard_neg_probs=eval_hard_probs,
            swap_steps=swap_steps,
            swap_steps_choices=swap_steps_choices or None,
            swap_steps_probs=swap_steps_probs or None,
            mismatch_count_choices=mismatch_count_choices or None,
            mismatch_count_probs=mismatch_count_probs or None,
            underflow_severity_choices=underflow_severity_choices or None,
            underflow_severity_probs=underflow_severity_probs or None,
            eval_neg_mode=args.dyck_eval_neg_mode,
        )
    return constants.TASK_BUILDERS[name]()


def build_model(args, task):
    model_name = args.model
    if model_name not in constants.MODEL_BUILDERS:
        raise ValueError(f"Unknown model {model_name}. Available: {list(constants.MODEL_BUILDERS.keys())}")
    builder = constants.MODEL_BUILDERS[model_name]
    model_kwargs = {"return_all_outputs": args.return_all_outputs}

    if model_name in ("rnn", "lstm"):
        model_kwargs.update({"hidden_size": args.hidden_size, "input_window": args.input_window})
    elif model_name == "ndstack_rnn":
        model_kwargs.update(
            {
            "hidden_size": args.hidden_size,
            "stack_symbols": args.stack_symbols,
            "stack_states": args.stack_states,
            "stack_size": args.memory_size,
        }
        )
    elif model_name in ("transformer", "transformer_encoder"):
        model_kwargs.update(
            {
            "embedding_dim": args.embedding_dim,
            "num_layers": args.num_layers,
            "num_heads": args.num_heads,
            "dropout_prob": args.dropout_prob,
            "widening_factor": args.widening_factor,
        }
        )
    elif model_name == "structured_memory_rnn":
        inner_core = args.inner_core
        model_kwargs.update(
            {
            "hidden_size": args.hidden_size,
            "mem_size": args.memory_size,
            "mem_emb_dim": args.stack_emb_dim,
            "memory_update_scheme": args.memory_update_scheme,
            "inner_core": inner_core,
            "input_window": args.input_window,
            "datastructure": args.datastructure,
            "high_order_decision": args.high_order_decision,
            "action_activation": args.action_activation,
            "action_mode": args.action_mode,
            "action_tau": args.action_tau,
        }
        )
    elif model_name == "dnc_based":
        model_kwargs.update(
            {
            "hidden_size": args.hidden_size,
            "mem_size": args.memory_size,
            "mem_dim": args.stack_emb_dim,
            "inner_core": args.inner_core,
            "input_window": args.input_window,
        }
        )
    elif model_name == "ntm":
        model_kwargs.update(
            {
            "hidden_size": args.hidden_size,
            "mem_size": args.memory_size,
            "mem_dim": args.stack_emb_dim,
            "input_window": args.input_window,
        }
        )
    return builder(output_size=task.output_size, **model_kwargs)


def parse_args():
    parser = argparse.ArgumentParser(description="Run training/evaluation for a selected task/model.")
    parser.add_argument("--task", default="parity_check", help="Task name (see experiments/constants.py)")
    parser.add_argument("--model", default="rnn", help="Model name (see experiments/constants.py)")
    parser.add_argument(
        "--inner-core",
        default="rnn",
        help="Inner core for structured memory models (rnn/lstm/mrnn/mlstm)",
    )
    parser.add_argument("--datastructure", default="stack", help="Memory datastructure (stack/queue/deque/tape)")
    parser.add_argument("--memory-update-scheme", default="superposition", help="Memory update scheme for structured memory (superposition/stratification)")
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--memory-size", type=int, default=50, help="Size of structured memory")
    parser.add_argument("--stack-emb-dim", type=int, default=8)
    parser.add_argument("--stack-symbols", type=int, default=8)
    parser.add_argument("--stack-states", type=int, default=4)
    parser.add_argument("--embedding-dim", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--widening-factor", type=int, default=4)
    parser.add_argument("--dropout-prob", type=float, default=0.1)
    parser.add_argument("--input-window", type=int, default=1)
    parser.add_argument("--update-scheme", default=None, help="Legacy option (unused)")
    parser.add_argument("--sequence-length", type=int, default=20, help="Max length for curriculum")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--training-steps", type=int, default=200)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument(
        "--action-activation",
        default="default",
        choices=["default", "with_temperature", "gumbel"],
        help="Activation for structured memory action logits",
    )
    parser.add_argument(
        "--action-mode",
        default="none",
        choices=["none", "straight_through"],
        help="Mode for structured memory action activation",
    )
    parser.add_argument("--action-tau", type=float, default=1.0, help="Base tau for action activation")
    parser.add_argument(
        "--tau-schedule",
        choices=["linear", "exponential"],
        default=None,
        help="Tau scheduler to use during training (default: none)",
    )
    parser.add_argument("--tau-start", type=float, default=1.0, help="Starting tau value when scheduling")
    parser.add_argument("--tau-end", type=float, default=1.0, help="Final tau value when scheduling")
    parser.add_argument("--log-frequency", type=int, default=50)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model-init-seed", type=int, default=0)
    parser.add_argument("--device", default=None, help="cpu or cuda")
    parser.add_argument("--return-all-outputs", action="store_true", help="Return full sequence outputs")
    parser.add_argument("--autoregressive", action="store_true")
    parser.add_argument("--do-eval", action="store_true")
    parser.add_argument("--max-test-length", type=int, default=100)
    parser.add_argument("--min-test-length", type=int, default=1)
    parser.add_argument("--range-test-total-batch-size", type=int, default=256)
    parser.add_argument("--range-test-sub-batch-size", type=int, default=64)
    parser.add_argument("--save-dir", default="logs")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--use-tqdm", action="store_true")
    parser.add_argument("--high-order-decision", action="store_true", help="Enable high-order action neuron (CP logits)")
    parser.add_argument("--early-stopping-loss", type=float, default=None, help="Stop training if loss falls below this threshold (e.g., 0.000001)")
    parser.add_argument("--early-stopping-patience", type=int, default=None, help="Stop if no improvement for this many log intervals")
    parser.add_argument("--early-stopping-min-steps", type=int, default=1000, help="Minimum steps before early stopping can occur")
    parser.add_argument("--early-stopping-consecutive", type=int, default=10, help="Stop if loss < threshold for this many consecutive log intervals")
    parser.add_argument("--dyck-k", type=int, default=2, help="Number of bracket types for dyck")
    parser.add_argument("--dyck-p-hard-neg", type=float, default=0.2, help="Hard negative ratio for dyck")
    parser.add_argument("--dyck-p-easy-neg", type=float, default=None, help="Easy negative ratio for dyck")
    parser.add_argument("--dyck-hard-mismatch-prob", type=float, default=0.5, help="Hard neg mismatch prob for dyck")
    parser.add_argument("--dyck-hard-swap-prob", type=float, default=0.4, help="Hard neg swap prob for dyck")
    parser.add_argument("--dyck-hard-underflow-prob", type=float, default=0.1, help="Hard neg underflow prob for dyck")
    parser.add_argument("--dyck-max-tries", type=int, default=50, help="Max tries for dyck neg generation")
    parser.add_argument("--dyck-p-open-base", type=float, default=0.5, help="Base open prob for dyck generation")
    parser.add_argument(
        "--dyck-pos-depth-mode",
        choices=["natural", "target"],
        default="natural",
        help="Positive depth mode for dyck",
    )
    parser.add_argument(
        "--dyck-pos-target-depth-range",
        default=None,
        help="Comma-separated min,max target depth for dyck positives",
    )
    parser.add_argument(
        "--dyck-pos-target-depth-prob",
        type=float,
        default=0.0,
        help="Probability of using target depth in dyck positives",
    )
    parser.add_argument("--dyck-eval-min-length", type=int, default=41, help="Eval bin start length for dyck meta")
    parser.add_argument("--dyck-eval-bin-size", type=int, default=20, help="Eval bin size for dyck meta")
    parser.add_argument("--dyck-eval-p-hard-neg", type=float, default=None, help="Eval hard neg ratio for dyck")
    parser.add_argument("--dyck-eval-p-easy-neg", type=float, default=None, help="Eval easy neg ratio for dyck")
    parser.add_argument("--dyck-eval-hard-mismatch-prob", type=float, default=None, help="Eval mismatch prob for dyck")
    parser.add_argument("--dyck-eval-hard-swap-prob", type=float, default=None, help="Eval swap prob for dyck")
    parser.add_argument("--dyck-eval-hard-underflow-prob", type=float, default=None, help="Eval underflow prob for dyck")
    parser.add_argument("--dyck-swap-steps", default="1,3", help="Comma-separated swap steps for dyck hard negs")
    parser.add_argument(
        "--dyck-swap-steps-choices",
        default=None,
        help="Comma-separated swap step choices for dyck hard negs",
    )
    parser.add_argument(
        "--dyck-swap-steps-probs",
        default=None,
        help="Comma-separated swap step probs for dyck hard negs",
    )
    parser.add_argument(
        "--dyck-mismatch-count-choices",
        default=None,
        help="Comma-separated mismatch counts for dyck hard negs",
    )
    parser.add_argument(
        "--dyck-mismatch-count-probs",
        default=None,
        help="Comma-separated mismatch count probs for dyck hard negs",
    )
    parser.add_argument(
        "--dyck-underflow-severity-choices",
        default=None,
        help="Comma-separated underflow severity choices for dyck hard negs",
    )
    parser.add_argument(
        "--dyck-underflow-severity-probs",
        default=None,
        help="Comma-separated underflow severity probs for dyck hard negs",
    )
    parser.add_argument(
        "--dyck-eval-neg-mode",
        choices=["mixed", "mismatch_only", "swap_only", "underflow_only", "paired_mismatch_only"],
        default="mixed",
        help="Eval negative mode for dyck",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device) if args.device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")

    task = build_task(args.task, args)
    curriculum = curriculum_lib.UniformCurriculum(values=list(range(1, args.sequence_length + 1)))
    model = build_model(args, task)

    single_output = task.output_length(args.sequence_length) == 1
    
    if args.autoregressive:
        if "transformer" not in args.model:
            model = utils.make_model_with_targets_as_input(model)
        model = utils.add_sampling_to_autoregressive_model(model, single_output)
    else:
        model = utils.make_model_with_empty_targets(model, task, single_output)


    def loss_fn(output, target):
        loss = torch.mean(torch.sum(task.pointwise_loss_fn(output, target), dim=-1))
        return loss, {}

    def accuracy_fn(output, target):
        mask = task.accuracy_mask(target)
        return torch.sum(mask * task.accuracy_fn(output, target)) / torch.sum(mask)

    tau_scheduler = None
    if args.tau_schedule is not None:
        tau_scheduler = utils.TauScheduler(
            start=args.tau_start,
            end=args.tau_end,
            total_steps=args.training_steps,
            schedule=args.tau_schedule,
        )

    training_params = training.TrainingConfig(
        seed=args.seed,
        model_init_seed=args.model_init_seed,
        training_steps=args.training_steps,
        log_frequency=args.log_frequency,
        length_curriculum=curriculum,
        batch_size=args.batch_size,
        task=task,
        model=model,
        loss_fn=loss_fn,
        learning_rate=args.learning_rate,
        tau_scheduler=tau_scheduler,
        accuracy_fn=accuracy_fn,
        compute_full_range_test=args.do_eval,
        max_range_test_length=args.max_test_length,
        min_range_test_length=args.min_test_length,
        range_test_total_batch_size=args.range_test_total_batch_size,
        range_test_sub_batch_size=args.range_test_sub_batch_size,
        max_grad_norm=args.max_grad_norm,
        is_autoregressive=args.autoregressive,
        early_stopping_loss=args.early_stopping_loss,
        early_stopping_patience=args.early_stopping_patience,
        early_stopping_min_steps=args.early_stopping_min_steps,
        early_stopping_consecutive=args.early_stopping_consecutive,
    )

    training_worker = training.TrainingWorker(training_params, use_tqdm=args.use_tqdm, device=device)
    results, eval_results, _ = training_worker.run()

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    run_name = args.run_name or f"{args.model}_{args.task}_{int(time.time())}"
    log_path = save_dir / f"{run_name}.json"
    record = {
        "run_name": run_name,
        "config": vars(args),
        "train_logs": results,
        "eval_results": eval_results,
    }
    log_path.write_text(json.dumps(record, indent=2, default=float))
    print(f"[LOG] saved to {log_path}")


if __name__ == "__main__":
    main()
