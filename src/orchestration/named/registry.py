"""Map a family ID to its lightweight experiment definitions."""

from importlib import import_module

from orchestration.suite_registry import WORKER_SCRIPTS

FAMILIES = {
    "standard-8k": "standard_8k:Standard8k",
    "paper-sps": "paper_reproduction:PaperSPS",
    "paper-sps-benchmarks": "paper_benchmarks:PaperBenchmarks",
    "qwen3-base-paper-benchmarks": "paper_benchmarks:BaseModelBenchmarks",
    "qwen-slot": "qwen_slot:SlotRun",
    "qwen-slot-mtp": "qwen_slot_mtp:SlotMTPRun",
    "qwen-slot-orthrus": "qwen_slot_orthrus:SlotOrthrusRun",
    "qwen-slot-onpolicy": "qwen_slot_onpolicy:QwenSlotOnpolicy",
    "sps-xl-anchors": "sps_xl_anchors:DraftProbe",
    "sps-xl-onpolicy": "sps_xl_onpolicy:SpsXlOnpolicy",
    "xl-chat-data": "xl_chat_data:XlChatData",
    "xl-chat-train": "xl_chat_train:XlChatTrain",
    "xl-chat-eval": "xl_chat_eval:XlChatEval",
    "xl-chat-drafter": "xl_chat_drafter:XlChatDrafter",
    "xl-chat-drafter-ce": "xl_chat_drafter_ce:XlChatDrafterCE",
    "qwen3-instruct-spec-bench": "spec_bench:SpecBenchEval",
    **dict.fromkeys(WORKER_SCRIPTS, "shared"),
    "qwen3-base-long-ce": "base50",
    "qwen3-base-sps-adapters": "qwen_adapter_run",
    "qwen3-base-sps-adapters-mlp": "qwen_adapter_run",
    "qwen3-instruct-cosine": "sched_config",
    "qwen3-instruct-extended": "sched_config",
    "qwen3-instruct-parallel-ifeval": "ifeval_config",
    "qwen3-instruct-real-readout-mtp": "real_readout_run",
    "instruct-response-provenance": "provenance_prepare",
    "paper-evidence-followup": "sampling_audit",
    "vllm-sps-qwen3": "vllm_sps_config",
    "vllm-sps-benchmark": "serving_benchmark",
    "vllm-sps-cudagraphs": "serving_benchmark",
    "vllm-sps-draft-sweep": "draft_sweep",
    "qwen4b-drafter": "qwen4b_drafter",
    "dflash-mask-ablation": "dflash_mask_ablation",
    "dflash-reproduction": "dflash_repro_train:HardDFlash",
    "dflash-soft-kd": "dflash_kd_train:SoftKD",
    "qwen3-teacher-cap-probe": "teacher_cap_probe",
    "qwen35-unloop-cap-compare": "qwen35_cap_compare",
}


def family_definition(family):
    module_name, _, class_name = FAMILIES[family].partition(":")
    module = import_module("experiments." + module_name)
    return getattr(module, class_name) if class_name else module


def family_runs(family):
    definition = family_definition(family)
    runs = {}
    for run in definition.launches(family):
        key = (run.name, run.phase)
        if key in runs:
            raise ValueError(f"Duplicate {run.phase} run {family}/{run.name}")
        runs[key] = run
    return runs
