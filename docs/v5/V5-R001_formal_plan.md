# V5-R001 formal experiment plan (draft for owner freeze)

Status: **DRAFT_FOR_OWNER_FREEZE** — no formal run is authorized by this document
(`V5_R001_FORMAL_TRAINING_AUTHORIZED: NO`). The owner's freeze signature and a separate launch
authorization are both required.

Date: 2026-12-30 · Branch `v5-process-verified-rl` · Supersedes the fly122 10 GB platform
assumption of rev. 3. Design of record: `docs/v5/V5-R001_preregistration_draft.md` (rev. 4);
evidence: `docs/v5/V5-R001_prelaunch_audit_v2.md`.

## 0. What changed and why this plan exists

1. **The 10 GB card is out.** On fly122 (RTX 3080 10 GB) no configuration inside the owner's
   §10.2 allowed-knob list completes one optimizer step: the measured static training state is
   8.88 GiB (596 049 920 params) on a 9.64 GiB-usable card (`STOP_FOR_OWNER`, §12 of the
   2026-09-27 directive; audit v2 §S1).
2. **Owner decision 2026-12-30: fly90 (RTX 3090 24 GB) is the V5-R001 compute node**; the V5
   registry `host_policy` is amended accordingly.
3. **S0–S3 were re-run on fly90 and all PASSED** (`9840e98`, artifacts under
   `experiments/results/v5_r001_smoke/`):
   - S0 passed, 0 violations;
   - S1: attempt 1 `FAILED` at vLLM KV-cache sizing (`gpu_memory_utilization=0.30` is a 10 GB
     value: 0.41 GiB available vs 0.55 GiB needed for `max_model_len=5120`); attempt 2
     **`SUCCESS`** after exactly one allowed knob (`gpu_memory_utilization 0.30 → 0.60`):
     3 optimizer steps, 874.5 s total, peak 24 089 MiB;
   - S2 **PASSED**: λ=0 and λ=1 self-checks exact (`max_abs_lambda0_delta=0.0`,
     `max_abs_lambda1_delta=0.0`, `lambda0_equals_pinned_drgrpo=true`,
     `lambda1_equals_frozen_additions=true`, `prompt_rows_identical=true`), `loss_delta=5.99e-06`,
     `gradient_delta=1.30e-03`;
   - S3 **PASSED**: online counters + oracle archive (7 records, 97 424 B), `infra_censored=0`.
4. This plan freezes the platform and operational protocol, lists the remaining owner choices,
   prices the run from measured numbers, and lists the tooling to build before launch.

## 1. Platform and frozen configuration (both arms identical)

- **Host**: fly90, NVIDIA RTX 3090 24 GiB (82 SM, 62 GiB RAM), Linux, ~1.9 TB free disk.
- **Verifier**: local dedicated instance `tinylean-rl-lean-oracle-v5` @ `http://127.0.0.1:8020`,
  pinned image digest `sha256:588a2cbb…3ffd9` (identical to the fly122 instance),
  `LEAN_SERVER_MAX_REPLS=1`, `LEAN_SERVER_MAX_REPL_USES=-1`, `LEAN_SERVER_MAX_REPL_MEM=8G`,
  16 GiB memory / 32 GiB memory+swap, `LEAN_SERVER_ENVIRONMENT=prod`; cold canary warmup
  (164 s measured 2026-12-30) before any stage; `/health` gate.
- **Stack**: torch 2.7.0+cu126, vllm 0.9.1, ray 2.48.0, transformers 4.53.3, verl 0.5.0.dev0
  (`third_party/kimina-prover-rl` @ `e16b605e`), identical to fly122
  (`experiments/manifests/p3_0_environment.yaml`).
- **Data**: consumed training prompts only —
  `data/processed/p3_promptset/prompt_sets/AI-MO/Kimina-Prover-Promptset/train.parquet`
  (sha256 `6950337b…`), `data.shuffle=False` (fixed order), `filter_overlong_prompts=True`,
  `max_prompt_length=1024`. No holdout contact during training.
- **Model**: `models/weights/kimina_distill_0_6b` (596 049 920 params, bf16, tokenizer.json
  sha256 `aeb13307…`); both arms restart from theta0 (no warm start from any smoke artifact).
- **Intervention**: frozen rev. 3 §3/§4/§7 — `λ=1`, `φ = +1 / −0.05 / −0.10`,
  `A_outcome_i = g_i − ḡ` (valid candidates only), `A_process_i,j = φ_i,j − ḡ` at the first
  token of each tactic, precedence `d2 > d1 > success`, infra censoring identical in both arms.
  No λ tuning, no φ centering, no response-level summation, no normalization search.
- **Frozen execution stack** (the S1/S2/S3 stack, both arms):
  - memory knobs: `enable_gradient_checkpointing=True`, `enable_activation_offload=True`,
    `param_offload=True`, `optimizer_offload=True`, `use_dynamic_bsz=True`,
    `ppo_micro_batch_size_per_gpu=1`, `ppo_max_token_len_per_gpu=5120`,
    `log_prob_micro_batch_size_per_gpu=1`, `log_prob_max_token_len_per_gpu=5120`,
    `max_num_batched_tokens=5120`, `max_model_len=5120`, `max_num_seqs=1024` (pinned default),
    `use_remove_padding=True`, `enforce_eager=False`, `free_cache_engine=True`,
    **`gpu_memory_utilization=0.60`** (S1 attempt 2; the 10 GB value 0.30 fails KV sizing on
    the 24 GB card);
  - optimization: AdamW lr 2e-6, `ppo_mini_batch_size=4`, `loss_agg_mode=seq-mean-token-sum-norm`,
    `clip_ratio_low=0.2`, `clip_ratio_high=0.3`, `use_kl_loss=False`, `entropy_coeff=0`,
    `norm_adv_by_std_in_grpo=False`, no reference model;
  - rollout: `data.train_batch_size=4`, `data.max_response_length=4096`,
    `actor_rollout_ref.rollout.n=8` → **32 sequences/step** (formal; the smokes ran n=4 = 16),
    temperature 1.0, top_p 1.0, TP=1;
  - trainer: `n_gpus_per_node=1`, `nnodes=1`, checkpoint grid via `trainer.save_freq`,
    `test_freq=-1`, `val_before_train=False`.

## 2. Owner decisions still OPEN at freeze

| item | recommendation | basis |
|---|---|---|
| horizon | **60 steps** (fallback 40) | 60 × ~144 s ≈ 2.4 h/run; 40 ≈ 1.6 h/run (§3.1) |
| seeds | **2 paired seeds per arm** (e.g. {1, 2}); seed → data order + sampling schedule frozen in the preregistration | draft §11 |
| holdout N | **192** | power v2: 80 % detectable Δrate 3.13–3.47 pp, pass@8 4.24–5.97 pp; H1 capacity 128/192/256 |
| primary endpoint | continuous theorem-level rate Δ (with pass@8 McNemar companion) | power v2 §14.5 |
| practical gate | **proposed**: Δrate ≥ +3.1 pp with family-component bootstrap 95 % CI lower > 0; pass@8 one-sided exact McNemar p ≤ 0.05; length battery must not explain the gain away | NOT frozen — owner |
| checkpoint grid | primary: **theta0 + the 4 finals** (5 models); optional mid-run grid (e.g. step 30) adds 4 models | §3.2 |
| evaluation concurrency | `LEAN_SERVER_MAX_REPLS=1` serialized (frozen verifier identity) | draft §8 |

## 3. Compute budget (measured on fly90, 2026-12-30)

### 3.1 Training

Measured at n=4 (smoke stack):

| observation | value |
|---|---|
| S1 step 2 / step 3 (steady state) | 78.7 s / 59.4 s (gen 49.9 / 40.1, update_actor 10.1 / 9.9, old_log_prob 3.0 / 2.7, adv 15.7 / 6.6) |
| S1 step 1 | 575.4 s (`update_actor` 522.3 s — one-time outlier, not reproduced in the single-step S2/S3 runs) |
| S2 single-step conditions | 231.1 s (λ=0) / 199.5 s (λ=1) total incl. ~140 s startup; step ≈ 59 s |
| S3 single step | 201.3 s total; step 59.1 s |
| peak VRAM | S1 24 089 MiB (of 24 576); S2 18 129; S3 14 773 |

Formal n=8 anchor (same 3090, V1 frozen shape; `experiments/manifests/p3_0_complete.yaml`):
step 136.4 s (gen 53.9, reward_async 49.4, old_log_prob 4.6, update_actor 11.1,
save_checkpoint 17.2, reshard 0.5); 30-step mean at steps 31–60 = **143.6 s/step**.

| configuration | training wall clock |
|---|---|
| 2 seeds × 2 arms × 60 steps | 60 × 143.6 s × 4 ≈ **9.6 h** |
| 2 seeds × 2 arms × 40 steps | 40 × 143.6 s × 4 ≈ **6.4 h** |
| 1 seed × 2 arms × 60 steps (pilot fallback) | ≈ 4.8 h |

n=8 has not yet been timed on the V5 stack on fly90 (smokes ran n=4); the launch preflight
includes a 1-step n=8 runtime/memory check before the four runs.

### 3.2 Evaluation

Holdout N = 192 × n = 8 = **1 536 candidates per evaluated model**.

- V1 eval anchor (`p3c_fixed_eval.yaml`): 512 candidates = 2 453–4 506 s total, of which
  1 721–3 766 s verification → ≈ **2.0–3.8 h per model**.
- V5 Phase-B info-tree anchor: 9.85 s/candidate serialized (worst case ≈ 4.2 h per model);
  live training rewards were far cheaper (5–17 s per 16-candidate step; 0.3–1.1 s/row).
- 5 models (theta0 + 4 finals): ≈ **5–19 h**; each optional mid-run checkpoint adds 1–4 h.

Total (training + 5-model evaluation): roughly **12–28 h** wall clock on the 3090, depending
on the horizon, checkpoint grid and the measured evaluation rate.

## 4. Run protocol (order of operations, all on fly90)

0. **Freeze (owner)**: resolve §2; write `V5-R001_preregistration.md` with every OPEN
   resolved; registry entry `PREREGISTERED`; freeze the config snapshot, seed schedule and
   hashes; owner signature. **Launch authorization is a separate act.**
1. **Preflight**: GPU idle, oracle `/health` + warmup canary, image digest, model/tokenizer/data
   hashes, clean git HEAD, no leftover processes, disk ≥ 100 GB; record a preflight JSON incl.
   the 1-step n=8 runtime/memory sanity (consumed prompts only; no scientific read).
2. **Training runs** (2 arms × 2 paired seeds = 4 runs, sequential):
   order (control, seed1) → (treatment, seed1) → (control, seed2) → (treatment, seed2);
   identical frozen configuration except `algorithm.r001_lambda` (0 vs 1);
   checkpoints at the frozen grid + final (`trainer.save_freq`); no early stopping, no selection;
   each run records its log, rollout data, `R001_STATS`/`R001_REWARD`/`R001_SELFCHECK` lines,
   peak VRAM and wall clock.
3. **Raw freeze**: hash every training artifact; archive to both hosts (rename-only, never delete).
4. **Evaluation**: theta0 + frozen checkpoints on the H1 holdout (N × n=8) with the frozen
   sampling protocol (temperature 1.0, top_p 1.0, max_response 4096), the same per-model seed
   schedule, the pinned verifier and the same timeout policy; raw eval recorded per model with
   length diagnostics (mean/median/P90/P95 tokens, tactics, EOS, truncation, successful/failed
   lengths).
5. **Canonical analysis (exactly once, after raw freeze)**: paired endpoints (theorem-level
   rate Δ with family-component bootstrap; pass@8 exact McNemar), length-safety battery,
   mechanism endpoints (IGR, process-active groups, all-fail reactivation, per-class credit
   coverage, censored-mapping counts) → classification
   `A_CAPABILITY_GO / B_PROCESS_ONLY / C_NO_METHOD_GAIN / D_INCONCLUSIVE`.
6. **Result + STOP**: record the result, commit/push/sync, report; no post-outcome rescue.

Stop rules during runs: bounded verifier recovery per the frozen policy; any unrecoverable
failure → `STOP_FOR_OWNER`; never re-roll, re-draw or re-cut the denominator.

## 5. Tooling to build before step 2 (tested; needs no holdout contact)

1. **Formal runner** — generalize `scripts/v5_r001_smoke.base_overrides` (the S1/S2/S3 stack)
   to the formal settings: `steps=H`, `n=8`, checkpoint grid via `trainer.save_freq`, formal
   project/run names, frozen seed schedule, per-arm/per-seed ids. Reuses
   `scripts/v5_r001_train.py` and the existing `R001TaskRunner`/reward stack unchanged.
2. **Checkpoint export** — FSDP → HF weights for evaluation (V1 precedent
   `scripts/p3c_export_checkpoint.py`).
3. **Evaluation driver** — H1 holdout evaluator on the frozen sampling policy + the pinned
   oracle (`tinylean_rl.verifier.kimina`, `MAX_REPLS=1`), raw JSONL per model, length
   diagnostics, resumable.
4. **Canonical analyzer** — the §4.5 paired statistics on the raw eval; one invocation after
   the raw freeze; writes the result artifact.
5. **Preflight checker + tests** — GPU/oracle/hashes/tree/disk gates, fixtures.
6. **Freeze artifacts** — `V5-R001_preregistration.md`, seed schedule, config snapshot manifest.

## 6. Exposure boundaries (unchanged)

- No capability holdout contact before launch authorization; the 93-component V3 reserve stays
  sealed and is never unsealed; no sealed-reserve contact.
- No new process oracle, surface or parser heuristic; no λ tuning, φ centering, response-level
  summation or normalization search; no retrospective change to frozen V5-P001 artifacts.
- `V5_R001_FORMAL_TRAINING_AUTHORIZED: NO` until the owner's freeze and launch act.

## 7. Launch record (2026-12-30 ~23:30 CST, owner-ordered overnight run)

- **Authorization.** Owner instruction 2026-12-30 ~23:30 CST: run the formal experiment unattended
  overnight as a detached background process; reviewed in the morning.
- **Executed settings** (the plan's fallback choices for the overnight window; also in the registry
  `formal_run_20261230` block): horizon **40 steps**, **save_freq 20** (checkpoints at
  `global_step_20` and `global_step_40`), `rollout.n=8`, `gpu_memory_utilization=0.60`, paired
  seeds **1 and 2** via `+data.seed` with `data.shuffle=True` (the only configurable seed in this
  pinned build; the FSDP rollout engine seed is fixed at 0, per V1 `seed_control_audit`),
  `trainer.resume_mode=disable`.
- **Preflight (n=8, 1 step).** SUCCESS: 513.3 s total, step 373.7 s (gen 69.4, old_log_prob 5.0,
  update_actor 19.4, adv/reward wait 279.8), peak 15 277 MiB; 32 candidates, mapped 142,
  no_code 18. The info-tree reward wait is the dominant, highly variable term (14 submitted
  candidates took 279.7 s in this batch) — it sets the overnight horizon choice.
- **Runner.** `scripts/v5_r001_formal.py all --steps 40 --save-freq 20`, run as a `systemd --user`
  transient unit `v5-r001-formal.service` (user `Linger=yes`, so it survives session close; stdout
  appended to `runs/v5_r001_formal/all.log`). Sequential schedule
  control-seed1 → treatment-seed1 → control-seed2 → treatment-seed2; `runs/v5_r001_formal/status.json`
  is rewritten after every run; a failed/OOM/timed-out run stops the schedule (`stopped` field).
- **Not yet done (next).** H1 holdout evaluation (N=192 × n=8; theta0 + finals) and the canonical
  analyzer.
