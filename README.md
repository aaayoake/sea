# ESConv Dual-Adapter Training and Fresh Conversation Rollouts

This project fine-tunes role-specific LoRA adapters on ESConv using one shared LLaMA base model:

- **Seeker adapter:** simulates a person seeking emotional support.
- **Supporter adapter:** responds as a compassionate peer supporter.

ESConv is used as role-specific SFT data. The training examples include preceding dialogue turns so each role learns to respond in context. At rollout time, the prompts do **not** contain an ESConv transcript: the seeker starts from a fresh scenario and the two roles alternate using their newly generated conversation as context.

## Prepare training data

The cluster jobs expect the already-downloaded `esconv_train.json` file in the project directory. `download_datasets.py` is only for obtaining that file on a machine that can access Hugging Face; it is not run by the Slurm jobs.

```bash
python download_datasets.py
```

Generate both role-specific datasets:

```bash
python prepare_datasets.py
python prepare_esconv_supporter.py
```

The baseline preprocessors use the same deterministic dialogue-level train/validation split. The seeker dataset targets `usr` turns; the baseline supporter dataset targets `sys` turns. These baseline prompts contain role instructions and prior conversation context, but no conversation-stage labels.

The original Supporter data and adapter remain the unconditioned baseline. To create a separate Supporter dataset conditioned on all eight ESConv strategy labels and a derived conversation stage, run:

```bash
python prepare_esconv_supporter.py --strategy-conditioned
```

This writes `data/esconv_supporter_strategy_sft_{train,val}.jsonl`. Each raw labeled Supporter turn is a distinct target, including adjacent Supporter turns that the baseline preprocessing merges. The first Supporter turn is `opening`; subsequent Supporter turns are assigned to `early`, `middle`, or `late` by their relative position. ESConv has no explicit stage annotation, so these stage labels are derived. The six generation strategies are Restatement or Paraphrasing, Reflection of feelings, Affirmation and Reassurance, Providing Suggestions, Information, and Self-disclosure; Question and Others are retained during training.

## Train adapters

Prepare the role-specific files once before training. Training jobs only read these files and check that the selected role's train and validation files exist; they do not rewrite them.

Submit one Slurm job per role:

```bash
SEEKER_JOB=$(sbatch --parsable sbatch/train_sft.sbatch seeker)
SUPPORTER_JOB=$(sbatch --parsable sbatch/train_sft.sbatch supporter)
echo "Seeker job: $SEEKER_JOB"
echo "Supporter job: $SUPPORTER_JOB"
```

Submit the jobs from the project directory (the directory containing `data/`). They use Slurm's `SLURM_SUBMIT_DIR` as the working directory. The scripts set `CONDA_PKGS_DIRS` to scratch and set `HF_HOME` to the course's shared, read-only model cache (`/storage/ice1/0/4/lheck6/CS6604_ECE6256/hf_cache`). They run Python directly from `$HOME/.conda/envs/sea/bin/python`, avoiding Conda activation in the batch shell. If the environment is elsewhere, set `ENV_PREFIX` when submitting. The cached model ID is `meta-llama/Llama-3.1-8B-Instruct` by default; override it with `MODEL_ID` if needed. Hugging Face/Transformers are in offline mode. Training uses SDPA attention, gradient checkpointing, a micro-batch of 1, and accumulation over 16 batches to reduce GPU memory use.

The seeker and supporter jobs read separate prepared datasets and write to separate checkpoint directories: `checkpoints/<job-id>/seeker/` and `checkpoints/<job-id>/supporter/`. This prevents a new training run from overwriting previous adapters, and the jobs can be submitted at the same time. Slurm may queue one if there is not another available GPU. Save the two job IDs printed above.

| Role | Training data | Adapter output |
|---|---|---|
| `seeker` | `data/esconv_sft_train.jsonl`, `data/esconv_sft_val.jsonl` | `checkpoints/<seeker-job-id>/seeker/` |
| `supporter` | `data/esconv_supporter_sft_train.jsonl`, `data/esconv_supporter_sft_val.jsonl` | `checkpoints/<supporter-job-id>/supporter/` |
| `supporter strategy` | `data/esconv_supporter_strategy_sft_train.jsonl`, `data/esconv_supporter_strategy_sft_val.jsonl` | `checkpoints/<supporter-job-id>/supporter/` |

Submit the conditioned Supporter run separately so the baseline Supporter adapter is untouched:

```bash
STRATEGY_SUPPORTER_JOB=$(sbatch --parsable sbatch/train_sft.sbatch supporter strategy)
echo "Strategy-conditioned Supporter job: $STRATEGY_SUPPORTER_JOB"
```

### Compare strategy-conditioned Supporter turns with validation

After training, generate responses from the exact pre-turn context of held-out validation Supporter turns. Each generated response is paired with its human target and grouped by the target's derived stage and ESConv strategy. By default, generation samples up to 25 turns per stage/strategy cell; pass `0` to use every eligible turn.

```bash
python generate_supporter_strategy_eval.py \
  --adapter-dir "checkpoints/${STRATEGY_SUPPORTER_JOB}/supporter/best" \
  --val-file esconv_val.json \
  --output-file "eval_outputs/supporter_strategy_val_${STRATEGY_SUPPORTER_JOB}.jsonl" \
  --max-per-cell 25
```

To generate one specific strategy only, pass its exact label instead of `all`, for example:

```bash
python generate_supporter_strategy_eval.py \
  --adapter-dir "checkpoints/${STRATEGY_SUPPORTER_JOB}/supporter/best" \
  --val-file esconv_val.json \
  --output-file "eval_outputs/supporter_reflection_val_${STRATEGY_SUPPORTER_JOB}.jsonl" \
  --strategy "Reflection of feelings" \
  --max-per-cell 25
```

The JSONL output contains the source dialogue/turn indices, stage, strategy, context, generated response, and exact human response. A companion `.summary.json` reports overall, per-strategy, and per-stage/strategy word-count distributions; these length summaries are not a semantic-quality or strategy-adherence score. Validation opening-stage examples for several strategies are very sparse, so treat those cells as descriptive and rely more on the strategy-level aggregates.

For a Slurm-managed generation run, the equivalent wrapper is `sbatch/generate_supporter_strategy_eval.sbatch`.

### Generate stage-aware full conversations

Use the strategy-conditioned Supporter job ID with the validation rollout script's final `stage` option. The selected six strategies are sampled at each Supporter turn according to their stage-specific frequencies in `esconv_train.json`. The strategy and derived stage are recorded on every generated Supporter transcript turn. The default `native` mode leaves existing rollouts unchanged; direct stage-mode runs also use a separate default output filename.

```bash
sbatch sbatch/generate_val_conversations.sbatch \
  "$SEEKER_JOB" "$STRATEGY_SUPPORTER_JOB" 50 vanilla best baseline stage
```

Or run `generate_val_conversations.py` directly in a GPU-enabled session with `--supporter-strategy-mode stage` and the same strategy-conditioned Supporter adapter path.

### Retrain Seeker with fuller-response guidance

To test the soft fuller-response instruction without overwriting the baseline data or adapter, prepare a separate Seeker dataset and submit a separate training job:

```bash
python prepare_datasets.py --response-style fuller
NEW_SEEKER_JOB=$(sbatch --parsable sbatch/train_sft.sbatch seeker fuller)
echo "Fuller-response Seeker job: $NEW_SEEKER_JOB"
```

This writes `data/esconv_sft_fuller_train.jsonl` and `data/esconv_sft_fuller_val.jsonl`, using the same deterministic dialogue split and human response targets as the baseline. The new adapter is saved under its own Slurm job ID.

## Generate complete conversations

After both training jobs complete successfully and their `best` adapters exist, pass their Slurm job IDs to evaluation:

```bash
sbatch sbatch/eval_nrc.sbatch "$SEEKER_JOB" "$SUPPORTER_JOB"
```

By default, the script creates fresh scenario seeds by combining topics, emotions, and original scenario descriptions defined in the rollout script. They are not selected from ESConv train or validation dialogues. The seeker adapter generates the opening message in its own words, then the supporter and seeker take turns. Each role receives the scenario instructions relevant to it and only the conversation generated so far. The supporter does not receive the seeker's private scenario/backstory, just as a real agent would not.

`--min-turns` and `--max-turns` count supporter/seeker exchange rounds after the initial seeker opening. Thus, six rounds produce one seeker opening plus six supporter replies and six seeker replies.

To supply your own scenario seeds, pass `--scenario-file path/to/scenarios.jsonl`. Each non-empty line must be a JSON object with non-empty string fields `problem`, `emotion`, and `situation`. For example:

```json
{"problem":"work","emotion":"uncertainty","situation":"A recent change in responsibilities has left me unsure what is expected."}
```

The output contains paired transcripts: the supporter adapter is used in both, while the seeker is generated once with the seeker adapter and once with the unadapted base model. This allows comparison of seeker fine-tuning while holding the supporter constant.

The default `--seeker-prompt vanilla` keeps the original seeker prompt for baseline runs. To opt into reproducible, scenario-grounded seeker personas, use `--seeker-prompt persona`. Personas include four categorical interaction traits (disclosure openness, assertiveness, interpersonal trust, and emotional reactivity), a separate verbosity style, and four dynamic state values (distress, perceived responsiveness, disclosure readiness, and frustration). When present in a custom scenario JSONL, `initial_emotion_intensity` must be between 1 and 5; the ESConv validation rollout reads it from `survey_score.seeker.initial_emotion_intensity`. After each supporter reply, lightweight lexical and word-overlap heuristics estimate validation, relevance, misunderstanding, and pressure, then make small state updates. These are exploratory heuristics, not validated psychological measures. Current state and signal estimates are recorded on persona-mode seeker turns. Persona instructions remain private to the seeker, and the supporter still receives only the conversation. The opt-in `persona_paced` variant adds explicit rules for opening with the concern, elaborating on answers when comfortable, and avoiding repetitive closings; it leaves both vanilla and persona unchanged. To run persona evaluation through Slurm (the default remains vanilla), append `persona`:

```bash
sbatch sbatch/eval_nrc.sbatch "$SEEKER_JOB" "$SUPPORTER_JOB" persona
```

Persona mode writes separate `live_rollouts_persona.jsonl` and `nrc_eval_report_persona.json` files, leaving the vanilla outputs intact. Use `persona_paced` in place of `persona` to run the opt-in pacing variant; it writes `_persona_paced` outputs. Persona generation is not applied to SFT preparation, so the existing training data and vanilla baseline remain unchanged.

The same prompt options are available for held-out validation scenarios; append `persona` or `persona_paced` after the conversation count:

```bash
sbatch sbatch/generate_val_conversations.sbatch \
  "$SEEKER_JOB" "$SUPPORTER_JOB" 50 persona
```

To generate exactly three conversations using only the final seeker adapter (no base-seeker comparison), submit:

```bash
sbatch sbatch/generate_dialogues.sbatch <SEEKER_JOB_ID> <SUPPORTER_JOB_ID>
```

The script loads each job's `final` adapter and writes three fresh conversations to `eval_outputs/final_seeker_dialogues_<rollout-job-id>.jsonl`.

### Generate conversations from validation scenarios

To seed complete conversations with held-out ESConv problems and situations while letting the seeker express feelings naturally, submit:

```bash
sbatch sbatch/generate_val_conversations.sbatch \
  <SEEKER_JOB_ID|base> <SUPPORTER_JOB_ID> [NUM_CONVERSATIONS] \
  [vanilla|persona|persona_paced] [best|final] [baseline|moderate|elaborate]
```

The script samples 50 records by default from `esconv_val.json` (195 records in the current validation file). Vanilla mode gives the model each record's problem category and situation, omitting the original emotion category and intensity as before. Persona mode additionally grounds the Seeker in the record's `emotion_type` and `survey_score.seeker.initial_emotion_intensity`. The original dialogue is never included in generation. The Supporter adapter and newly generated dialogue are used for the alternating support turns. Each conversation has 16–24 supporter/seeker exchange rounds after the seeker's opening.

Use a numeric Seeker training job ID for SFT, or the literal `base` to use the unadapted base model as Seeker. The checkpoint kind selects `best` or `final` for the Supporter, and also the Seeker when using SFT. `baseline`, `moderate`, and `elaborate` verbosity settings apply to vanilla prompts; persona prompts use the verbosity sampled as part of each persona. `persona_paced` is an opt-in persona variant that adds explicit opening, yes/no answer, disclosure, pushback, and non-repetitive closing guidance. It does not change `vanilla` or the existing `persona` prompt.

To try the paced SFT Seeker on the same 100 validation scenarios:

```bash
SUPPORTER_JOB_ID=YOUR_SUPPORTER_TRAIN_JOB_ID

sbatch sbatch/generate_val_conversations.sbatch \
  7438659 "$SUPPORTER_JOB_ID" 100 persona_paced best
```

The output is written to `eval_outputs/val_live_rollouts_persona_paced_<rollout-job-id>.jsonl`.

For the four-condition comparison (base-moderate, base-elaborate, SFT-vanilla, SFT-persona), submit:

```bash
SUPPORTER_JOB_ID=YOUR_SUPPORTER_TRAIN_JOB_ID

sbatch sbatch/generate_val_conversations.sbatch \
  base "$SUPPORTER_JOB_ID" 100 vanilla best moderate
sbatch sbatch/generate_val_conversations.sbatch \
  base "$SUPPORTER_JOB_ID" 100 vanilla best elaborate
sbatch sbatch/generate_val_conversations.sbatch \
  7438659 "$SUPPORTER_JOB_ID" 100 vanilla best
sbatch sbatch/generate_val_conversations.sbatch \
  7438659 "$SUPPORTER_JOB_ID" 100 persona best
```

All four jobs use seed 42, so they select the same validation scenarios and turn counts. Base-style outputs include the mode and verbosity in the filename; SFT baseline filenames retain the existing `val_live_rollouts_<prompt>_<job-id>.jsonl` pattern. Each record records the Seeker mode, prompt, actual verbosity, source index, and generated transcript, but no human reference transcript or inferred emotion label. These generated dialogues are alternative simulations, not expected replicas of the held-out conversations.

## Evaluate

The NRC evaluation reads paired live transcripts and compares emotion-word frequencies and word counts for base-Seeker and SFT-Seeker responses. It also accepts validation-seeded rollouts containing either Seeker transcript; with `--reference-file esconv_val.json`, it compares the generated base or SFT Seeker turns to the matching human Seeker turns. Without a reference file, the reports are descriptive profiles, not measures of conversational quality.

### Diagnose Seeker response length

To isolate the effect of SFT and prompt wording on response length, submit a paired, one-turn ablation:

```bash
sbatch sbatch/ablate_seeker_verbosity.sbatch <SEEKER_JOB_ID> [MAX_SAMPLES] [best|final]
```

The default is 100 held-out Seeker contexts, using the `final` adapter. Each context is evaluated with the same decoding settings under six prompt-only conditions: base and SFT, each with brief, moderate, or elaborate response guidance. Only the verbosity instruction changes between styles; the original vanilla prompt and training data are not changed. The script writes paired raw generations and word counts to `eval_outputs/seeker_verbosity_ablation_<job-id>.jsonl`, plus average/median lengths, short-response rates, and paired differences from SFT-moderate to a summary JSON. Set `MAX_SAMPLES` to `0` to use the full validation file. This is a one-turn diagnostic on held-out human conversation histories, not a multi-turn rollout.

The ablation JSONL includes its human response targets and all four generated variants, so evaluate it without `--reference-file`:

```bash
python eval_nrc.py \
  --input-file eval_outputs/seeker_verbosity_ablation_<job-id>.jsonl \
  --report-file eval_outputs/nrc_verbosity_ablation_<job-id>.json \
  --lexicon-path /path/to/NRC-Emotion-Lexicon-Wordlevel-v0.92.txt
```

The report includes the standard base-vs-SFT summary using the moderate conditions, plus NRC statistics for every verbosity condition. The ablation's record indices do not refer to `esconv_val.json`.

After the fuller-response adapter finishes training, compare it with the original adapter on the same held-out contexts:

```bash
sbatch sbatch/compare_seeker_sft_adapters.sbatch \
  <OLD_SEEKER_JOB_ID> "$NEW_SEEKER_JOB" 100 final
```

This tests the old and retrained adapters against both the baseline and fuller prompts, plus the base model for each prompt. The comparison JSONL can be scored with `eval_nrc.py` without `--reference-file`; its human targets are included inline.

SFT preprocessing now removes oldest complete history turns when needed to keep the full target response within `--max-seq-len`; training logs how many examples required this. It raises an error rather than silently truncating a target if the remaining prompt and response still do not fit. Llama 3 generation stops on both EOS and end-of-turn tokens.

NRC scoring only needs the generated JSONL and runs on CPU. To score an existing rollout without loading a model or requesting a GPU, submit:

```bash
sbatch sbatch/eval_nrc_report.sbatch [INPUT_JSONL] [REPORT_JSON] [REFERENCE_JSONL] [true|false]
```

By default, it reads `eval_outputs/live_rollouts.jsonl` and writes `eval_outputs/nrc_eval_report_<evaluation-job-id>.json`. The optional fourth argument enables mainbody-only scoring when set to `true`. This excludes greeting-only Seeker turns and Seeker turns from the first short explicit farewell onward; embedded greetings and nonterminal thanks remain. The filter changes NRC scoring only, not the rollout JSONL. For example:

```bash
sbatch sbatch/eval_nrc_report.sbatch \
  eval_outputs/val_live_rollouts_persona_paced_<job-id>.jsonl \
  eval_outputs/nrc_persona_paced_mainbody_<job-id>.json \
  esconv_val.json true
```

The equivalent local command is:

```bash
python eval_nrc.py \
  --input-file eval_outputs/val_live_rollouts_persona_paced_<job-id>.jsonl \
  --reference-file esconv_val.json \
  --report-file eval_outputs/nrc_persona_paced_mainbody_<job-id>.json \
  --mainbody-only
```

This is separate from `sbatch/eval_nrc.sbatch`, which first generates new paired rollouts using the seeker and supporter adapters and therefore requests a GPU. The report JSON is saved under `eval_outputs/`; the Slurm `.out` file contains the printed summary and the report path.

If the installed NRCLex package cannot find its bundled lexicon, provide the official NRC Word-Level Emotion Lexicon file explicitly. For a local run:

```bash
python eval_nrc.py \
  --input-file eval_outputs/live_rollouts.jsonl \
  --report-file eval_outputs/nrc_eval_report.json \
  --lexicon-path /path/to/NRC-Emotion-Lexicon-Wordlevel-v0.92.txt
```

Alternatively, set `NRC_LEXICON_PATH` to that file path; the Python evaluator and CPU Slurm script both honor it.

For validation-seeded rollouts, pass the validation JSONL as a reference file to compare generated seeker NRC frequencies with the matching human seeker transcripts:

```bash
python eval_nrc.py \
  --input-file eval_outputs/val_live_rollouts_<rollout-job-id>.jsonl \
  --reference-file esconv_val.json \
  --report-file eval_outputs/nrc_val_report.json \
  --lexicon-path /path/to/NRC-Emotion-Lexicon-Wordlevel-v0.92.txt
```

The comparison matches by `source_index`, checks that the problem and situation match the referenced validation record, and uses only `usr` turns from the human dialogue. The report includes pooled NRC frequencies and a `per_conversation` section with per-scenario NRC profiles, per-category/mean Dice, and turn and word counts. NRC Dice scores compare emotion-word frequencies; they are descriptive and do not assess transcript-level semantic equivalence. No emotion-label prediction or accuracy metric is used. The same reference comparison is available in the CPU Slurm script by passing `esconv_val.json` as its third argument.

## Dependencies and runtime

Install packages from `requirements.txt` in the cluster environment. The Slurm scripts assume jobs are submitted from the project directory, the local dataset and model directory are present, and training/rollout have a CUDA-capable GPU.
# sea
# sea
