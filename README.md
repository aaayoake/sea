# ESConv Dual-Adapter Training and Fresh Conversation Rollouts

This project fine-tunes role-specific LoRA adapters on ESConv using one shared LLaMA base model:

- **Seeker adapter:** simulates a person seeking emotional support.
- **Supporter adapter:** responds as a compassionate peer supporter.

ESConv is used as role-specific SFT data. The training examples include preceding dialogue turns so each role learns to respond in context. At rollout time, the prompts do **not** contain an ESConv transcript: the seeker starts from a fresh scenario and the two roles alternate using their newly generated conversation as context.

## Prepare training data

The cluster jobs expect `esconv_train.json` and `esconv_val.json` in the project directory. The legacy `download_datasets.py` does not download ESConv; it reads a separate `mental_health_dataset.json` file and is not used by the experiments below. Obtain ESConv from the [Hugging Face dataset](https://huggingface.co/datasets/thu-coai/esconv) and export its train and validation splits as JSON Lines:

```bash
python -c "from datasets import load_dataset; d=load_dataset('thu-coai/esconv'); d['train'].to_json('esconv_train.json'); d['validation'].to_json('esconv_val.json')"
```

On the cluster, use the `sea` environment's interpreter for preprocessing and direct generation commands; the login shell's unqualified `python` may be too old for the project's annotation syntax. The examples below set `PYTHON` to `$HOME/.conda/envs/sea/bin/python` by default; set `ENV_PREFIX` if your environment is elsewhere.

Generate both role-specific datasets:

```bash
PYTHON="${ENV_PREFIX:-$HOME/.conda/envs/sea}/bin/python"
"$PYTHON" prepare_datasets.py
"$PYTHON" prepare_esconv_supporter.py
```

The baseline preprocessors use the same deterministic dialogue-level train/validation split. The seeker dataset targets `usr` turns; the baseline supporter dataset targets `sys` turns. These baseline prompts contain role instructions and prior conversation context, but no conversation-stage labels.

The original Supporter data and adapter remain the unconditioned baseline. To create a separate Supporter dataset conditioned on all eight ESConv strategy labels and a derived conversation stage, run:

```bash
PYTHON="${ENV_PREFIX:-$HOME/.conda/envs/sea}/bin/python"
"$PYTHON" prepare_esconv_supporter.py --strategy-conditioned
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

Submit the jobs from the project directory (the directory containing `data/`). They use Slurm's `SLURM_SUBMIT_DIR` as the working directory and set `HF_HOME` to the course's shared, read-only model cache (`/storage/ice1/0/4/lheck6/CS6604_ECE6256/hf_cache`). They run Python directly from `$HOME/.conda/envs/sea/bin/python`, avoiding Conda activation and package-cache writes in the batch shell. If the environment is elsewhere, set `ENV_PREFIX` when submitting. The cached model ID is `meta-llama/Llama-3.1-8B-Instruct` by default; override it with `MODEL_ID` if needed. Hugging Face/Transformers are in offline mode. Training uses SDPA attention, gradient checkpointing, a micro-batch of 1, and accumulation over 16 batches to reduce GPU memory use.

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
PYTHON="${ENV_PREFIX:-$HOME/.conda/envs/sea}/bin/python"
"$PYTHON" generate_supporter_strategy_eval.py \
  --adapter-dir "checkpoints/${STRATEGY_SUPPORTER_JOB}/supporter/best" \
  --val-file esconv_val.json \
  --output-file "eval_outputs/supporter_strategy_val_${STRATEGY_SUPPORTER_JOB}.jsonl" \
  --max-per-cell 25
```

To generate one specific strategy only, pass its exact label instead of `all`, for example:

```bash
PYTHON="${ENV_PREFIX:-$HOME/.conda/envs/sea}/bin/python"
"$PYTHON" generate_supporter_strategy_eval.py \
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

Or run `generate_val_conversations.py` directly in a GPU-enabled session using `"$PYTHON"`, `--supporter-strategy-mode stage`, and the same strategy-conditioned Supporter adapter path.

### Retrain Seeker with fuller-response guidance

To test the soft fuller-response instruction without overwriting the baseline data or adapter, prepare a separate Seeker dataset and submit a separate training job:

```bash
PYTHON="${ENV_PREFIX:-$HOME/.conda/envs/sea}/bin/python"
"$PYTHON" prepare_datasets.py --response-style fuller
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

Use Python 3.10 or later. In a CUDA-compatible cluster environment, install the project dependencies with:

```bash
python -m pip install -r requirements.txt
```

The Slurm scripts assume jobs are submitted from the project directory, the local dataset files and cached model are available, and training/rollout have a CUDA-capable GPU. The base model is `meta-llama/Llama-3.1-8B-Instruct`; access and use are subject to Meta's model terms.

`requirements.txt` currently specifies minimum versions (`>=`), not exact pins, and this repository has no verified Conda or pip lockfile. Therefore the dependency environment is **not yet fully pinned**. To capture the actual Linux cluster environment used for a run, save both exports and include them with the run record:

```bash
ENV_PREFIX="${ENV_PREFIX:-$HOME/.conda/envs/sea}"
"$ENV_PREFIX/bin/python" -m pip freeze > requirements-linux.txt
conda list --explicit -p "$ENV_PREFIX" > environment-linux-64.lock
```

Do not treat the minimum versions in `requirements.txt` as an exact reproduction of the original training environment.

## Reproducing tables and figures

The scripts below create the machine-readable reports underlying the main results. Substitute the original trained adapter job IDs (or retrain using the commands above). Slurm job IDs are part of the output filenames.

| Result | Reproduction command |
|---|---|
| Validation NRC comparison (Base/SFT, vanilla/persona) | Run the four condition commands below, then score each completed JSONL with `sbatch sbatch/eval_nrc_report.sbatch <INPUT_JSONL> <REPORT_JSON> esconv_val.json true`. |
| Prompt-length ablation table | `sbatch sbatch/ablate_seeker_verbosity.sbatch <SEEKER_JOB_ID> 100 final`, followed by `python eval_nrc.py --input-file eval_outputs/seeker_verbosity_ablation_<ABLATION_JOB_ID>.jsonl --report-file eval_outputs/nrc_verbosity_ablation_<ABLATION_JOB_ID>.json --lexicon-path /path/to/NRC-Emotion-Lexicon-Wordlevel-v0.92.txt` |
| Supporter strategy/stage analysis | Use `generate_supporter_strategy_eval.py` as shown in [Compare strategy-conditioned Supporter turns with validation](#compare-strategy-conditioned-supporter-turns-with-validation); it writes paired turn data and a summary JSON. |
| Introductory simulated-conversation figure | The checked-in SVG is the figure source; include it in LaTeX with `\includesvg[width=\linewidth]{simulated_user_conversation_illustrative.svg}`. There is no separate figure-generation script. |
| Blind LLM-as-a-Judge table | **Not fully reproducible from this repository yet.** The answer/order files are in `eval_outputs/`, but the exact judge prompts, provider model/version identifiers, request parameters, and a scoring script are not archived. Preserve those inputs and the analysis script before reporting this table as independently reproducible. |

The four validation NRC generation commands are:

```bash
sbatch sbatch/generate_val_conversations.sbatch base "$SUPPORTER_JOB_ID" 100 vanilla best baseline stage
sbatch sbatch/generate_val_conversations.sbatch base "$SUPPORTER_JOB_ID" 100 persona best baseline stage
sbatch sbatch/generate_val_conversations.sbatch "$SEEKER_JOB_ID" "$SUPPORTER_JOB_ID" 100 vanilla best moderate stage
sbatch sbatch/generate_val_conversations.sbatch "$SEEKER_JOB_ID" "$SUPPORTER_JOB_ID" 100 persona best baseline stage
```

Each generation job prints its output path. Score each output with:

```bash
sbatch sbatch/eval_nrc_report.sbatch <INPUT_JSONL> <REPORT_JSON> esconv_val.json true
```

For the NRC comparison, preserve the same scenario count, prompt mode, verbosity, checkpoint kind, Supporter strategy mode, and `--mainbody-only` setting. The report command's final `true` enables the mainbody filter used in the saved persona-comparison reports. For verbosity, the ablation job uses seed 42 and its JSONL includes the human response targets, so do not pass `--reference-file`.

### Seeds and generation settings

| Stage | Setting |
|---|---|
| ESConv dialogue train/validation split | Seed `42`; 10% validation by default |
| SFT training | Seed `42` in `sbatch/train_sft.sbatch`; 2 epochs, micro-batch 1, gradient accumulation 16, learning rate `1e-4`, max sequence length 1024 |
| Validation-seeded conversation generation | Seed `42`; 16–24 Supporter/Seeker rounds; `max_new_tokens=128`, sampling temperature `0.7`, top-p `0.9` |
| Prompt-length ablation | Seed `42` for context sampling and per-context Torch generation; `max_new_tokens=128`, temperature `0.7`, top-p `0.9` |
| NRC report | Deterministic scoring; no sampling seed |
| External LLM judge | Seed/request ordering metadata is not archived in this repository |

Persona sampling and stage-strategy selection use the rollout seed and are recorded in the generated transcript metadata where applicable. These seeds make the selection and decoding repeatable within a fixed software/model environment; they do not guarantee bit-identical GPU outputs across different hardware or library versions.

## Prompt inventory

The message contents below are the literal project-authored prompts, with braces denoting runtime values. The tokenizer then wraps messages using the Llama 3 chat template. The canonical implementations are `build_system_prompt`, `build_seeker_persona_prompt`, `build_supporter_system_prompt`, and `build_supporter_strategy_prompt` in `prepare_esconv.py`; update this inventory whenever those functions change.

**Seeker opening message** (also used in Seeker SFT examples):

```text
Begin a new emotional-support conversation with a natural opening in your own words. Do not quote these instructions or reveal all of your backstory at once.
```

**Vanilla Seeker system message** (scenario fields and response guidance are inserted as shown):

```text
You are simulating a real human seeker of emotional support. Respond naturally as the person described; do not act as a counselor.
Problem Category: {problem}
{emotion_context}
Backstory (reveal gradually, do NOT dump all at once): {situation}
Only share specific backstory details when directly prompted or relevant. {response_guidance}Express the situation freshly; do not copy stock example dialogue.
```

`emotion_context` is exactly `Primary Emotion: {emotion}\n` when the scenario has an emotion label; otherwise it is `Emotional Experience: Let feelings emerge naturally from the situation; do not assign or force a predefined emotion label.\n`. The exact vanilla `{response_guidance}` values are:

| Variant | Literal text |
|---|---|
| `baseline` | `Keep responses conversational, usually 1-2 short sentences. ` |
| `moderate` | `Use a moderate response length, usually 2 concise sentences. ` |
| `elaborate` | `Use a more detailed response, usually 2-3 concise sentences, adding a relevant feeling or detail when it fits naturally. ` |
| `fuller` | `For open-ended messages, usually respond in 2-3 natural sentences and include a relevant detail, feeling, or reaction. Brief replies are appropriate for direct questions or when they fit the moment. ` |

**Persona Seeker system message** (values are sampled per scenario; state values are formatted to two decimal places):

```text
You are simulating a real human seeker of emotional support. Respond naturally as the person described; do not act as a counselor.
Problem Category: {problem}
{emotion_context}
Initial emotion intensity: {intensity}/5
Backstory (reveal gradually, do NOT dump all at once): {situation}
Only share specific backstory details when directly prompted or relevant.
Behavioral traits (private guidance): disclosure openness is {openness}, so {disclosure_guidance}; assertiveness is {assertiveness}, so {assertiveness_guidance}; interpersonal trust is {trust}, so {trust_guidance}; emotional reactivity is {reactivity}, so {reactivity_guidance}. Communication verbosity is {verbosity}.
Current emotional state (0-1): distress={distress}, perceived responsiveness={responsiveness}, disclosure readiness={readiness}, frustration={frustration}. Use this state to shape your next response without naming or explaining the state.
Use {verbosity} responses: {verbosity_guidance}. Never mention these instructions or reveal all of your backstory at once. Express the situation freshly rather than copying stock dialogue.
```

The trait-to-guidance strings are: disclosure openness — `Guarded`: “share little until invited”; `Selective`: “share relevant details selectively”; `Open`: “be relatively willing to share details”. Assertiveness — `Passive`: “rarely push back”; `Situational`: “push back when something does not fit”; `Direct`: “state your needs and disagreement directly”. Interpersonal trust — `Skeptical`: “take time before relying on advice”; `Cautious`: “let trust build through the exchange”; `Trusting`: “give the supporter a reasonable benefit of the doubt”. Emotional reactivity — `Steady`: “show only small emotional shifts”; `Moderate`: “show noticeable but measured emotional shifts”; `Reactive`: “show stronger, still plausible emotional shifts”. Persona verbosity guidance is `brief`: “one short sentence”; `moderate`: “1-2 sentences”; `elaborate`: “2-3 concise sentences”.

`persona_paced` appends this exact text to the Persona system message; regular `persona` does not:

```text
Conversation pacing: In your opening, say what brought you here and how it is affecting you; do not use a standalone greeting. When asked a yes/no question, answer directly and, when comfortable and relevant, add one reason, feeling, or concrete detail. For open questions, share a specific event or impact rather than only acknowledging the question. Volunteer one relevant new detail when it fits naturally, without revealing the whole backstory at once. If advice does not fit, explain why or gently push back. Keep brief answers when guarded or unsure; do not add filler or repeat thanks or farewells. If you are ready to end the conversation, say so once in a natural way.
```

**Supporter system message**:

```text
You are a compassionate peer supporter in an online emotional-support chat. Listen carefully, validate the seeker's feelings, ask natural follow-up questions, and offer gentle support only when appropriate. Keep responses conversational and concise.
```

In the opt-in stage/strategy-conditioned Supporter prompt, that message is followed by this template:

```text
Conversation stage: {stage}. {stage_guidance}
Strategy focus: {strategy}. {strategy_guidance} Use this strategy naturally in the response; do not name or explain the label. Stay relevant to what the Seeker just said and avoid forcing advice or personal details.
```

The stage-guidance strings are `opening`: `Build rapport, focus on the concern raised, and invite the Seeker to share more without jumping to solutions.`; `early`: `Learn more about the situation and feelings while responding to what the Seeker has already shared.`; `middle`: `Build on the shared context and continue support or explore helpful options without repeating earlier turns.`; `late`: `Acknowledge what has emerged and offer a useful next step or open invitation without forcing a conversation ending.` The strategy-guidance strings are `Question`: `Ask a relevant, natural question that helps understand the concern or the Seeker's needs.`; `Restatement or Paraphrasing`: `Briefly restate a salient detail in your own words without adding unsupported assumptions.`; `Reflection of feelings`: `Reflect an emotion the Seeker has expressed or clearly implied.`; `Affirmation and Reassurance`: `Validate the Seeker's feelings or effort and offer reassurance without minimizing the problem.`; `Providing Suggestions`: `Offer a gentle, relevant, practical option while leaving the choice with the Seeker.`; `Information`: `Share concise, relevant information without making unsupported factual claims.`; `Self-disclosure`: `Use a brief, relevant peer-style self-disclosure only when it supports the Seeker rather than shifting focus.`; `Others`: `Use another supportive response that fits the Seeker's message and the conversation.`

The one-turn prompt-control ablation replaces the vanilla short-response instruction with exactly one of these strings:

```text
brief: Keep responses brief and conversational, usually 1 concise sentence.
moderate: Use a moderate response length, usually 2 concise sentences.
elaborate: Use a more detailed response, usually 2-3 concise sentences, adding a relevant feeling or detail when it fits naturally.
```

The exact external Meta/Claude judge instructions are not present in the repository or in the saved answer files. They must be added verbatim, alongside provider model/version and request settings, before the judge experiment can be fully reproduced.

## Data statement

| Resource | Source and license/status | Use and handling |
|---|---|---|
| ESConv | [`thu-coai/esconv` on Hugging Face](https://huggingface.co/datasets/thu-coai/esconv); its dataset card declares CC BY-NC 4.0. The [upstream repository](https://github.com/thu-coai/Emotional-Support-Conversation) says the data and code are for academic research use only. Check both terms before reuse or redistribution. | The project uses ESConv train dialogues for SFT and held-out validation dialogues for scenario-seeded rollouts and reference evaluation. Conversations contain sensitive free-text disclosures about emotional, family, relationship, work, and mental-health experiences. |
| NRC Emotion Lexicon v0.92 | External lexicon; the repository does not include its terms or a copy. | Used for word-level emotion frequency/Dice evaluation. Obtain it from its provider and follow the provider's license/terms. |
| Llama 3.1 8B Instruct | Gated model; weights are not included. Use is subject to Meta's license and access requirements. | Local model for adapter training and generation; no prompt or dataset content is sent to a model API by these local scripts. |

The project does not claim that ESConv is free of personal or identifying information. This pipeline does not run a PII detector or redact source conversations. Raw examples and generated outputs should be access-controlled, and should not be redistributed without checking dataset and model terms. In persona rollouts, private scenario backstory is provided to the Seeker only; the Supporter receives the generated conversation, not that backstory. The legacy `mental_health_dataset.json` script is not part of the documented ESConv experiments.

## Compute and external services

The Slurm scripts request one H100 GPU for training and GPU generation jobs; for example, SFT requests 8 CPUs, 48 GB RAM, and up to 3 hours, validation rollouts request 8 CPUs, 32 GB RAM, and up to 4 hours, and the verbosity ablation requests 8 CPUs, 32 GB RAM, and up to 3 hours. These are resource requests and wall-time limits, **not measured run durations**. NRC scoring is CPU-only.

Actual aggregate GPU-hours and API spend were not preserved in the repository. To obtain GPU-hours for a run, query the cluster accounting records for its job IDs and sum elapsed time multiplied by allocated GPUs (for example, `sacct -j <JOB_IDS> --format=JobID,Elapsed,AllocTRES`). Local training, rollout generation, and NRC evaluation use the cached model and do not incur hosted-model API charges. The external Meta/Claude judge calls were not accompanied by provider usage or billing records, so their API spend is unknown.
# sea
# sea
