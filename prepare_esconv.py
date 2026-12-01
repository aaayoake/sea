from dataclasses import dataclass
import json
import random
import re

SEEKER_OPENING_PROMPT = (
    "Begin a new emotional-support conversation with a natural opening in your own words. "
    "Do not quote these instructions or reveal all of your backstory at once."
)

SUPPORTER_STRATEGY_LABELS = (
    "Question",
    "Restatement or Paraphrasing",
    "Reflection of feelings",
    "Affirmation and Reassurance",
    "Providing Suggestions",
    "Information",
    "Self-disclosure",
    "Others",
)
GENERATED_SUPPORTER_STRATEGIES = (
    "Restatement or Paraphrasing",
    "Reflection of feelings",
    "Affirmation and Reassurance",
    "Providing Suggestions",
    "Information",
    "Self-disclosure",
)
SUPPORTER_STAGES = ("opening", "early", "middle", "late")
SUPPORTER_STAGE_GUIDANCE = {
    "opening": (
        "Build rapport, focus on the concern raised, and invite the Seeker to share "
        "more without jumping to solutions."
    ),
    "early": (
        "Learn more about the situation and feelings while responding to what the "
        "Seeker has already shared."
    ),
    "middle": (
        "Build on the shared context and continue support or explore helpful options "
        "without repeating earlier turns."
    ),
    "late": (
        "Acknowledge what has emerged and offer a useful next step or open invitation "
        "without forcing a conversation ending."
    ),
}
SUPPORTER_STRATEGY_GUIDANCE = {
    "Question": (
        "Ask a relevant, natural question that helps understand the concern or the "
        "Seeker's needs."
    ),
    "Restatement or Paraphrasing": (
        "Briefly restate a salient detail in your own words without adding "
        "unsupported assumptions."
    ),
    "Reflection of feelings": (
        "Reflect an emotion the Seeker has expressed or clearly implied."
    ),
    "Affirmation and Reassurance": (
        "Validate the Seeker's feelings or effort and offer reassurance without "
        "minimizing the problem."
    ),
    "Providing Suggestions": (
        "Offer a gentle, relevant, practical option while leaving the choice with "
        "the Seeker."
    ),
    "Information": (
        "Share concise, relevant information without making unsupported factual claims."
    ),
    "Self-disclosure": (
        "Use a brief, relevant peer-style self-disclosure only when it supports the "
        "Seeker rather than shifting focus."
    ),
    "Others": (
        "Use another supportive response that fits the Seeker's message and the "
        "conversation."
    ),
}


@dataclass(frozen=True)
class SeekerEmotionalState:
    distress: float
    perceived_responsiveness: float
    disclosure_readiness: float
    frustration: float


@dataclass(frozen=True)
class InteractionSignals:
    validation: float
    relevance: float
    misunderstanding: float
    pressure: float


@dataclass(frozen=True)
class SeekerPersona:
    problem: str
    emotion: str | None
    situation: str
    initial_emotion_intensity: float
    disclosure_openness: str
    assertiveness: str
    interpersonal_trust: str
    emotional_reactivity: str
    verbosity: str
    initial_state: SeekerEmotionalState


def _clamp(value: float) -> float:
    return min(max(value, 0.0), 1.0)


def _initial_emotion_intensity(scenario: dict) -> float:
    intensity = scenario.get("initial_emotion_intensity")
    if intensity is None:
        survey_score = scenario.get("survey_score", {})
        seeker_score = (
            survey_score.get("seeker", {})
            if isinstance(survey_score, dict)
            else {}
        )
        if not isinstance(seeker_score, dict):
            seeker_score = {}
        intensity = seeker_score.get("initial_emotion_intensity", 3)

    try:
        intensity = float(intensity)
    except (TypeError, ValueError) as error:
        raise ValueError(
            "initial emotion intensity must be a number from 1 to 5"
        ) from error
    if not 1 <= intensity <= 5:
        raise ValueError("initial emotion intensity must be between 1 and 5")
    return intensity


def generate_seeker_persona(scenario: dict, seed: int) -> SeekerPersona:
    """Create a reproducible categorical persona grounded in one scenario."""
    problem = scenario.get("problem", scenario.get("problem_type"))
    situation = scenario.get("situation")
    emotion = scenario.get("emotion", scenario.get("emotion_type"))
    if not isinstance(problem, str) or not problem.strip():
        raise ValueError("scenario must include a non-empty problem or problem_type")
    if not isinstance(situation, str) or not situation.strip():
        raise ValueError("scenario must include a non-empty situation")
    if emotion is not None and (not isinstance(emotion, str) or not emotion.strip()):
        emotion = None

    rng = random.Random(seed)
    intensity = _initial_emotion_intensity(scenario)
    disclosure_openness = rng.choice(("Guarded", "Selective", "Open"))
    assertiveness = rng.choice(("Passive", "Situational", "Direct"))
    if disclosure_openness == "Guarded":
        interpersonal_trust = rng.choices(
            ("Skeptical", "Cautious"), weights=(2, 1)
        )[0]
    elif disclosure_openness == "Open":
        interpersonal_trust = rng.choices(
            ("Cautious", "Trusting"), weights=(1, 2)
        )[0]
    else:
        interpersonal_trust = rng.choice(("Skeptical", "Cautious", "Trusting"))

    if intensity >= 4:
        reactivity_weights = (1, 2, 4)
    elif intensity <= 2:
        reactivity_weights = (4, 2, 1)
    else:
        reactivity_weights = (2, 4, 2)
    emotional_reactivity = rng.choices(
        ("Steady", "Moderate", "Reactive"), weights=reactivity_weights
    )[0]
    verbosity = rng.choice(("brief", "moderate", "elaborate"))

    openness_values = {"Guarded": 0.2, "Selective": 0.5, "Open": 0.8}
    trust_values = {"Skeptical": 0.2, "Cautious": 0.5, "Trusting": 0.8}
    initial_distress = intensity / 5
    initial_frustration = (
        0.25 if emotion is not None and "frustrat" in emotion.lower() else 0.15
    )
    initial_state = SeekerEmotionalState(
        distress=initial_distress,
        perceived_responsiveness=0.5,
        disclosure_readiness=_clamp(
            openness_values[disclosure_openness] * 0.6
            + trust_values[interpersonal_trust] * 0.4
        ),
        frustration=initial_frustration,
    )

    return SeekerPersona(
        problem=problem.strip(),
        emotion=emotion.strip() if emotion else None,
        situation=situation.strip(),
        initial_emotion_intensity=intensity,
        disclosure_openness=disclosure_openness,
        assertiveness=assertiveness,
        interpersonal_trust=interpersonal_trust,
        emotional_reactivity=emotional_reactivity,
        verbosity=verbosity,
        initial_state=initial_state,
    )


_VALIDATION_CUES = (
    "that sounds",
    "it sounds like",
    "i can see",
    "i hear",
    "that makes sense",
    "understand why",
    "must be difficult",
    "i'm sorry",
    "im sorry",
    "that's hard",
    "that is hard",
    "feelings are valid",
)
_MISUNDERSTANDING_CUES = (
    "you are wrong",
    "you're wrong",
    "you don't understand",
    "you do not understand",
    "that's not what",
    "that is not what",
    "you're overreacting",
    "you are overreacting",
)
_PRESSURE_CUES = (
    "you should",
    "you need to",
    "you have to",
    "you must",
    "just do",
    "why don't you",
    "have you tried",
    "i suggest you",
)
_STOPWORDS = {
    "about", "after", "again", "also", "and", "are", "because", "been", "being",
    "but", "could", "did", "does", "doing", "for", "from", "had", "has", "have",
    "her", "him", "his", "how", "into", "its", "just", "like", "may", "might",
    "more", "most", "not", "our", "out", "she", "should", "that", "the", "their",
    "them", "then", "there", "they", "this", "those", "through", "too", "very",
    "was", "were", "what", "when", "where", "which", "who", "will", "with", "would",
    "you", "your",
}


def _cue_strength(text: str, cues: tuple[str, ...]) -> float:
    matches = sum(cue in text for cue in cues)
    return min(matches / 2, 1.0)


def estimate_interaction_signals(
    supporter_reply: str, recent_seeker_message: str
) -> InteractionSignals:
    """Estimate turn signals with small, interpretable lexical heuristics."""
    reply = supporter_reply.lower()
    seeker_terms = {
        token
        for token in re.findall(r"\b[a-z']+\b", recent_seeker_message.lower())
        if len(token) > 2 and token not in _STOPWORDS
    }
    reply_terms = {
        token
        for token in re.findall(r"\b[a-z']+\b", reply)
        if len(token) > 2 and token not in _STOPWORDS
    }
    relevance = (
        min(len(seeker_terms & reply_terms) / min(len(seeker_terms), 4), 1.0)
        if seeker_terms
        else 0.0
    )
    return InteractionSignals(
        validation=_cue_strength(reply, _VALIDATION_CUES),
        relevance=relevance,
        misunderstanding=_cue_strength(reply, _MISUNDERSTANDING_CUES),
        pressure=_cue_strength(reply, _PRESSURE_CUES),
    )


def update_seeker_state(
    persona: SeekerPersona,
    state: SeekerEmotionalState,
    signals: InteractionSignals,
) -> SeekerEmotionalState:
    """Apply small, tunable heuristic updates; these are not psychological laws."""
    responsiveness = _clamp(
        state.perceived_responsiveness
        + 0.12 * signals.validation
        + 0.08 * signals.relevance
        - 0.16 * signals.misunderstanding
    )
    disclosure_readiness = _clamp(
        state.disclosure_readiness
        + 0.08 * (responsiveness - 0.5)
        + 0.02 * signals.validation
        - 0.12 * signals.pressure
    )
    reactivity_scale = {
        "Steady": 0.7,
        "Moderate": 1.0,
        "Reactive": 1.3,
    }[persona.emotional_reactivity]
    distress_change = (
        0.08 * signals.misunderstanding
        + 0.06 * signals.pressure
        - 0.07 * signals.validation
        - 0.04 * (responsiveness - 0.5)
    )
    frustration_change = (
        0.12 * signals.misunderstanding
        + 0.10 * signals.pressure
        - 0.10 * signals.validation
    )
    return SeekerEmotionalState(
        distress=_clamp(state.distress + reactivity_scale * distress_change),
        perceived_responsiveness=responsiveness,
        disclosure_readiness=disclosure_readiness,
        frustration=_clamp(
            state.frustration + reactivity_scale * frustration_change
        ),
    )


def build_seeker_persona_prompt(
    persona: SeekerPersona,
    state: SeekerEmotionalState | None = None,
    include_pacing_rules: bool = False,
) -> str:
    if state is None:
        state = persona.initial_state
    disclosure_guidance = {
        "Guarded": "share little until invited",
        "Selective": "share relevant details selectively",
        "Open": "be relatively willing to share details",
    }[persona.disclosure_openness]
    assertiveness_guidance = {
        "Passive": "rarely push back",
        "Situational": "push back when something does not fit",
        "Direct": "state your needs and disagreement directly",
    }[persona.assertiveness]
    trust_guidance = {
        "Skeptical": "take time before relying on advice",
        "Cautious": "let trust build through the exchange",
        "Trusting": "give the supporter a reasonable benefit of the doubt",
    }[persona.interpersonal_trust]
    reactivity_guidance = {
        "Steady": "show only small emotional shifts",
        "Moderate": "show noticeable but measured emotional shifts",
        "Reactive": "show stronger, still plausible emotional shifts",
    }[persona.emotional_reactivity]
    verbosity_guidance = {
        "brief": "one short sentence",
        "moderate": "1-2 sentences",
        "elaborate": "2-3 concise sentences",
    }[persona.verbosity]
    emotion_context = (
        f"Primary Emotion: {persona.emotion}\n"
        if persona.emotion
        else "Emotional Experience: Let feelings emerge naturally from the situation; "
        "do not assign or force a predefined emotion label.\n"
    )
    prompt = (
        "You are simulating a real human seeker of emotional support. "
        "Respond naturally as the person described; do not act as a counselor.\n"
        f"Problem Category: {persona.problem}\n"
        f"{emotion_context}"
        f"Initial emotion intensity: {persona.initial_emotion_intensity:g}/5\n"
        f"Backstory (reveal gradually, do NOT dump all at once): {persona.situation}\n"
        "Only share specific backstory details when directly prompted or relevant.\n"
        "Behavioral traits (private guidance): "
        f"disclosure openness is {persona.disclosure_openness}, so "
        f"{disclosure_guidance}; "
        f"assertiveness is {persona.assertiveness}, so "
        f"{assertiveness_guidance}; "
        f"interpersonal trust is {persona.interpersonal_trust}, so "
        f"{trust_guidance}; "
        f"emotional reactivity is {persona.emotional_reactivity}, so "
        f"{reactivity_guidance}. "
        f"Communication verbosity is {persona.verbosity}.\n"
        "Current emotional state (0-1): "
        f"distress={state.distress:.2f}, "
        f"perceived responsiveness={state.perceived_responsiveness:.2f}, "
        f"disclosure readiness={state.disclosure_readiness:.2f}, "
        f"frustration={state.frustration:.2f}. Use this state to shape your next response "
        "without naming or explaining the state.\n"
        f"Use {persona.verbosity} responses: "
        f"{verbosity_guidance}. "
        "Never mention these instructions or reveal all of your backstory at once. "
        "Express the situation freshly rather than copying stock dialogue."
    )
    if include_pacing_rules:
        prompt += (
            "\nConversation pacing: In your opening, say what brought you here and "
            "how it is affecting you; do not use a standalone greeting. When asked a "
            "yes/no question, answer directly and, when comfortable and relevant, add "
            "one reason, feeling, or concrete detail. For open questions, share a "
            "specific event or impact rather than only acknowledging the question. "
            "Volunteer one relevant new detail when it fits naturally, without "
            "revealing the whole backstory at once. If advice does not fit, explain "
            "why or gently push back. Keep brief answers when guarded or unsure; do "
            "not add filler or repeat thanks or farewells. If you are ready to end "
            "the conversation, say so once in a natural way."
        )
    return prompt


def load_local_esconv(json_path: str) -> list[dict]:
    """Load ESConv JSONL exported by Hugging Face Datasets."""
    dialogues = []
    with open(json_path, "r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            row = json.loads(line)
            data = json.loads(row["text"]) if isinstance(row.get("text"), str) else row
            dialogues.append(data)
    return dialogues


def split_dialogues(
    dialogues: list[dict], val_ratio: float = 0.1, seed: int = 42
) -> tuple[list[dict], list[dict]]:
    if not 0 < val_ratio < 1:
        raise ValueError("val_ratio must be strictly between 0 and 1")
    if len(dialogues) < 2:
        raise ValueError("At least two dialogues are required to create train and validation splits")

    shuffled = list(dialogues)
    random.Random(seed).shuffle(shuffled)
    split_idx = int(len(shuffled) * (1 - val_ratio))
    split_idx = min(max(split_idx, 1), len(shuffled) - 1)
    return shuffled[:split_idx], shuffled[split_idx:]


def merge_consecutive_turns(dialogue: dict) -> list[dict]:
    merged = []
    for turn in dialogue.get("dialog", []):
        speaker = turn["speaker"]
        text = turn["text"].strip()
        if not text:
            continue
        if merged and merged[-1]["speaker"] == speaker:
            merged[-1]["content"] += " " + text
        else:
            merged.append({"speaker": speaker, "content": text})
    return merged


FULLER_RESPONSE_GUIDANCE = (
    "For open-ended messages, usually respond in 2-3 natural sentences and include "
    "a relevant detail, feeling, or reaction. Brief replies are appropriate for direct "
    "questions or when they fit the moment."
)


def build_system_prompt(
    emotion: str | None,
    problem: str,
    situation: str,
    response_style: str = "baseline",
) -> str:
    if response_style == "baseline":
        response_guidance = "Keep responses conversational, usually 1-2 short sentences. "
    elif response_style == "moderate":
        response_guidance = "Use a moderate response length, usually 2 concise sentences. "
    elif response_style == "elaborate":
        response_guidance = (
            "Use a more detailed response, usually 2-3 concise sentences, adding a "
            "relevant feeling or detail when it fits naturally. "
        )
    elif response_style == "fuller":
        response_guidance = FULLER_RESPONSE_GUIDANCE + " "
    else:
        raise ValueError(
            "response_style must be 'baseline', 'moderate', 'elaborate', or 'fuller'"
        )

    emotion_context = (
        f"Primary Emotion: {emotion}\n"
        if emotion
        else "Emotional Experience: Let feelings emerge naturally from the situation; "
        "do not assign or force a predefined emotion label.\n"
    )
    return (
        "You are simulating a real human seeker of emotional support. "
        "Respond naturally as the person described; do not act as a counselor.\n"
        f"Problem Category: {problem}\n"
        f"{emotion_context}"
        f"Backstory (reveal gradually, do NOT dump all at once): {situation}\n"
        "Only share specific backstory details when directly prompted or relevant. "
        f"{response_guidance}"
        "Express the situation freshly; do not copy stock example dialogue."
    )


def build_supporter_system_prompt() -> str:
    return (
        "You are a compassionate peer supporter in an online emotional-support chat. "
        "Listen carefully, validate the seeker's feelings, ask natural follow-up questions, "
        "and offer gentle support only when appropriate. Keep responses conversational and concise."
    )


def supporter_stage(turn_index: int, total_turns: int) -> str:
    if total_turns < 1 or not 0 <= turn_index < total_turns:
        raise ValueError("turn_index must identify a turn in a non-empty conversation")
    if turn_index == 0:
        return "opening"
    progress = (turn_index - 1) / max(total_turns - 2, 1)
    if progress < 1 / 3:
        return "early"
    if progress < 2 / 3:
        return "middle"
    return "late"


def build_supporter_strategy_prompt(stage: str, strategy: str) -> str:
    if stage not in SUPPORTER_STAGES:
        raise ValueError(f"Unknown Supporter conversation stage: {stage}")
    if strategy not in SUPPORTER_STRATEGY_LABELS:
        raise ValueError(f"Unknown Supporter strategy: {strategy}")
    return (
        f"{build_supporter_system_prompt()}\n"
        f"Conversation stage: {stage}. {SUPPORTER_STAGE_GUIDANCE[stage]}\n"
        f"Strategy focus: {strategy}. {SUPPORTER_STRATEGY_GUIDANCE[strategy]} "
        "Use this strategy naturally in the response; "
        "do not name or explain the label. Stay relevant to what the Seeker just said "
        "and avoid forcing advice or personal details."
    )


def supporter_strategy_priors(
    dialogues: list[dict],
    strategies: tuple[str, ...] = GENERATED_SUPPORTER_STRATEGIES,
) -> dict[str, dict[str, int]]:
    priors = {
        stage: {strategy: 0 for strategy in strategies}
        for stage in SUPPORTER_STAGES
    }
    for dialogue in dialogues:
        turns = [
            turn for turn in dialogue.get("dialog", [])
            if turn.get("speaker") == "sys" and turn.get("text", "").strip()
        ]
        for turn_index, turn in enumerate(turns):
            strategy = turn.get("strategy")
            if strategy in strategies:
                stage = supporter_stage(turn_index, len(turns))
                priors[stage][strategy] += 1
    for stage, counts in priors.items():
        if not any(counts.values()):
            raise ValueError(
                f"No training examples found for generated strategies in stage {stage}"
            )
    return priors


def sample_supporter_strategy(
    stage: str,
    priors: dict[str, dict[str, int]],
    rng: random.Random,
) -> str:
    if stage not in SUPPORTER_STAGES or stage not in priors:
        raise ValueError(f"No strategy prior is available for rollout stage {stage}")
    counts = priors[stage]
    weights = [counts.get(strategy, 0) for strategy in GENERATED_SUPPORTER_STRATEGIES]
    if any(weight < 0 for weight in weights) or not any(weights):
        raise ValueError(f"Invalid strategy frequencies for rollout stage {stage}")
    return rng.choices(GENERATED_SUPPORTER_STRATEGIES, weights=weights, k=1)[0]
