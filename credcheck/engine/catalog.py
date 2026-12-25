"""The fixed lists the audit is built on: settings, artifacts, problem types.

Keeping these as data means the scanners, the checks in findings.py, the
verdict rule and the report all agree on the same names.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Setting:
    key: str
    label: str
    terms: tuple[str, ...]  # lowercase regexes
    needs_value: bool  # a mention only counts as "stated" if it has a number
    core: bool  # results usually can't be reproduced without this one
    why: str
    start_with: str  # our suggestion for the reader, never the paper's value


SETTINGS: tuple[Setting, ...] = (
    Setting(
        "optimizer", "Optimizer",
        (r"\boptimi[sz]ers?\b", r"\badamw?\b", r"\bsgd\b", r"stochastic gradient descent",
         r"\brmsprop\b", r"\badagrad\b", r"\bnesterov\b", r"\bl-?bfgs\b"),
        False, True,
        "Different optimizers can land on quite different results with the same model.",
        "Try AdamW and SGD with momentum, then keep whichever matches the reported curve.",
    ),
    Setting(
        "learning_rate", "Learning rate",
        (r"learning[- ]rates?", r"\blr\b", r"step[- ]size"),
        True, True,
        "Usually the most sensitive single number in training.",
        "Log grid from 1e-5 to 1e-1, chosen on a validation set.",
    ),
    Setting(
        "lr_schedule", "Learning rate schedule",
        (r"\bschedul\w+", r"learning[- ]rate (decay|drop)", r"\bcosine\b", r"\bwarm[- ]?up\b",
         r"divided by \d+", r"step decay", r"\bplateau\w*",
         r"\b(rate|lr)\b[^.]{0,40}\b(decayed|halved|reduced|dropped)\b"),
        False, False,
        "A schedule can move final accuracy by more than a model change does.",
        "Start with cosine decay and a short warmup, then compare with a constant rate.",
    ),
    Setting(
        "batch_size", "Batch size",
        (r"batch[- ]sizes?", r"mini-?batch(es)?", r"batches of \d+"),
        True, True,
        "Changes gradient noise and interacts with the learning rate.",
        "Try 32, 64, 128 and 256, limited by your memory.",
    ),
    Setting(
        "training_length", "Training length",
        (r"\bepochs?\b", r"\biterations?\b", r"training steps?", r"steps of training",
         r"trained for \d+"),
        True, True,
        "Without it you can't tell under-training from a real gap in results.",
        "Train until validation stops improving and log the step count.",
    ),
    Setting(
        "random_seeds", "Random seeds and repeats",
        (r"\bseeds?\b", r"independent (runs|trials)", r"\b\w+ (runs|trials|repetitions)\b",
         r"averaged over", r"repeated \w+ times"),
        False, False,
        "One seed tells you very little about how stable a number is.",
        "Run at least 3 to 5 seeds and report mean and spread.",
    ),
    Setting(
        "data_split", "Data split",
        (r"\b(train|training)\s*[/-]\s*(val|validation|dev|test)\b", r"\bvalidation (set|split)\b",
         r"\btest (set|split)\b", r"\bheld[- ]out\b", r"\bsplits?\b", r"cross[- ]validation",
         r"\bfolds?\b"),
        False, True,
        "A different split can change the score on its own, and leakage hides here.",
        "Use the official split if there is one. If not, fix one and publish the indices.",
    ),
    Setting(
        "preprocessing", "Preprocessing and augmentation",
        (r"pre-?process\w*", r"normali[sz]\w+", r"\baugment\w*", r"\btokeni[sz]\w+",
         r"\bresiz\w+", r"\bcrops?\b", r"\bcropp\w+", r"\bflip\w*"),
        False, False,
        "Often skipped in papers and often responsible for a few points of accuracy.",
        "Copy the usual recipe for this dataset and treat it as an experiment variable.",
    ),
    Setting(
        "model_architecture", "Model architecture details",
        (r"\blayers?\b", r"\bhidden\b", r"\bdepth\b", r"\bwidth\b", r"\bheads?\b", r"\bbackbone\b",
         r"embedding (size|dim\w*)", r"\bdimensions?\b", r"\bblocks?\b", r"\bfilters?\b",
         r"\bchannels?\b"),
        True, True,
        "You can't rebuild the model without sizes and layer counts.",
        "Look for a figure or table of the model, or build the closest standard one and note it.",
    ),
    Setting(
        "regularization", "Regularization",
        (r"\bdropout\b", r"weight[- ]decay", r"\bl2\b", r"label smoothing", r"early stopping",
         r"gradient clipping", r"\bregulari[sz]\w+"),
        False, False,
        "Affects generalization, so it shows up directly in the test numbers.",
        "Try weight decay 1e-4 and dropout 0.1, then search around them.",
    ),
    Setting(
        "hyperparameter_selection", "How hyperparameters were chosen",
        (r"grid search", r"random search", r"hyper-?parameters?", r"\btuned?\b", r"\btuning\b",
         r"\b(selected|chosen|picked) (on|using|by|with|from)\b"),
        False, False,
        "Tells you whether the reported number was picked using the test set.",
        "Tune only on a validation set, and write down the search space.",
    ),
    Setting(
        "hardware", "Hardware",
        (r"\bgpus?\b", r"\btpus?\b", r"\bnvidia\b", r"\bcpus?\b", r"\brtx\b", r"\b[av]100\b",
         r"\bgb of (ram|memory)\b"),
        False, False,
        "Decides what you can run and matters for any timing claim.",
        "Only worth matching if the paper reports speed. Otherwise anything with enough memory.",
    ),
    Setting(
        "software", "Software and versions",
        (r"\bpytorch\b", r"\btensorflow\b", r"\bjax\b", r"\bkeras\b", r"\bcaffe\b",
         r"\bpython \d", r"\bcuda\b", r"\bscikit", r"\bhugging ?face\b"),
        False, False,
        "Library defaults change between versions and can change results.",
        "Pick a recent stable PyTorch or TensorFlow and record the exact versions you used.",
    ),
)

SETTING_BY_KEY = {s.key: s for s in SETTINGS}
CORE_SETTINGS = tuple(s.key for s in SETTINGS if s.core)

ARTIFACTS: dict[str, str] = {
    "code": r"\b(code|implementation|repository|repo|github|gitlab|source code)\b",
    "weights": r"\b(weights|checkpoints?|pre-?trained models?|trained models?)\b",
    "dataset": r"\b(dataset|data set|benchmark data|data)\b",
    "splits": r"\b(splits?|split files?|indices)\b",
    "configs": r"\b(configs?|configurations?|configuration files?|hyper-?parameter files?)\b",
    "logs": r"\b(logs?|training curves|raw results)\b",
}

AVAILABILITY_WORDS = (
    r"\b(available|release[ds]?|releasing|publish(ed)?|open[- ]sourc\w+|download\w*|publicly|"
    r"upon request|on request|coming soon|will be|shared?|provided? at|hosted)\b"
)

ARTIFACT_STATUS = (
    "released", "claimed_broken", "promised_only", "on_request", "not_mentioned", "could_not_check",
)

# A verified problem from this set makes the verdict CLAIM_FAILED.
HARD_PROBLEMS: dict[str, str] = {
    "number_mismatch": "A headline number doesn't match the results the paper reports.",
    "release_claim_false": "The paper says something is available, but the link is dead or empty.",
    "repo_disagrees": "The released config doesn't match what the paper says.",
    "unsupported_claim": "A strong claim has no comparison in the paper to back it up.",
    "retracted": "The paper is marked as retracted.",
    "hidden_prompt": "The paper contains text that tries to instruct AI reviewers.",
}

# These hurt credibility but aren't a failed claim by themselves.
SOFT_PROBLEMS: dict[str, str] = {
    "no_variance": "Results come with no spread, error bars or repeat runs.",
    "test_set_tuning": "The test set was used to tune or select something.",
    "selective_reporting": "Only the best run or a favorable subset is reported.",
    "weak_comparison": "The comparison isn't like for like, or the baseline is weak.",
    "small_sample": "The evaluation is too small to support the conclusion.",
    "not_peer_reviewed": "No peer-reviewed venue was found for this paper.",
    "other": "Some other reliability problem.",
}

PROBLEM_CATEGORIES = tuple(HARD_PROBLEMS) + tuple(SOFT_PROBLEMS)
