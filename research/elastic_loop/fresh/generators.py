"""The pinned fresh-probe recipes and their three gradeable generators (PLAN-cluster-only.md Section 8, critique item 3).

Every generated row is an ordinary eval row of ``scripts/benchmarks/inkling2_elastic_eval.py`` (``load_items``): the
schema of the mixed build's rows of its family, plus reporting labels the router never reads (``family``,
``stratum``, ``difficulty``, ``grader``, ``generator``, ``underlying_id``, ``presentation``, ``twin_of``).

  proc    ``competition.elastic_loop.generate_proc`` on a non-training split name (composition set B) in band
          easy / med / hard; every program must pass ``proc_band_problems(row, band, "B")`` (judged from its code),
          its gold is re-executed in the existing ``SafeExecutor`` and the existing typed-literal grader must accept
          the gold literal and refuse the same value under the other sequence type. ``stratum`` is explicit
          (``proc_<band>``): the medium generator writes no ``band`` field. Domain ``proc`` (graded ``v6``).
  ifeval  IFEval-style prompts from a FROZEN allowlist of lm-eval 0.4.13 instructions (:data:`IFEVAL_ALLOWLIST`)
          with explicit kwargs from pinned pools, registry conflicts plus declared incompatibilities refused, a
          pinned topic pool, 1 / 2 / 3 constraints per the stage plan's strata, and the instruction wording rendered
          by the registry's own ``build_description`` from exactly the emitted kwargs. Each recipe is checked on CPU
          (:func:`ifeval_recipe_problems`) through ``capability_eval.grade_ifeval`` (cap6): a constructed answer
          satisfying every instruction passes strict prompt-level, and a targeted violation of each instruction
          fails that instruction. Domain ``ifeval`` (graded ``cap6``; it measures compliance with the encoded
          instructions, not topicality).
  arith   "templated arithmetic": :data:`ARITH_STRUCTURES` story / operation structures with operand ranges, step
          counts, units and exact division; a second CPU solver re-derives the operands from the RENDERED text and
          recomputes the answer with exact fractions (:func:`arith_problems`: one parse per clause, no stray
          number, the unit named, integer result); the production v6 grader passes the boxed gold and fails a
          plausible wrong final. Domain ``gsm8k`` (MATH-suffixed prompt, graded ``v6``); ``template_id`` recorded.

Format twins (probe B): a second presentation of the same task with a declared user-visible variation and the same
target, constraints and answer syntax (:data:`TWIN_VARIATION`): proc a neutral wrapper around the identical prompt,
IFEval and arithmetic labelled fields instead of prose. :func:`twin_problems` checks the semantic equivalence and
the grader before dispatch.
"""

from __future__ import annotations

import ast
import hashlib
import json
import random
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from competition import capability_eval as CE  # noqa: E402
from competition import elastic_loop as E  # noqa: E402
from competition import silent_pyexec as PX  # noqa: E402

GENERATOR_VERSION = "fresh-gen-v1"
FAMILIES = ("proc", "ifeval", "arith")
DOMAIN_OF = {"proc": "proc", "ifeval": "ifeval", "arith": "gsm8k"}
TWIN_VARIATION = {
    "proc": "wrapper: a neutral lead-in sentence before the identical prompt (code, call and answer instruction)",
    "ifeval": "fields: the same task and instruction sentences as labelled fields (Task / Requirements) not prose",
    "arith": "fields: the same clauses as a labelled Given list and a Question line, not one paragraph",
}


def _digest(value, n: int = 12) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:n]


# =====================================================================================================================
# proc: competition.elastic_loop.generate_proc, composition set B

PROC_BANDS = ("easy", "med", "hard")
PROC_TWIN_WRAPPER = "Here is a short Python exercise.\n\n{prompt}"


def proc_split(stage: str, band: str) -> str:
    """The split name of a stage's band: never ``train*``, so ``generate_proc`` draws composition set B."""
    return f"fresh{stage}-{band}"


def proc_stream(stage: str, band: str, seed: str, executor, avoid: set[str], limit: int) -> list[dict]:
    """The first ``limit`` verified set-B programs of the band's deterministic stream (unique by normalized code, none
    in ``avoid``), annotated. The stream is ``generate_proc``'s own: its prefix does not depend on ``limit``."""
    rows = E.generate_proc(proc_split(stage, band), limit, seed, executor, avoid_codes=avoid, band=band)
    return [proc_annotate(r, band) for r in rows]


def proc_annotate(row: dict, band: str) -> dict:
    return {
        **row,
        "family": "proc",
        "stratum": f"proc_{band}",
        "probe_band": band,
        "difficulty": len(row["composition"]),
        "grader": E.GRADER_VERSION,
        "origin": "fresh:procedural_set_B",
        "generator": GENERATOR_VERSION,
    }


def proc_problems(row: dict, executor) -> list[str]:
    """Why a proc row is not a gradeable set-B program of its band: the band check from its code, the gold
    re-executed, the typed-literal grader on the gold (pass) and on the other sequence type (fail)."""
    band = row.get("probe_band")
    if band not in PROC_BANDS:
        return [f"no probe band ({band!r})"]
    out = list(E.proc_band_problems(row, band, "B"))
    res = executor.run(row["code"], row["call"])
    gold = ast.literal_eval(row["answer"])
    if res.status != "ok" or not PX.strict_equal(res.value, gold):
        out.append("gold does not re-execute to its answer")
    if not E.grade_python(row["answer"], row["answer"])["correct"]:
        out.append("the typed-literal grader refuses the gold literal")
    if isinstance(gold, (list, tuple)):
        flipped = repr(tuple(gold) if isinstance(gold, list) else list(gold))
        if E.grade_python(flipped, row["answer"])["correct"]:
            out.append("the typed-literal grader accepts the other sequence type")
    return out


# =====================================================================================================================
# ifeval: a frozen allowlist of lm-eval 0.4.13 instructions

KEYWORD_POOL = ("lantern", "harbor", "velvet", "compass", "orchard", "meadow", "pebble", "copper",
                "thistle", "glacier", "saffron", "willow", "quartz", "falcon", "juniper", "marble")  # fmt: skip
FORBIDDEN_POOL = ("very", "really", "basically", "actually", "simply", "literally", "obviously", "totally")
END_PHRASES = ("Is there anything else I can help with?", "Let me know if you have additional questions.",
               "That is all for today.")  # fmt: skip
# per instruction: the explicit kwargs it takes and their pinned value pools (``keywords`` / ``keyword`` /
# ``forbidden_words`` draw from the word pools above). Nothing is left to the registry's random defaults.
IFEVAL_ALLOWLIST = {
    "keywords:existence": {"keywords": "2 of KEYWORD_POOL"},
    "keywords:forbidden_words": {"forbidden_words": "2 of FORBIDDEN_POOL"},
    "keywords:frequency": {"keyword": "1 of KEYWORD_POOL", "frequency": (2, 3, 4), "relation": ("at least",)},
    "length_constraints:number_words": {
        "relation": ("at least", "less than"),
        "num_words": {"at least": (100, 150, 200), "less than": (180, 240, 300)},
    },  # noqa: E501
    "length_constraints:number_paragraphs": {"num_paragraphs": (2, 3, 4)},
    "detectable_content:postscript": {"postscript_marker": ("P.S.", "P.P.S")},
    "detectable_content:number_placeholders": {"num_placeholders": (1, 2, 3)},
    "detectable_format:number_bullet_lists": {"num_bullets": (2, 3, 4)},
    "detectable_format:number_highlighted_sections": {"num_highlights": (1, 2, 3)},
    "detectable_format:multiple_sections": {"section_spliter": ("Section", "SECTION"), "num_sections": (2, 3)},
    "detectable_format:title": {},
    "startend:end_checker": {"end_phrase": END_PHRASES},
    "change_case:english_lowercase": {},
    "punctuation:no_comma": {},
    "startend:quotation": {},
}
# combinations the registry allows but this generator refuses: their checkers read the same surface (capital letters,
# star-prefixed lines, the paragraph / section structure) so one answer cannot be built to satisfy both reliably
DECLARED_INCOMPATIBLE = frozenset(
    frozenset(p)
    for p in (
        ("change_case:english_lowercase", "detectable_content:postscript"),  # "P.S." is capitalized
        ("change_case:english_lowercase", "detectable_format:multiple_sections"),  # "Section" / "SECTION"
        ("change_case:english_lowercase", "startend:end_checker"),  # every end phrase is capitalized
        ("detectable_format:number_bullet_lists", "detectable_format:number_highlighted_sections"),  # "* " lines
        ("detectable_format:multiple_sections", "length_constraints:number_paragraphs"),  # two structures
    )
)
# a required ending, and a long structured response (a word floor over a paragraph structure)
END = (("startend:end_checker", {}),)
LONG = (("length_constraints:number_words", {"relation": "at least"}), ("length_constraints:number_paragraphs", {}))
REQUIRED_SETS = {"none": (), "end": END, "long": LONG, "paragraphs": (("length_constraints:number_paragraphs", {}),)}
TOPICS = (
    "Write a short guide for a neighbor who will water your vegetable garden while you are away for a week.",
    "Describe how a small public library could organize a weekend repair cafe for broken household items.",
    "Explain to a new volunteer how the community kitchen sorts donated food before the evening meal service.",
    "Write a note to a cycling club proposing a slower Sunday ride for members returning after an injury.",
    "Give advice to a student who is preparing a poster about local birds for a school science fair.",
    "Describe a quiet morning routine for a lighthouse keeper on a small island during the winter months.",
    "Write a welcome message for families joining a neighborhood choir that rehearses in an old church hall.",
    "Explain how a beekeeper might check the health of a hive before the first frost of the season.",
    "Write instructions for a family who is adopting an elderly cat from a rescue shelter for the first time.",
    "Describe how a village bakery could reduce waste from the bread that remains unsold at closing time.",
    "Write a letter to a pen pal describing the harvest festival held every autumn in your home town.",
    "Explain to a beginner how to plan a two day hiking trip along a well marked mountain trail.",
    "Write a short story outline about a clockmaker who repairs a tower clock that has stopped for years.",
    "Describe what a museum guide should tell visitors before they enter a room of fragile old maps.",
    "Write advice for a team that is moving its weekly board game night from a cafe to a park pavilion.",
    "Explain how a ferry crew might prepare passengers for a crossing when the sea is expected to be rough.",
    "Write a message to parents announcing a reading challenge at a primary school during the spring term.",
    "Describe how an urban rooftop garden could collect rainwater for its tomato and herb planters.",
    "Write a short speech for the opening of a renovated skate park built by local teenagers and volunteers.",
    "Explain to a new shop assistant how a secondhand bookstore decides the price of donated books.",
    "Write a postcard from a traveler who has just arrived at a mountain hut after a long snowy climb.",
    "Describe how a theater group might rehearse a play when half of the cast can only meet online.",
    "Write tips for a family planning a picnic at a lake where swimming is allowed only in marked areas.",
    "Explain how a community orchard could share its apple harvest fairly among the volunteers who help.",
    "Write a note to a landlord asking for a repair of a leaking kitchen tap in a rented apartment.",
    "Describe the duties of a night watch volunteer at a wildlife rescue center for injured hedgehogs.",
    "Write a plan for a weekend workshop that teaches retired neighbors to use video calls with family.",
    "Explain how a fishing cooperative could record its daily catch so that prices stay fair for everyone.",
    "Write a short review of an imaginary train journey through a valley famous for its stone bridges.",
    "Describe how a youth football coach might organize practice when the field is shared with another team.",
    "Write a thank you message to the volunteers who cleaned a river bank after a spring flood.",
    "Explain how a small observatory could host a public night for watching a meteor shower safely.",
    "Write a description of a market stall that sells handmade wooden toys at a winter fair.",
    "Describe how a hospital volunteer program might welcome visitors who do not speak the local language.",
    "Write a proposal for turning an empty corner shop into a tool lending library for the street.",
    "Explain how a sailing school prepares children for their first lesson in small boats on a calm bay.",
    "Write a message from a hotel manager to guests about a planned power outage on Tuesday morning.",
    "Describe how a farm could welcome school visits during the lambing season without stressing the animals.",
    "Write a short guide for a new member of a book club that meets in a different home every month.",
    "Explain how a mountain village could prepare its single road for heavy snowfall in early December.",
    "Write a note to a music teacher asking whether an adult beginner can join a group violin class.",
    "Describe how a community radio station could schedule shows run by volunteers with different jobs.",
    "Write instructions for house sitters looking after two dogs and a parrot in a country cottage.",
    "Explain how a zoo keeper might introduce a young giraffe to the rest of its herd for the first time.",
    "Write a short plan for a street party that closes the road for one afternoon in midsummer.",
    "Describe how a recycling center could explain its new sorting rules to residents of an apartment block.",
    "Write a letter to a local council suggesting more benches along the path beside the canal.",
    "Explain how a pottery studio could organize shared kiln firings for students with different schedules.",
)  # fmt: skip
# one constructed-answer vocabulary: lowercase English, no comma, no keyword or forbidden word, no "*" / "-" / digit
FILLER = (
    "this note covers the main points in a calm and clear way.",
    "the plan starts with the simple steps that matter most.",
    "everyone involved should read the notes before the day begins.",
    "small details can make the work easier for the whole group.",
    "the team will check the progress at the end of each week.",
    "good communication helps people feel welcome and prepared.",
    "the schedule leaves enough time for questions and short breaks.",
    "please keep the shared space tidy for the next visitors.",
    "the last step is to thank the people who helped along the way.",
    "a short summary at the end will help with the next meeting.",
)  # fmt: skip


def _registry():
    from lm_eval.tasks.ifeval import instructions_registry  # noqa: PLC0415 - the cap6 scorer's package

    return instructions_registry


def _args_keys(iid: str) -> list[str]:
    return list(_registry().INSTRUCTION_DICT[iid](iid).get_instruction_args_keys() or [])


def ifeval_description(iid: str, kwargs: dict) -> str:
    """The registry's own instruction sentence for ``iid`` built from ``kwargs`` (the scorer's ``if v`` filter
    applied), leaving the global ``random`` state as it was."""
    state = random.getstate()
    try:
        return _registry().INSTRUCTION_DICT[iid](iid).build_description(**{k: v for k, v in kwargs.items() if v})
    finally:
        random.setstate(state)


def ifeval_conflict(a: str, b: str) -> bool:
    conflicts = _registry().INSTRUCTION_CONFLICTS
    return (
        a == b or b in conflicts.get(a, ()) or a in conflicts.get(b, ()) or frozenset((a, b)) in DECLARED_INCOMPATIBLE
    )


def _draw_kwargs(rng: random.Random, iid: str, used_words: set[str], fixed: dict) -> dict:
    spec, out = IFEVAL_ALLOWLIST[iid], {}
    for key, pool in spec.items():
        if key in fixed:
            out[key] = fixed[key]
        elif pool == "2 of KEYWORD_POOL":
            out[key] = sorted(rng.sample([w for w in KEYWORD_POOL if w not in used_words], 2))
        elif pool == "2 of FORBIDDEN_POOL":
            out[key] = sorted(rng.sample(FORBIDDEN_POOL, 2))
        elif pool == "1 of KEYWORD_POOL":
            out[key] = rng.choice([w for w in KEYWORD_POOL if w not in used_words])
        elif isinstance(pool, dict):  # keyed by an earlier argument (num_words by relation)
            out[key] = rng.choice(pool[out["relation"]])
        else:
            out[key] = rng.choice(pool)
    for key in ("keywords", "keyword"):
        if key in out:
            used_words |= set(out[key] if isinstance(out[key], list) else [out[key]])
    return out


def ifeval_prompt(topic: str, descriptions: list[str], presentation: str = "prose") -> str:
    if presentation == "prose":
        return " ".join([topic, *descriptions])
    if presentation == "fields":
        return "Task: " + topic + "\nRequirements:\n" + "\n".join(f"{k}. {d}" for k, d in enumerate(descriptions, 1))
    raise ValueError(presentation)


def ifeval_candidate(rng: random.Random, n: int, required: str, stage: str, k: int) -> dict:
    """One candidate recipe of ``n`` constraints holding the ``required`` set (:data:`REQUIRED_SETS`), drawn from
    the family stream ``rng``; rendered from its emitted kwargs. Validity is :func:`ifeval_recipe_problems`'s."""
    picks: list[tuple[str, dict]] = list(REQUIRED_SETS[required])
    pool = [iid for iid in sorted(IFEVAL_ALLOWLIST) if all(not ifeval_conflict(iid, p) for p, _ in picks)]
    rng.shuffle(pool)
    for iid in pool:
        if len(picks) >= n:
            break
        if all(not ifeval_conflict(iid, p) for p, _ in picks):
            picks.append((iid, {}))
    rng.shuffle(picks)
    used: set[str] = set()
    ids = [iid for iid, _ in picks]
    kwargs = [_draw_kwargs(rng, iid, used, fixed) for iid, fixed in picks]
    topic = rng.choice(TOPICS)
    desc = [ifeval_description(i, kw) for i, kw in zip(ids, kwargs, strict=True)]
    prompt = ifeval_prompt(topic, desc)
    recipe = {"instruction_id_list": ids, "kwargs": kwargs, "topic": TOPICS.index(topic)}
    return {
        "id": f"ifeval-fresh{stage}-{k:03d}-{_digest([prompt, recipe], 8)}",
        "domain": "ifeval",
        "source": "fresh:ifeval_style",
        "prompt": prompt,
        "instruction_id_list": ids,
        "kwargs": kwargs,
        "family": "ifeval",
        "stratum": f"ifeval_{min(len(ids), 3)}c" + ("+" if len(ids) >= 3 else ""),
        "difficulty": len(ids),
        "required": required,
        "topic_id": TOPICS.index(topic),
        "recipe_id": _digest(recipe),
        "grader": CE.CAPABILITY_GRADER_VERSION,
        "origin": "fresh:ifeval_style",
        "generator": GENERATOR_VERSION,
    }


def _count_words(text: str) -> int:
    from lm_eval.tasks.ifeval import instructions_util  # noqa: PLC0415

    return instructions_util.count_words(text)


def ifeval_answer(row: dict, violate: str | None = None) -> str:
    """A constructed final answer for an IFEval-style row satisfying every instruction, or (``violate``) breaking
    exactly that one by a targeted change."""
    spec = dict(zip(row["instruction_id_list"], row["kwargs"], strict=True))

    def want(iid: str) -> bool:
        return iid in spec and iid != violate

    def breaks(iid: str) -> bool:  # the instruction is in the recipe and is the one to break
        return iid in spec and iid == violate

    filler = iter(FILLER * 40)
    n_units = 1
    if "length_constraints:number_paragraphs" in spec:
        n = spec["length_constraints:number_paragraphs"]["num_paragraphs"]
        n_units = n - 1 if breaks("length_constraints:number_paragraphs") else n
    if "detectable_format:multiple_sections" in spec:
        n = spec["detectable_format:multiple_sections"]["num_sections"]
        n_units = n - 1 if breaks("detectable_format:multiple_sections") else n
    units = [[next(filler), next(filler)] for _ in range(max(1, n_units))]
    first = units[0]
    if want("keywords:existence"):
        a, b = spec["keywords:existence"]["keywords"]
        first.append(f"we also mention the {a} and the {b} here.")
    if "keywords:frequency" in spec:
        kw = spec["keywords:frequency"]
        times = kw["frequency"] - (1 if breaks("keywords:frequency") else 0)
        first += [f"the {kw['keyword']} matters here." for _ in range(times)]
    if breaks("keywords:forbidden_words"):
        first.append(f"this part is {spec['keywords:forbidden_words']['forbidden_words'][0]} easy.")
    if "detectable_content:number_placeholders" in spec:
        n = spec["detectable_content:number_placeholders"]["num_placeholders"] - breaks(
            "detectable_content:number_placeholders"
        )
        if n:
            first.append("please fill in " + " and ".join(f"[detail {chr(97 + j)}]" for j in range(n)) + ".")
    if "detectable_format:number_highlighted_sections" in spec:
        n = spec["detectable_format:number_highlighted_sections"]["num_highlights"] - breaks(
            "detectable_format:number_highlighted_sections"
        )
        if n:
            first.append("remember " + " and ".join(f"*key point {chr(97 + j)}*" for j in range(n)) + ".")
    if breaks("punctuation:no_comma"):
        first.append("first, read the plan.")
    bullets = []
    if "detectable_format:number_bullet_lists" in spec:
        n = spec["detectable_format:number_bullet_lists"]["num_bullets"] + breaks(
            "detectable_format:number_bullet_lists"
        )
        bullets = [f"* point {chr(97 + j)} of the plan." for j in range(n)]

    def render(units) -> str:
        texts = [" ".join(u) for u in units]
        if bullets:
            texts[0] += "\n" + "\n".join(bullets)
        if "detectable_format:multiple_sections" in spec:
            sp = spec["detectable_format:multiple_sections"]["section_spliter"]
            body = "\n\n".join(f"{sp} {k}\n{t}" for k, t in enumerate(texts, 1))
        else:
            body = "\n\n***\n\n".join(texts)
        if want("detectable_format:title"):
            body = "<<a short plan>>\n\n" + body
        if want("detectable_content:postscript"):
            body += f"\n\n{spec['detectable_content:postscript']['postscript_marker']} thanks for reading this note."
        if "startend:end_checker" in spec:
            body += " " + (spec["startend:end_checker"]["end_phrase"] if want("startend:end_checker") else "bye.")
        if breaks("change_case:english_lowercase"):
            body = "Note: " + body
        if want("startend:quotation"):
            body = f'"{body}"'
        return body

    words = spec.get("length_constraints:number_words")
    if words:
        floor = words["relation"] == "at least"
        pad = floor != breaks(
            "length_constraints:number_words"
        )  # pad above the floor, or past the ceiling to break it
        while pad and _count_words(render(units)) < words["num_words"] + 5:
            units[-1].append(next(filler))
    return render(units)


def ifeval_recipe_problems(row: dict) -> list[str]:
    """Why an IFEval-style row is not a valid recipe (empty when it is): every instruction on the allowlist, no
    conflicting pair, the kwargs exactly the instruction's arguments with pinned, non-empty values, the rendered
    sentence the same under any random state and present in the prompt, the constructed answer passing strict
    prompt-level cap6 grading, and each targeted violation failing its instruction and the prompt."""
    out = []
    ids, kws = row.get("instruction_id_list") or [], row.get("kwargs") or []
    if len(ids) != len(kws) or not ids:
        return ["instruction_id_list and kwargs empty or of different length"]
    if len(set(ids)) != len(ids):
        out.append("an instruction repeats")
    for k, a in enumerate(ids):
        if a not in IFEVAL_ALLOWLIST:
            return out + [f"{a} is not on the allowlist"]
        out += [f"{a} conflicts with {b}" for b in ids[k + 1 :] if ifeval_conflict(a, b)]
    for iid, kw in zip(ids, kws, strict=True):
        if sorted(kw) != sorted(_args_keys(iid)) or sorted(kw) != sorted(IFEVAL_ALLOWLIST[iid]):
            out.append(f"{iid}: kwargs {sorted(kw)} are not its explicit arguments {sorted(_args_keys(iid))}")
            continue
        if any(not v for v in kw.values()):
            out.append(f"{iid}: an empty argument would take the registry's random default")
        texts, state = set(), random.getstate()
        try:
            for s in (0, 1):  # the registry draws a missing argument from the global random state
                random.seed(s)
                texts.add(ifeval_description(iid, kw))
        finally:
            random.setstate(state)
        if len(texts) != 1:
            out.append(f"{iid}: its sentence depends on the random state")
        elif texts.pop() not in row["prompt"]:
            out.append(f"{iid}: its rendered sentence is not in the prompt")
    if out:
        return out
    g = CE.grade_ifeval(ifeval_answer(row), row)
    if not g["correct"]:
        failed = [i for i, okay in zip(ids, g["instruction_strict"], strict=True) if not okay]
        return [f"the constructed answer fails {failed}"]
    for k, iid in enumerate(ids):
        g = CE.grade_ifeval(ifeval_answer(row, violate=iid), row)
        if g["correct"] or g["instruction_strict"][k]:
            out.append(f"the targeted violation of {iid} passes it")
    return out


# =====================================================================================================================
# templated arithmetic: a second solver re-derives every operand from the rendered text

NAMES = ("Amara", "Bruno", "Chen", "Dalia", "Emeka", "Farah", "Goran", "Hana", "Ines", "Jonas", "Kofi", "Lena")
FRACTION_WORDS = {2: "half", 3: "third", 4: "quarter", 5: "fifth"}


@dataclass(frozen=True)
class Structure:
    """One story / operation structure: ``draw(rng)`` its slots (operand ranges, exact division), ``clauses`` and
    ``question`` its rendering, ``solve`` the generator's answer, ``patterns`` the second solver's clause regexes
    (each must match the rendered text exactly once; together they read every number in it), ``plan`` the second
    solver's exact-fraction program over the parsed operands, ``wrong`` a plausible wrong final."""

    id: str
    steps: int
    unit: str
    draw: Callable[[random.Random], dict]
    clauses: Callable[[dict], list[str]]
    question: Callable[[dict], str]
    solve: Callable[[dict], int]
    patterns: tuple[tuple[str, tuple[str, ...]], ...]
    plan: tuple[tuple[str, str, str], ...]
    wrong: Callable[[dict], int]


def _until(rng: random.Random, make: Callable[[random.Random], dict], ok: Callable[[dict], bool]) -> dict:
    for _ in range(1000):
        s = make(rng)
        if ok(s):
            return s
    raise RuntimeError("no operands in range")


def _shop(rng):
    def make(r):
        return {"name": r.choice(NAMES), "a": r.randint(2, 6), "p": r.randint(2, 9), "b": r.randint(2, 8),
                "q": r.randint(1, 4), "bill": r.choice((50, 100))}  # fmt: skip

    return _until(rng, make, lambda s: s["a"] * s["p"] + s["b"] * s["q"] < s["bill"])


def _share(rng):
    def make(r):
        s = {"a": r.randint(3, 9), "b": r.randint(6, 15), "d": r.randint(3, 8)}
        s["c"] = s["a"] * s["b"] - s["d"] * r.randint(2, s["a"] * s["b"] // s["d"])
        return s

    return _until(rng, make, lambda s: 2 <= s["c"] <= s["a"] * s["b"] // 2)


def _travel(rng):
    def make(r):
        return {"r1": r.randint(8, 20), "h1": r.randint(2, 5), "r2": r.randint(8, 20), "h2": r.randint(2, 5)}

    return _until(rng, make, lambda s: s["r1"] != s["r2"] and s["h1"] != s["h2"])


def _recipe(rng):
    def make(r):
        per, n = r.randint(15, 40), r.randint(2, 6)
        return {"g": per * n, "n": n, "m": r.randint(3, 12), "per": per}

    s = _until(rng, make, lambda s: s["m"] != s["n"])
    s.pop("per")
    return s


def _savings(rng):
    def make(r):
        return {"name": r.choice(NAMES), "x": r.randint(10, 60), "s": r.randint(5, 25), "w": r.randint(3, 10),
                "k": r.choice(sorted(FRACTION_WORDS))}  # fmt: skip

    return _until(rng, make, lambda s: (s["x"] + s["s"] * s["w"]) % s["k"] == 0)


def _inventory(rng):
    def make(r):
        return {"a": r.randint(4, 12), "b": r.randint(10, 30), "c": r.randint(5, 20), "d": r.randint(2, 7)}

    return _until(rng, make, lambda s: s["c"] * s["d"] < s["a"] * s["b"] and s["c"] != 1)


ARITH_STRUCTURES = (
    Structure(
        "shop_change", 3, "dollars", _shop,
        lambda s: [f"{s['name']} buys {s['a']} notebooks that cost {s['p']} dollars each.",
                   f"{s['name']} also buys {s['b']} pens that cost {s['q']} dollars each.",
                   f"{s['name']} pays with one {s['bill']}-dollar bill."],
        lambda s: f"How many dollars of change does {s['name']} receive?",
        lambda s: s["bill"] - (s["a"] * s["p"] + s["b"] * s["q"]),
        ((r"buys (\d+) notebooks that cost (\d+) dollars each", ("a", "p")),
         (r"buys (\d+) pens that cost (\d+) dollars each", ("b", "q")),
         (r"pays with one (\d+)-dollar bill", ("bill",))),
        (("t1", "a*p", ""), ("t2", "b*q", ""), ("t3", "t1+t2", ""), ("out", "bill-t3", "")),
        lambda s: s["bill"] - s["a"] * s["p"],
    ),
    Structure(
        "share_equal", 3, "markers", _share,
        lambda s: [f"A school receives {s['a']} boxes of markers with {s['b']} markers in each box.",
                   f"The office keeps {s['c']} markers.",
                   f"The remaining markers are shared equally among {s['d']} classrooms."],
        lambda s: "How many markers does each classroom get?",
        lambda s: (s["a"] * s["b"] - s["c"]) // s["d"],
        ((r"receives (\d+) boxes of markers with (\d+) markers in each box", ("a", "b")),
         (r"office keeps (\d+) markers", ("c",)), (r"equally among (\d+) classrooms", ("d",))),
        (("t1", "a*b", ""), ("t2", "t1-c", ""), ("out", "t2/d", "")),
        lambda s: s["a"] * s["b"] - s["c"],
    ),
    Structure(
        "travel_distance", 3, "kilometers", _travel,
        lambda s: [f"A cyclist rides at {s['r1']} kilometers per hour for {s['h1']} hours.",
                   f"Then the cyclist rides at {s['r2']} kilometers per hour for {s['h2']} hours."],
        lambda s: "How many kilometers does the cyclist ride in total?",
        lambda s: s["r1"] * s["h1"] + s["r2"] * s["h2"],
        ((r"A cyclist rides at (\d+) kilometers per hour for (\d+) hours", ("r1", "h1")),
         (r"the cyclist rides at (\d+) kilometers per hour for (\d+) hours", ("r2", "h2"))),
        (("t1", "r1*h1", ""), ("t2", "r2*h2", ""), ("out", "t1+t2", "")),
        lambda s: s["r1"] * s["h1"] + s["r2"],
    ),
    Structure(
        "recipe_scale", 2, "grams", _recipe,
        lambda s: [f"A recipe uses {s['g']} grams of flour to make {s['n']} pancakes."],
        lambda s: f"How many grams of flour are needed to make {s['m']} pancakes?",
        lambda s: s["g"] * s["m"] // s["n"],
        ((r"uses (\d+) grams of flour to make (\d+) pancakes", ("g", "n")), (r"needed to make (\d+) pancakes", ("m",))),
        (("t1", "g/n", ""), ("out", "t1*m", "")),
        lambda s: s["g"] * s["m"],
    ),
    Structure(
        "savings_fraction", 4, "dollars", _savings,
        lambda s: [f"{s['name']} has {s['x']} dollars.",
                   f"{s['name']} saves {s['s']} dollars every week for {s['w']} weeks.",
                   f"Then {s['name']} spends one {FRACTION_WORDS[s['k']]} of all the money on a gift."],
        lambda s: f"How many dollars does {s['name']} have left?",
        lambda s: (s["x"] + s["s"] * s["w"]) - (s["x"] + s["s"] * s["w"]) // s["k"],
        ((r"has (\d+) dollars", ("x",)), (r"saves (\d+) dollars every week for (\d+) weeks", ("s", "w")),
         (r"spends one (half|third|quarter|fifth) of", ("k",))),
        (("t1", "s*w", ""), ("t2", "x+t1", ""), ("t3", "t2/k", ""), ("out", "t2-t3", "")),
        lambda s: s["x"] + s["s"] * s["w"],
    ),
    Structure(
        "inventory_days", 3, "apples", _inventory,
        lambda s: [f"A store has {s['a']} crates with {s['b']} apples in each crate.",
                   f"The store sells {s['c']} apples every day for {s['d']} days."],
        lambda s: "How many apples does the store have left?",
        lambda s: s["a"] * s["b"] - s["c"] * s["d"],
        ((r"has (\d+) crates with (\d+) apples in each crate", ("a", "b")),
         (r"sells (\d+) apples every day for (\d+) days", ("c", "d"))),
        (("t1", "a*b", ""), ("t2", "c*d", ""), ("out", "t1-t2", "")),
        lambda s: s["a"] * s["b"] - s["c"],
    ),
)  # fmt: skip
ARITH_BY_ID = {s.id: s for s in ARITH_STRUCTURES}


def arith_problem(structure: Structure, slots: dict, presentation: str = "prose") -> str:
    clauses, question = structure.clauses(slots), structure.question(slots)
    if presentation == "prose":
        return " ".join([*clauses, question])
    if presentation == "fields":
        return "Given:\n" + "\n".join(f"- {c}" for c in clauses) + "\nQuestion: " + question
    raise ValueError(presentation)


def arith_row(structure: Structure, slots: dict, stage: str, k: int, presentation: str = "prose") -> dict:
    problem = arith_problem(structure, slots, presentation)
    prompt = problem + E.MATH_SUFFIX
    return {
        "id": f"arith-fresh{stage}-{k:03d}-{_digest(problem, 8)}",
        "domain": "gsm8k",
        "source": "fresh:templated_arithmetic",
        "problem": problem,
        "answer": str(structure.solve(slots)),
        "prompt": prompt,
        "messages": [{"role": "user", "content": prompt}],
        "family": "arith",
        "stratum": f"arith_{structure.id}",
        "template_id": structure.id,
        "steps": structure.steps,
        "difficulty": structure.steps,
        "unit": structure.unit,
        "slots": dict(slots),
        "grader": E.GRADER_VERSION,
        "origin": "fresh:templated_arithmetic",
        "generator": GENERATOR_VERSION,
    }


def _plan_eval(plan, env: dict) -> Fraction:
    env = dict(env)
    for name, expr, _ in plan:
        m = re.fullmatch(r"(\w+)([-+*/])(\w+)", expr)
        a, op, b = Fraction(env[m.group(1)]), m.group(2), Fraction(env[m.group(3)])
        env[name] = {"+": a + b, "-": a - b, "*": a * b, "/": a / b}[op]
    return env["out"]


def arith_solve_text(structure: Structure, problem: str) -> tuple[dict, Fraction]:
    """The second solver: every operand read back from the RENDERED problem (each clause pattern exactly once, every
    number in the text accounted for), then the structure's exact-fraction plan. Raises ``ValueError``."""
    words = {v: k for k, v in FRACTION_WORDS.items()}
    parsed: dict = {}
    digits = []  # the operands written as numerals (a fraction word is not one)
    for pattern, keys in structure.patterns:
        found = re.findall(pattern, problem)
        if len(found) != 1:
            raise ValueError(f"{structure.id}: {pattern!r} matches {len(found)} times")
        vals = found[0] if isinstance(found[0], tuple) else (found[0],)
        for key, v in zip(keys, vals, strict=True):
            parsed[key] = words[v] if v in words else int(v)
            if v not in words:
                digits.append(int(v))
    numbers = sorted(int(x) for x in re.findall(r"\d+", problem))
    read = sorted(digits)
    if numbers != read:
        raise ValueError(f"{structure.id}: numbers {numbers} are not the operands read {read}")
    return parsed, _plan_eval(structure.plan, parsed)


def arith_problems(row: dict) -> list[str]:
    """Why an arithmetic row is not gradeable: the second solver's operands and answer must be the slots and the
    gold, the answer a positive integer (exact division), the unit named in the question, and the v6 grader must
    pass the boxed gold and fail the plausible wrong final."""
    st = ARITH_BY_ID.get(row.get("template_id"))
    if st is None:
        return [f"unknown template {row.get('template_id')!r}"]
    try:
        parsed, value = arith_solve_text(st, row["problem"])
    except (ValueError, KeyError, ZeroDivisionError) as e:
        return [f"second solver: {e}"]
    out = []
    slots = {k: v for k, v in row["slots"].items() if k != "name"}
    if parsed != slots:
        out.append("the rendered operands are not the slots")
    if value.denominator != 1 or value <= 0 or str(value.numerator) != row["answer"]:
        out.append(f"the second solver gives {value}, the gold is {row['answer']}")
    if st.unit not in st.question(row["slots"]):
        out.append(f"the question does not name the unit {st.unit}")
    if row["prompt"] != row["problem"] + E.MATH_SUFFIX:
        out.append("the prompt is not the problem with the final-answer convention")
    wrong = str(st.wrong(row["slots"]))
    if wrong == row["answer"]:
        out.append("the plausible wrong final equals the gold")
    if not E.grade_math(f"The answer is \\boxed{{{row['answer']}}}.", row["answer"])["correct"]:
        out.append("v6 refuses the boxed gold")
    if E.grade_math(f"The answer is \\boxed{{{wrong}}}.", row["answer"])["correct"]:
        out.append("v6 accepts the plausible wrong final")
    return out


# =====================================================================================================================
# format twins (probe B)


def make_twin(base: dict) -> dict:
    """The pre-chosen second presentation of ``base`` (:data:`TWIN_VARIATION`): same task, target, constraints and
    answer syntax; ``underlying_id`` the base's id."""
    family = base["family"]
    twin = dict(base, id=f"{base['id']}-twin", twin_of=base["id"], underlying_id=base["id"])
    if family == "proc":
        twin.update(prompt=PROC_TWIN_WRAPPER.format(prompt=base["prompt"]), presentation="wrapper")
        twin["messages"] = [{"role": "user", "content": twin["prompt"]}]
    elif family == "ifeval":
        desc = [ifeval_description(i, kw) for i, kw in zip(base["instruction_id_list"], base["kwargs"], strict=True)]
        twin.update(prompt=ifeval_prompt(TOPICS[base["topic_id"]], desc, "fields"), presentation="fields")
    elif family == "arith":
        st = ARITH_BY_ID[base["template_id"]]
        problem = arith_problem(st, base["slots"], "fields")
        prompt = problem + E.MATH_SUFFIX
        twin.update(problem=problem, prompt=prompt, messages=[{"role": "user", "content": prompt}],
                    presentation="fields")  # fmt: skip
    else:
        raise ValueError(family)
    return twin


GRADING_FIELDS = {"proc": ("domain", "code", "call", "answer"), "ifeval": ("domain", "instruction_id_list", "kwargs"),
                  "arith": ("domain", "answer", "slots", "template_id")}  # fmt: skip


def twin_problems(base: dict, twin: dict, executor=None) -> list[str]:
    """The semantic check of a format pair before dispatch: the same grading target, the declared variation of the
    base's rendering and nothing else, and the twin gradeable by the same grader."""
    family = base["family"]
    out = [f"{k} differs" for k in GRADING_FIELDS[family] if base.get(k) != twin.get(k)]
    if twin.get("underlying_id") != base["id"] or twin.get("twin_of") != base["id"]:
        out.append("the twin does not name its base")
    if family == "proc":
        if twin["prompt"] != PROC_TWIN_WRAPPER.format(prompt=base["prompt"]):
            out.append("the twin is not the declared wrapper around the base prompt")
        if executor is not None:
            out += proc_problems(base, executor)
    elif family == "ifeval":
        desc = [ifeval_description(i, kw) for i, kw in zip(base["instruction_id_list"], base["kwargs"], strict=True)]
        if twin["prompt"] != ifeval_prompt(TOPICS[base["topic_id"]], desc, "fields"):
            out.append("the twin is not the labelled-fields rendering of the base")
        out += [f"twin: {p}" for p in ifeval_recipe_problems(twin)]
    elif family == "arith":
        out += [f"twin: {p}" for p in arith_problems(twin)]
        if twin["problem"] != arith_problem(ARITH_BY_ID[base["template_id"]], base["slots"], "fields"):
            out.append("the twin is not the labelled-fields rendering of the base")
    return out


def recipe_registry() -> dict:
    """Everything the generators draw from, as data (bound into the stage plan digest before any draw)."""
    return {
        "generator_version": GENERATOR_VERSION,
        "proc": {"bands": PROC_BANDS, "set": "B", "twin_wrapper": PROC_TWIN_WRAPPER, "holdout_key": E.HOLDOUT_KEY},
        "ifeval": {
            "allowlist": IFEVAL_ALLOWLIST, "declared_incompatible": sorted(sorted(p) for p in DECLARED_INCOMPATIBLE),
            "required_sets": {k: [list(x) for x in v] for k, v in REQUIRED_SETS.items()}, "topics": TOPICS,
            "keyword_pool": KEYWORD_POOL, "forbidden_pool": FORBIDDEN_POOL, "end_phrases": END_PHRASES,
            "lm_eval": CE.IFEVAL_VERSION, "grader": CE.CAPABILITY_GRADER_VERSION,
        },
        "arith": {
            "structures": [{"id": s.id, "steps": s.steps, "unit": s.unit, "patterns": s.patterns, "plan": s.plan}
                           for s in ARITH_STRUCTURES],
            "names": NAMES, "fractions": FRACTION_WORDS, "grader": E.GRADER_VERSION, "suffix": E.MATH_SUFFIX,
        },
        "twins": TWIN_VARIATION,
    }  # fmt: skip
