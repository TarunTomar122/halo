"""Elastic-Loop Mini general-capability (anti-forgetting) scorers, per ``research/elastic_loop/NEON-general-traces-r1.md``
Section 4, for the eval sets ``scripts/benchmarks/prepare_general_traces_data.py`` writes. Pure Python;
``competition.elastic_loop.grade_item`` dispatches here and adds ``truncated`` / ``grader_version``.

  * IFEval (``ifeval``): Google's official instruction checkers through EleutherAI lm-evaluation-harness
    (``pip install 'lm-eval[ifeval]'``: ``lm_eval.tasks.ifeval``, which carries ``instructions.py``,
    ``instructions_registry.py`` and ``instructions_util.py`` from google-research ``instruction_following_eval``, and
    needs ``nltk``'s ``punkt_tab`` data and ``langdetect``). Nothing is vendored: :func:`grade_ifeval` calls the
    harness's own ``test_instruction_following_strict`` / ``_loose`` on the final answer, so prompt-level strict is
    ``correct`` and the per-instruction strict / loose lists ride along. ``langdetect`` is seeded (0) so
    ``language:response_language`` grades the same text the same way on every run.
  * MMLU-Pro (``mmlu_pro``): :func:`extract_choice`, the published TIGER-Lab MMLU-Pro answer cascade ("answer is X"
    first, then the last "answer: X", then a lone label or the last standalone option letter) after a minimal LaTeX /
    markdown pre-normalization (``\\boxed{}``, ``\\(B\\)``, ``$B$``, ``**B**``), within the item's options, per
    ``research/elastic_loop/NEON-mmlu-pro-scoring.md``. Out-of-range or no letter is wrong (``parse_ok`` false, never
    a random guess). The grade records the stage (``method``) and the Strict-Explicit letter
    (:func:`extract_choice_strict`, no prose fallback) so the summaries can report both.
  * BFCL v3 simple / multiple (``bfcl_simple`` / ``bfcl_multiple``): :func:`ast_check`, a port of the Gorilla
    ``ast_checker`` (``bfcl/eval_checker/ast_eval/ast_checker.py``, Python language) over the model's native tool
    calls (:func:`parse_tool_calls`): exact call count, function name, required parameters, no parameter outside the
    function and the possible answer, typed values (int is accepted for a float; BFCL's one-level nested type check
    for arrays / tuples), strings compared after BFCL's ``standardize_string``, lists and dicts element-wise, and every
    possible-answer parameter without ``""`` among its values present. A tool call is one Inkling 2 message
    ``<|message_model|>NAME<|content_invoke_tool_json|>{"name":NAME,"args":{...}}<|end_message|>`` (the format the
    Inkling-2-Mini chat template renders an assistant ``tool_calls`` entry in); a reply without one is wrong. A call in
    any other encoding (``<|content_invoke_tool_text|>``, unverified on GPU output) is a flagged parse failure
    (``tool_call_unknown_format``), never guessed at.

``CAPABILITY_GRADER_VERSION`` versions these scorers separately from ``elastic_loop.GRADER_VERSION`` (math / Python):
capability records carry both, and an eval resume refuses capability records of another capability version or
without their grading targets (``TARGET_FIELDS``).
"""

from __future__ import annotations

import json
import re
from typing import Any

CAPABILITY_DOMAINS = ("ifeval", "mmlu_pro", "bfcl_simple", "bfcl_multiple")
# cap1: the first scorers (e59ae083). cap2 (review of 83bc9828): MMLU-Pro grades the final committed answer within the
# item's options (an option mention is not an answer, ambiguity is wrong); a BFCL call outside the template's JSON
# encoding, or with arguments outside its "args" object, is a flagged parse failure. cap3 (re-review of af5a4b33): the
# LAST explicit MMLU-Pro commitment wins, so a later correction ("... the final answer is B") overrides an earlier box.
# cap4 (re-review of d4aa7092): a rejected or supposed declaration ("it would be a mistake to conclude that the answer
# is A", "if the answer is A") is no commitment, and only a FINAL commitment (a box, "final answer: X", a lone last-line
# label) overrides an earlier box; a later generic declaration of another option makes the reply ambiguous.
# cap5 (NEON-mmlu-pro-scoring.md): MMLU-Pro uses the TIGER-Lab extraction cascade with minimal LaTeX / markdown
# pre-normalization instead of the cap2-cap4 commitment / negation heuristics.
# cap6 (review of 984ab7a0): grades unchanged from cap5; an eval record carries every item field its grade reads
# besides the reply (``TARGET_FIELDS``) so a paired report can check that all arms were graded against one target, and
# an eval resume refuses capability records without them (cap5 records may lack them, so they are refused too).
CAPABILITY_GRADER_VERSION = "cap6"
TOOL_DOMAINS = ("bfcl_simple", "bfcl_multiple")
# what a cap6 eval record copies from its item: the grading target of a domain without a scalar ``answer`` (the
# record's ``gold``). IFEval reads the instruction ids and their kwargs (lm-eval 0.4.13 has no instruction that reads
# the prompt text, which ``prompt_token_ids`` covers anyway); BFCL the possible answers and the raw function schema
# (parameter types, required parameters), which the rendered ``tools`` the prompt shows need not distinguish.
TARGET_FIELDS = {
    "ifeval": ("instruction_id_list", "kwargs"),
    "bfcl_simple": ("possible_answer", "function"),
    "bfcl_multiple": ("possible_answer", "function"),
}

# item fields each domain's scorer reads (besides ``id`` / ``prompt`` / ``domain``)
REQUIRED_FIELDS = {
    "ifeval": ("instruction_id_list", "kwargs"),
    "mmlu_pro": ("answer",),
    "bfcl_simple": ("function", "tools", "possible_answer"),
    "bfcl_multiple": ("function", "tools", "possible_answer"),
}


def item_problems(item: dict) -> list[str]:
    """Why a capability eval row cannot be scored (empty when it can)."""
    domain = item.get("domain")
    out = [f"needs '{k}'" for k in REQUIRED_FIELDS.get(domain, ()) if item.get(k) is None]
    if out:
        return out
    if domain == "ifeval" and len(item["instruction_id_list"]) != len(item["kwargs"]):
        out.append("instruction_id_list and kwargs differ in length")
    if domain == "mmlu_pro":
        if item["answer"] not in LETTERS:
            out.append(f"answer {item['answer']!r} is not a letter A-J")
        elif item.get("answer_index") is not None and LETTERS.index(item["answer"]) != item["answer_index"]:
            out.append("answer and answer_index disagree")
        elif item.get("options") is not None and LETTERS.index(item["answer"]) >= len(item["options"]):
            out.append(f"answer {item['answer']!r} is outside the {len(item['options'])} options")
    if domain in TOOL_DOMAINS:
        out += bfcl_gold_problems(item)
    return out


def bfcl_gold_problems(item: dict) -> list[str]:
    """Why a BFCL row's gold cannot be scored: ``possible_answer`` must be a non-empty list of ``{name: {param:
    [allowed values]}}`` entries, each naming a function the row declares."""
    gold = item["possible_answer"]
    if not (isinstance(gold, list) and gold):
        return ["possible_answer is not a non-empty list"]
    declared = {f.get("name") for f in item["function"] if isinstance(f, dict)}
    out = []
    for k, entry in enumerate(gold):
        if not (isinstance(entry, dict) and len(entry) == 1):
            out.append(f"possible_answer[{k}] is not one {{name: params}} entry")
            continue
        name, params = next(iter(entry.items()))
        if name not in declared:
            out.append(f"possible_answer[{k}] names {name!r}, which the row does not declare")
        elif not isinstance(params, dict):
            out.append(f"possible_answer[{k}] params are not an object")
    return out


# =====================================================================================================================
# IFEval: the official checkers from lm-evaluation-harness

IFEVAL_VERSION = "0.4.13"  # the harness whose checkers and aggregation the scorer was verified against
IFEVAL_PACKAGE = f"lm-eval[ifeval]=={IFEVAL_VERSION}"


def _ifeval_utils():
    try:
        import langdetect  # noqa: PLC0415
        from lm_eval.tasks.ifeval import utils  # noqa: PLC0415
    except ImportError as e:
        raise ImportError(f"IFEval grading needs the official checkers: pip install '{IFEVAL_PACKAGE}' ({e})") from e
    langdetect.DetectorFactory.seed = 0
    return utils


def ifeval_backend() -> dict:
    """Import the checkers, require lm-eval ``IFEVAL_VERSION`` exactly (another release may change a checker) and
    prove the ``punkt_tab`` sentence splitter loads (``length_constraints:number_sentences``); ``{"package",
    "version"}``. Call before a GPU run so a missing or other package, or missing NLTK data, fails before any
    generation."""
    import importlib.metadata  # noqa: PLC0415

    _ifeval_utils()
    version = importlib.metadata.version("lm_eval")
    if version != IFEVAL_VERSION:
        raise ImportError(
            f"IFEval grading is verified against lm-eval {IFEVAL_VERSION}, not {version}: pip install '{IFEVAL_PACKAGE}'"
        )
    import nltk  # noqa: PLC0415

    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError as e:
        raise LookupError(
            "IFEval needs NLTK's punkt_tab data: on a node with network, python -m nltk.downloader -d DIR punkt_tab "
            "and export NLTK_DATA=DIR"
        ) from e
    return {"package": "lm_eval", "version": version}


def grade_ifeval(text: str, item: dict) -> dict:
    """Prompt-level strict (``correct``) and the per-instruction strict / loose results for one IFEval row, exactly
    as ``lm_eval.tasks.ifeval.utils.process_results`` scores a generation (its kwargs filter drops ``None`` values,
    which the HuggingFace parquet carries for every unused argument)."""
    utils = _ifeval_utils()
    text = text or ""
    inp = utils.InputExample(
        key=item["id"],
        instruction_id_list=list(item["instruction_id_list"]),
        prompt=item["prompt"],
        kwargs=[dict(k or {}) for k in item["kwargs"]],
    )
    strict = utils.test_instruction_following_strict(inp, text)
    loose = utils.test_instruction_following_loose(inp, text)
    return {
        "parse_ok": bool(text.strip()),
        "correct": bool(strict.follow_all_instructions),
        "pred": text[:200],
        "method": "ifeval_strict",
        "instruction_ids": list(item["instruction_id_list"]),
        "instruction_strict": [bool(x) for x in strict.follow_instruction_list],
        "instruction_loose": [bool(x) for x in loose.follow_instruction_list],
        "prompt_loose": bool(loose.follow_all_instructions),
    }


# =====================================================================================================================
# MMLU-Pro: the option letter

LETTERS = "ABCDEFGHIJ"
# what :func:`extract_choice` reports: the stage that found the letter, or why there is none
MMLU_PRO_METHODS = ("answer_is", "answer_colon", "lone_letter", "last_letter", "unparsed", "out_of_range")
# the stages that read an explicit answer; ``last_letter`` (the prose fallback) is what Strict-Explicit drops
EXPLICIT_METHODS = ("answer_is", "answer_colon", "lone_letter")
_TEX_WRAP = re.compile(r"\\(?:boxed|fbox|text|textbf|mathrm|mathbf|textrm)\s*\{([^{}]*)\}")
_MATH_DELIM = re.compile(r"\\[()\[\]]|\$")
_ANSWER_IS = re.compile(r"[aA]nswer\s+is:?\s+\(?([A-J])\)?(?![A-Za-z0-9])")
_ANSWER_COLON = re.compile(r".*[aA]nswer:\s*\(?([A-J])\)?(?![A-Za-z0-9])", re.DOTALL)
_LONE_LETTER = re.compile(r"^\(?([A-J])\)?\.?$")
_STANDALONE = re.compile(r"\b([A-J])\b")


def normalize_reply(text: str) -> str:
    """Step 0 of the cap5 parser: drop markdown ``*``; unwrap ``\\boxed{}`` / ``\\fbox{}`` / ``\\text{}`` /
    ``\\textbf{}`` / ``\\mathrm{}`` / ``\\mathbf{}`` / ``\\textrm{}`` to their content (innermost first, 3 passes, so
    ``\\boxed{\\text{(B)}}`` is ``(B)``); drop the math delimiters ``\\(`` ``\\)`` ``\\[`` ``\\]`` ``$``; collapse
    horizontal whitespace and strip."""
    s = (text or "").replace("*", "")
    for _ in range(3):
        s = _TEX_WRAP.sub(r"\1", s)
    s = _MATH_DELIM.sub("", s)
    return re.sub(r"[ \t]+", " ", s).strip()


def extract_choice(text: str, n_options: int = len(LETTERS)) -> tuple[str | None, str]:
    """``(letter, method)``: the TIGER-Lab MMLU-Pro answer cascade on :func:`normalize_reply` of the reply, per
    ``research/elastic_loop/NEON-mmlu-pro-scoring.md`` Section 2 (cap5). Stage 1 ``answer_is``: the FIRST
    "answer is (X)"; stage 2 ``answer_colon``: the LAST "answer: X"; stage 3: the reply is a lone label ``X`` /
    ``(X)`` / ``X.`` (``lone_letter``), else the LAST standalone capital ``A``-``J`` (``last_letter``). Every stage
    reads upper-case letters followed by no letter or digit, so "The answer is Acceleration" is no ``A``. A letter
    beyond the item's ``n_options`` is ``(None, "out_of_range")``; no letter is ``(None, "unparsed")`` (never
    TIGER-Lab's random guess). Like upstream, negations and corrections are not read ("the answer is not A" is no
    stage-1 match, "the answer is A. No: the answer is B" is ``A``), and the prose fallback may take a pronoun "I" or
    an article "A": :func:`extract_choice_strict` and the summaries' method rates bound that."""
    norm = normalize_reply(text)
    letter, method = None, "unparsed"
    if m := _ANSWER_IS.search(norm):
        letter, method = m.group(1), "answer_is"
    elif m := _ANSWER_COLON.search(norm):
        letter, method = m.group(1), "answer_colon"
    elif m := _LONE_LETTER.match(norm):
        letter, method = m.group(1), "lone_letter"
    elif found := _STANDALONE.findall(norm):
        letter, method = found[-1], "last_letter"
    if letter is not None and LETTERS.index(letter) >= n_options:
        return None, "out_of_range"
    return letter, method


def extract_choice_strict(text: str, n_options: int = len(LETTERS)) -> str | None:
    """The Strict-Explicit letter (NEON-mmlu-pro-scoring.md Section 4): :func:`extract_choice`'s letter when an
    explicit stage found it (``EXPLICIT_METHODS``), else ``None`` (a ``last_letter`` prose fallback counts as no
    answer)."""
    letter, method = extract_choice(text, n_options)
    return letter if method in EXPLICIT_METHODS else None


def grade_mmlu_pro(text: str, item: dict) -> dict:
    n_options = len(item.get("options") or LETTERS)
    letter, method = extract_choice(text, n_options)
    strict = extract_choice_strict(text, n_options)
    return {
        "parse_ok": letter is not None,
        "correct": letter is not None and letter == item["answer"],
        "pred": letter or "",
        "method": method,
        "strict_pred": strict or "",
        "strict_correct": strict is not None and strict == item["answer"],
    }


# =====================================================================================================================
# BFCL v3 simple / multiple: native tool calls, Gorilla's AST checker

PYTHON_TYPE_MAPPING = {
    "string": str,
    "integer": int,
    "float": float,
    "boolean": bool,
    "array": list,
    "tuple": list,
    "dict": dict,
    "any": str,
}
PYTHON_NESTED_TYPE_CHECK_LIST = ("array", "tuple")


TOOL_CALL_FORMATS = ("json",)  # verified: what the chat template renders for an assistant ``tool_calls`` entry
TOOL_CALL_KEYS = {"name", "args", "arguments"}


def parse_tool_calls(segments: list[dict]) -> tuple[list[dict], list[str]]:
    """``(calls, errors)``: ``segments`` are the generation's tool-call messages in order, each
    ``{"header": NAME as written after <|message_model|>, "format": "json" | "text", "body": the text after the
    invoke token, "closed": its <|end_message|> was generated}``; ``calls`` are BFCL's ``[{name: {param: value}}]``.
    The template's body is ``{"name": NAME, "args": {...}}`` (``"arguments"`` is read the same way). A call is an
    error when it is unclosed, its format is not one of ``TOOL_CALL_FORMATS``, its body is not a JSON object or has
    keys besides ``TOOL_CALL_KEYS`` (top-level arguments are never dropped silently), its name is missing or disagrees
    with the header, or its arguments are not an object (a JSON string holding an object is decoded).

    TODO(bfcl-format): only the template's JSON rendering is confirmed. Inkling 2's ``<|content_invoke_tool_text|>``
    encoding is undocumented and unverified on GPU output, so such a call is an ``unknown format`` error (flagged by
    :func:`grade_bfcl`), not parsed: inspect generated segments before extending this."""
    calls, errors = [], []
    for i, s in enumerate(segments):
        if not s.get("closed"):
            errors.append(f"call {i}: unclosed")
            continue
        if s.get("format") not in TOOL_CALL_FORMATS:
            errors.append(f"call {i}: unknown format {s.get('format')!r}")
            continue
        try:
            body = json.loads(s.get("body") or "")
        except json.JSONDecodeError:
            errors.append(f"call {i}: body is not JSON")
            continue
        if not isinstance(body, dict):
            errors.append(f"call {i}: body is not an object")
            continue
        extra = sorted(set(body) - TOOL_CALL_KEYS)
        if extra or {"args", "arguments"} <= set(body):
            errors.append(f"call {i}: body keys {sorted(body)} are not name + args")
            continue
        header = (s.get("header") or "").strip()
        name = body.get("name", header or None)
        if not isinstance(name, str) or not name:
            errors.append(f"call {i}: no function name")
            continue
        if header and header != name:
            errors.append(f"call {i}: header {header!r} != body name {name!r}")
            continue
        args = body.get("args", body.get("arguments", {}))
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                errors.append(f"call {i}: arguments string is not JSON")
                continue
        if args is None:
            args = {}
        if not isinstance(args, dict):
            errors.append(f"call {i}: arguments are not an object")
            continue
        calls.append({name: args})
    return calls, errors


def _fail(error: str, error_type: str) -> dict:
    return {"valid": False, "error": [error], "error_type": error_type}


def standardize_string(s: str) -> str:
    """BFCL: drop spaces and ``,./-_*^``, lower-case, single quotes to double."""
    return re.sub(r"[ \,\.\/\-\_\*\^]", "", s).lower().replace("'", '"')


def get_possible_answer_type(possible_answer: list):
    for answer in possible_answer:
        if answer != "":  # "" marks an optional parameter
            return type(answer)
    return None


def type_checker(param, value, possible_answer, expected_type_description, expected_type_converted, nested_type):
    """BFCL ``type_checker`` (one level of nesting). A value of the possible answers' type where the schema says
    otherwise is a variable reference (``is_variable``), whose value is not compared further."""
    result = {"valid": True, "error": [], "is_variable": False, "error_type": "type_error:simple"}
    is_variable = False
    possible_answer_type = get_possible_answer_type(possible_answer)
    if possible_answer_type is not None and possible_answer_type != expected_type_converted:
        is_variable = True
    if type(value) is expected_type_converted:
        if nested_type is None:
            result["is_variable"] = is_variable
            return result
        for possible_answer_item in possible_answer:
            flag = True
            if type(possible_answer_item) is list:
                for value_item in value:
                    checked = type_checker(
                        param, value_item, possible_answer_item, str(nested_type), nested_type, None
                    )
                    if not checked["valid"]:
                        flag = False
                        break
            if flag:
                return {"valid": True, "error": [], "is_variable": is_variable}
        result["valid"] = False
        result["error"] = [f"Nested type checking failed for parameter {param!r}. Parameter value: {value!r}."]
        result["error_type"] = "type_error:nested"
    if possible_answer_type is not None and type(value) is possible_answer_type:
        result["is_variable"] = True
        return result
    result["valid"] = False
    result["error"].append(
        f"Incorrect type for parameter {param!r}. Expected type {expected_type_description}, got "
        f"{type(value).__name__}. Parameter value: {value!r}."
    )
    result["error_type"] = "type_error:simple"
    return result


def string_checker(param, model_output: str, possible_answer: list) -> dict:
    allowed = [standardize_string(a) for a in possible_answer if type(a) is str]
    if standardize_string(model_output) not in allowed:
        return _fail(f"Invalid value for parameter {param!r}: {model_output!r}.", "value_error:string")
    return {"valid": True, "error": []}


def list_checker(param, model_output: list, possible_answer: list) -> dict:
    out = [standardize_string(x) if type(x) is str else x for x in model_output]
    allowed = [[standardize_string(x) if type(x) is str else x for x in a] for a in possible_answer]
    if out not in allowed:
        return _fail(f"Invalid value for parameter {param!r}: {model_output!r}.", "value_error:list/tuple")
    return {"valid": True, "error": []}


def dict_checker(param, model_output: dict, possible_answers: list) -> dict:
    """BFCL ``dict_checker``: flat dicts; one possible answer must take every key the model gave (value among its
    allowed values) and every key of the answer without ``""`` among its values must be given."""
    result = {"valid": False, "error": [], "error_type": "dict_checker:unclear"}
    for possible_answer in possible_answers:
        if possible_answer == "":
            continue
        result = {"valid": False, "error": [], "error_type": "dict_checker:unclear"}
        flag = True
        for key, value in model_output.items():
            if key not in possible_answer:
                result["error"].append(f"Unexpected dict key parameter: {key!r}.")
                result["error_type"] = "value_error:dict_key"
                flag = False
                break
            value_std = standardize_string(value) if type(value) is str else value
            allowed = [standardize_string(a) if type(a) is str else a for a in possible_answer[key]]
            if value_std not in allowed:
                result["error"].append(f"Invalid value for dict key {key!r}: {value!r}.")
                result["error_type"] = "value_error:dict_value"
                flag = False
                break
        for key, value in possible_answer.items():
            if key not in model_output and "" not in value:
                result["error"].append(f"Missing dict key parameter: {key!r}.")
                result["error_type"] = "value_error:dict_key"
                flag = False
                break
        if flag:
            return {"valid": True, "error": []}
    return result


def list_dict_checker(param, model_output: list, possible_answers: list) -> dict:
    result = {"valid": False, "error": [], "error_type": "list_dict_checker:unclear"}
    for answer in possible_answers:
        flag = True
        if len(model_output) != len(answer):
            result = _fail("Wrong number of dictionaries in the list.", "value_error:list_dict_count")
            continue
        for k, d in enumerate(model_output):
            result = dict_checker(param, d, [answer[k]])
            if not result["valid"]:
                flag = False
                break
        if flag:
            return {"valid": True, "error": []}
    return result


def simple_function_checker(func_description: dict, model_output: dict, possible_answer: dict) -> dict:
    """BFCL ``simple_function_checker`` for Python: one model call ``{name: args}`` against one possible answer
    ``{name: {param: [allowed values]}}``."""
    possible_answer = list(possible_answer.values())[0]
    func_name = func_description["name"]
    params = func_description.get("parameters") or {}
    param_details = params.get("properties") or {}
    required_params = params.get("required") or []
    result = {"valid": True, "error": [], "error_type": "simple_function_checker:unclear"}
    if func_name not in model_output:
        return _fail(
            f"Function name {func_name!r} not found in model output.", "simple_function_checker:wrong_func_name"
        )
    model_params = model_output[func_name]
    for param in required_params:
        if param not in model_params:
            return _fail(f"Missing required parameter: {param!r}.", "simple_function_checker:missing_required")
    for param, value in model_params.items():
        if param not in param_details or param not in possible_answer:
            return _fail(f"Unexpected parameter: {param!r}.", "simple_function_checker:unexpected_param")
        details = param_details[param]
        expected_desc = details.get("type")
        if expected_desc not in PYTHON_TYPE_MAPPING:
            return _fail(f"Unsupported schema type {expected_desc!r} for {param!r}.", "simple_function_checker:schema")
        expected = PYTHON_TYPE_MAPPING[expected_desc]
        nested = None
        if expected_desc in PYTHON_NESTED_TYPE_CHECK_LIST:
            nested = PYTHON_TYPE_MAPPING.get((details.get("items") or {}).get("type"))
        if expected_desc == "tuple" and type(value) is tuple:
            value = list(value)
        if expected_desc == "float" and type(value) is int:  # Python's int -> float promotion
            value = float(value)
        checked = type_checker(param, value, possible_answer[param], expected_desc, expected, nested)
        if not checked["valid"]:
            return checked
        if not checked["is_variable"]:
            if expected is dict:
                result = dict_checker(param, value, possible_answer[param])
            elif expected is list and nested is dict:
                result = list_dict_checker(param, value, possible_answer[param])
            elif expected is str:
                result = string_checker(param, value, possible_answer[param])
            elif expected is list:
                result = list_checker(param, value, possible_answer[param])
            else:
                result = None
            if result is not None:
                if not result["valid"]:
                    return result
                continue
        if value not in possible_answer[param]:
            return _fail(f"Invalid value for parameter {param!r}: {value!r}.", "value_error:others")
        result = {"valid": True, "error": [], "error_type": "simple_function_checker:unclear"}
    for param in possible_answer:
        if param not in model_params and "" not in possible_answer[param]:
            return _fail(
                f"Optional parameter {param!r} not provided and not marked as optional.",
                "simple_function_checker:missing_optional",
            )
    return result


def ast_check(func_descriptions: list[dict], calls: list[dict], possible_answer: list[dict], category: str) -> dict:
    """BFCL ``ast_checker`` for the ``simple`` and ``multiple`` categories (Python)."""
    if len(calls) != len(possible_answer):
        return _fail("Wrong number of functions.", f"{category}_function_checker:wrong_count")
    if category == "simple":
        return simple_function_checker(func_descriptions[0], calls[0], possible_answer[0])
    if category == "multiple":
        expected = next(iter(possible_answer[0]))
        desc = next((f for f in func_descriptions if f.get("name") == expected), None)
        if desc is None:
            return _fail(f"No function description named {expected!r}.", "multiple_function_checker:schema")
        return simple_function_checker(desc, calls[0], possible_answer[0])
    raise ValueError(f"unsupported BFCL category {category!r}")


def grade_bfcl(item: dict, segments: list[dict] | None) -> dict:
    """``correct``: the reply's tool calls pass :func:`ast_check`. ``parse_ok``: at least one call and every call
    parsed. A call in an encoding outside ``TOOL_CALL_FORMATS`` is flagged: method ``tool_call_unknown_format`` and
    its formats in ``tool_call_unknown_format`` (empty otherwise), which the eval summary counts. ``segments`` are
    the tool-call messages ``inkling2_elastic_eval.tool_call_segments`` cuts from the generated tokens (``None`` or
    empty: the model answered in text)."""
    category = item["domain"].removeprefix("bfcl_")
    segments = segments or []
    calls, errors = parse_tool_calls(segments)
    unknown = sorted({str(s.get("format")) for s in segments if s.get("format") not in TOOL_CALL_FORMATS})
    out: dict[str, Any] = {"tool_calls": calls, "tool_call_errors": errors, "tool_call_unknown_format": unknown}
    if not segments:
        return {"parse_ok": False, "correct": False, "pred": "", "method": "no_tool_call", **out}
    pred = json.dumps(calls, ensure_ascii=False, sort_keys=True)[:200]
    if unknown:  # a call in an unverified encoding: a flagged parse failure, never guessed at
        return {"parse_ok": False, "correct": False, "pred": pred, "method": "tool_call_unknown_format", **out}
    if errors:
        return {"parse_ok": False, "correct": False, "pred": pred, "method": "tool_call_unparsed", **out}
    checked = ast_check(item["function"], calls, item["possible_answer"], category)
    return {
        "parse_ok": True,
        "correct": bool(checked["valid"]),
        "pred": pred,
        "method": "bfcl_ast" if checked["valid"] else checked.get("error_type", "bfcl_ast"),
        "bfcl_error": checked.get("error", []),
        **out,
    }
