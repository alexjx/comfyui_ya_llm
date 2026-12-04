import json


def _number(value, maximum, label):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not 0 <= value <= maximum
    ):
        raise ValueError(f"{label} must be a finite number between 0 and {maximum}.")
    return float(value)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate criterion label: {key}")
        result[key] = value
    return result


def decision_question(state, prompt, mode, criteria, cutoff):
    if not state.strip() or not prompt.strip():
        raise ValueError("State and prompt must not be empty.")
    if mode not in ("choice", "noul", "score"):
        raise ValueError("Decision type must be choice, noul, or score.")

    question = {"type": mode, "instructions": prompt}
    maximum = 1
    if mode != "noul":
        try:
            parsed = json.loads(criteria, object_pairs_hook=_unique_object)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Criteria must be valid JSON: {exc.msg}") from exc
        if mode == "choice":
            if (
                not isinstance(parsed, dict)
                or not 2 <= len(parsed) <= 26
                or any(
                    not key.strip()
                    or (value is not None and not isinstance(value, str))
                    for key, value in parsed.items()
                )
            ):
                raise ValueError(
                    "Choice criteria must be a JSON object with 2–26 nonempty "
                    "labels and string or null descriptions."
                )
        else:
            if (
                not isinstance(parsed, list)
                or not 2 <= len(parsed) <= 10
                or any(not isinstance(v, str) or not v.strip() for v in parsed)
            ):
                raise ValueError(
                    "Score criteria must be a JSON array of 2–10 nonempty strings."
                )
            maximum = len(parsed) - 1
        question["criteria"] = parsed

    return question, _number(cutoff, maximum, "Cutoff")


def decision_values(answer, question, cutoff):
    mode = question["type"]
    if not isinstance(answer, dict) or answer.get("type") != mode:
        raise ValueError("Decision server returned a missing or mismatched answer.")

    choice, index = "", -1
    maximum = 1
    if mode in ("choice", "score"):
        criteria = question["criteria"]
        probabilities = answer.get("probabilities")
        expected_keys = (
            set(criteria)
            if mode == "choice"
            else {str(i) for i in range(len(criteria))}
        )
        if not isinstance(probabilities, dict) or set(probabilities) != expected_keys:
            raise ValueError(
                "Decision server returned probabilities for unexpected criteria."
            )
        for probability in probabilities.values():
            _number(probability, 1, "Probability")
        _number(answer.get("confidence"), 1, "Confidence")
        if mode == "choice":
            choice = answer.get("choice")
            if not isinstance(choice, str) or choice not in criteria:
                raise ValueError(
                    "Decision server returned a choice outside the supplied criteria."
                )
            index = list(criteria).index(choice)
            value = probabilities[choice]
        else:
            value = answer.get("score")
            maximum = len(criteria) - 1
    else:
        value = answer.get("noul")

    value = _number(value, maximum, "Decision value")
    return choice, index, value, value >= cutoff
