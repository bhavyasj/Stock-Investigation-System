"""Answer scoring shared by notebooks 05 and 06."""

import re
import numpy as np

from reasoning import numbers_in, number_supported


def output_text(res):
    parts = ([res["answer"]] + [f["text"] for f in res["supported_facts"]] + [i["text"] for i in res["inferences"]]
             + [c["type"] + " " + c["explanation"] for c in res["conflicting_evidence"]] + res["missing_information"])
    return " ".join(parts)


def key_fact_found(kf, text, nums):
    low = text.lower()
    if isinstance(kf, (int, float)):
        return number_supported(abs(float(kf)), [abs(n) for n in nums], tolerance=0.012)
    kf = str(kf)
    if kf in ("yes", "no"):
        negated = re.search(r"not (?:marked as )?(?:made )?under|do(?:es)? not indicate|no rule 10b5-1|without a (?:rule )?10b5-1", low)
        plan = "10b5-1" in low
        return (plan and not negated) if kf == "yes" else bool(negated)
    if kf.endswith("the range"):
        return kf.split()[0] in low
    return kf.lower() in low


def score(q, res):
    """Returns (key-fact recall, correct?)."""
    text = output_text(res)
    nums = numbers_in(text)
    found = [key_fact_found(kf, text, nums) for kf in q["key_facts"]]
    recall = float(np.mean(found)) if found else None
    if q["expected_behaviour"] == "abstain":
        correct = res["status"] == "abstain" or bool(res["missing_information"])
    elif q["expected_behaviour"] == "partial":
        correct = bool(res["missing_information"]) and (recall or 0) >= 0.5
    else:
        correct = recall is not None and recall >= 0.99
    return recall, correct
