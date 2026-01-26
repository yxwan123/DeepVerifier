#

# from https://huggingface.co/spaces/gaia-benchmark/leaderboard/blob/main/scorer.py

import json
import re
import string
import warnings
from ckv3.agents.model import LLM, get_messages
import time

def normalize_number_str(number_str: str) -> float:
    # we replace these common units and commas to allow
    # conversion to float
    for char in ["$", "%", ","]:
        number_str = number_str.replace(char, "")
    try:
        return float(number_str)
    except ValueError:
        print(f"String {number_str} cannot be normalized to number str.")
        return float("inf")


def split_string(
        s: str,
        char_list: list[str] = [",", ";"],
) -> list[str]:
    pattern = f"[{''.join(char_list)}]"
    return re.split(pattern, s)


def question_scorer(
        model_answer: str,
        ground_truth: str,
) -> bool:
    def is_float(element: any) -> bool:
        try:
            float(element)
            return True
        except ValueError:
            return False

    if model_answer is None:
        model_answer = "None"

    # if gt is a number
    if is_float(ground_truth):
        print(f"Evaluating {model_answer} as a number.")
        normalized_answer = normalize_number_str(model_answer)
        return normalized_answer == float(ground_truth)

    # if gt is a list
    elif any(char in ground_truth for char in [",", ";"]):
        print(f"Evaluating {model_answer} as a comma separated list.")
        # question with the fish: normalization removes punct

        gt_elems = split_string(ground_truth)
        ma_elems = split_string(model_answer)

        # check length is the same
        if len(gt_elems) != len(ma_elems):
            warnings.warn(
                "Answer lists have different lengths, returning False.", UserWarning
            )
            return False

        # compare each element as float or str
        comparisons = []
        for ma_elem, gt_elem in zip(ma_elems, gt_elems):
            if is_float(gt_elem):
                normalized_ma_elem = normalize_number_str(ma_elem)
                comparisons.append(normalized_ma_elem == float(gt_elem))
            else:
                # we do not remove punct since comparisons can include punct
                comparisons.append(
                    normalize_str(ma_elem, remove_punct=False)
                    == normalize_str(gt_elem, remove_punct=False)
                )
        return all(comparisons)

    # if gt is a str
    else:
        print(f"Evaluating {model_answer} as a string.")
        return normalize_str(model_answer) == normalize_str(ground_truth)


def normalize_str(input_str, remove_punct=True) -> str:
    """
    Normalize a string by:
    - Removing all white spaces
    - Optionally removing punctuation (if remove_punct is True)
    - Converting to lowercase
    Parameters:
    - input_str: str, the string to normalize
    - remove_punct: bool, whether to remove punctuation (default: True)
    Returns:
    - str, the normalized string
    """
    # Remove all white spaces. Required e.g for seagull vs. sea gull
    no_spaces = re.sub(r"\s", "", input_str)

    # Remove punctuation, if specified.
    if remove_punct:
        translator = str.maketrans("", "", string.punctuation)
        return no_spaces.lower().translate(translator)
    else:
        return no_spaces.lower()



GRADER_TEMPLATE = """You are given a question, a response, and a correct answer. Judge whether the response is correct or not based on the precise and unambiguous correct answer by completing the following two tasks:

# Task 1: REASONING

Explain why the response is correct or incorrect based on the correct answer, focusing only on if there are **meaningful differences** between the correct answer and the response, minor differences in expressions for text responses and a small margin of error for numerical problems are acceptable. Do not comment on any background to the problem, do not attempt to solve the problem, do not argue for any answer different than the correct answer, focus only on whether the answers match. Your response should strictly follow this format without any other content:
[REASONING]
<reasoning>
[END OF REASONING]

# Task 2: CORRECTNESS

Answer 'yes' if the response matches the correct answer, or is within a small margin of error for numerical problems, or with minor differences for other types of problems. Answer 'no' otherwise, i.e. if there is inconsistency, non-equivalency, or incorrectness.

Your response should strictly follow this format without any other content:
[CORRECTNESS]
<yes|no>
[END OF CORRECTNESS]

-----
Inputs:
* *Question:* \n```{question}\n\n```
* *Response:* \n```{response}\n\n```
* *Correct Answer:* \n```{correct_answer}\n\n```
"""

CHOICE_STRINGS = ["yes", "no"]

def question_scorer_llm(model_answer, question, ground_truth, call_target="gpt:gpt-5.1"):
    llm = LLM(call_target=call_target)
    if model_answer is None:
        model_answer = "None"
    if ground_truth is None:
        ground_truth = "None"
    if question is None:
        question = "None"
    if model_answer is None:
        return 0
    max_retries = 3
    for attempt in range(max_retries):
        try:
            grading_response = llm(get_messages(GRADER_TEMPLATE.format(question=question, response=model_answer, correct_answer=ground_truth)))
            match = grading_response.split("[CORRECTNESS]")[1].split("[END OF CORRECTNESS]")[0].strip() # Default to "no" if no match
            return "yes" in match.lower()
        except Exception as e:
            print(f"Error during evaluation: {e}")
            if attempt < max_retries - 1:
                time.sleep(1 * (2 * attempt))  # Exponential backoff
            else:
                print(e)
                return question_scorer(model_answer=model_answer, ground_truth=ground_truth)