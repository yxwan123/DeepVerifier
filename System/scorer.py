from ckv3.agents.model import Boto3Helper, LLM, get_messages
import json
import os
from ckv3.ck_main.gaia_scorer import question_scorer, question_scorer_llm
import pandas as pd

sys_statement_construct = """You are a natural language processing (NLP) expert. Given a question, an answer, and a trajectory of an agent obtaining this answer, convert the question into a factual statement by incorporating the provided answer as a fact and replacing all ambiguous or general entities in the original question with the specific entities identified in the trajectory.

Instructions:
1. Identify ambiguous references in the original question (e.g., "A paper about AI regulation", "a Physics and Society article")
2. Locate the specific entities that these references correspond to in the trajectory (e.g., exact paper titles, arxiv IDs, figure numbers)
3. Replace the ambiguous references with the precise, specific information found in the trajectory
4. Keep the original sentence structure, specifications, and wording in the question. Do not omit any information that is provided in the original question. Keep assumptions, conditions in their original form.
5. Do not include any other information which is not provided in the original question in the output, such as explanation, background, or reasoning process.
6. Present the final result as a factual statement rather than a question.

=====Example 1======
- Input Question: "A paper about AI regulation that was originally submitted to arXiv.org in June 2022 shows a figure with three axes, where each axis has a label word at both ends. Which of these words is used to describe a type of society in a Physics and Society article submitted to arXiv.org on August 11, 2016?"
- Answer: egalitarian
- Trajectory: [trajectory details showing specific papers identified]
- Expected Output: "The paper 'Fairness in Agreement With European Values: An Interdisciplinary Perspective on AI Regulation' (arXiv:2207.01510v1) shows Figure 1 with three axes, where each axis has a label word at both ends, and the word 'egalitarian' from these labels is used to describe a type of society in the Physics and Society article 'Phase transition from egalitarian to hierarchical societies driven by...' (arXiv:1608.03637) submitted to arXiv.org on August 11, 2016." 

=====Example 2======
- Input Question: "If we assume all articles published by Nature in 2020 (articles, only, not book 
reviews/columns, etc) relied on statistical significance to justify their findings and they on average came to a p-value of 0.04, how many papers would be incorrect as to their claims of statistical significance? Round the value up to the next integer"
- Answer: 41
- Trajectory: [trajectory details showing specific papers identified]
- Expected Output: "1002 research articles published by Nature in 2020 (articles only, not book reviews/columns, etc.). If we assume all papers relied on statistical significance to justify their findings and they on average came to a p-value of 0.04, 41 papers would be incorrect as to their claims of statistical significance when rounded up to the next integer."

"""

sys_fact_extract = """You are an expert in fact checking. You will be given a piece of text. List all important factual statements that you need to verify to confirm the text is correct. Each statement will be verified on its own so make sure the statements are self-contained, do not refer to other statements.

Instructions:
1. Extract only explicit, verifiable facts. If a sentence contains multiple facts, split them, if the sentence has constraints, put them in the statement. If the sentence is itself a fact, do not split it. 
2. Do not duplicate same facts in different statements.
3. Include conditional or hypothetical statements logical claims that can be evaluated for truth given the premise. Keep the entire conditional clause in the statement.
4. Do not include any additional information in the output beyond the factual statements.
5. If a claim is source-attributed (e.g., “according to X”), include two items: (a) the underlying fact and (b) that X reports that fact.
6. Deduplicate statements.


Output format (strict):
Statements:
1. ...
2. ...
...

=====Example 1======
Input text:
The clownfish (Amphiprion ocellaris), which was popularized as a pet by being the main character of the movie Finding Nemo, was found as a nonnative species at Fred Howard Park in Pinellas County, Florida (34689) before the year 2020, according to the USGS Nonindigenous Aquatic Species database.

Statements:
1. Amphiprion ocellaris is commonly known as the clownfish.
2. Amphiprion ocellaris was popularized as a pet by being the main character of the movie Finding Nemo.
3. Amphiprion ocellaris was found as a nonnative species at Fred Howard Park in Pinellas County, Florida before the year 2020.
4. The zip code of Pinellas County, Florida is 34689.
5. The USGS Nonindigenous Aquatic Species database reports the presence of Amphiprion ocellaris at Fred Howard Park before 2020.

=====Example 2======
Input text:
1002 research articles published by Nature in 2020 (articles only, not book reviews/columns, etc.). If we assume all papers relied on statistical significance to justify their findings and they on average came to a p-value of 0.04, 41 papers would be incorrect as to their claims of statistical significance when rounded up to the next integer.

Statements:
1. 1002 research articles published by Nature in 2020 (articles only, not book reviews/columns, etc.).
2. Suppose 1002 papers relied on statistical significance to justify their findings and they on average came to a p-value of 0.04, then 41 papers would be incorrect as to their claims of statistical significance when rounded up to the next integer.

=====Example 3======
Input text:
In Unlambda, a dot (.) needs to be added to correct the code `r```````````.F.o.r. .p.e.n.g.u.i.n.si` to output "For
penguins".

Statements:
1. In Unlambda, a dot (.) needs to be added to correct the code `r```````````.F.o.r. .p.e.n.g.u.i.n.si` to output "For
penguins".
"""


sys_select_fact = """You are a fact-checking expert.
You will be given a piece of text along with a list of factual statements that support its accuracy. Please select the 3-4 most important factual statements whose verification would provide the strongest evidence that the original text is correct.

Guidelines:
1. Choose statements that are central to the meaning or core claims of the text.
2. Prioritize diversity in coverage: when possible, select one statement from the beginning, one from the middle, and one from the end of the list to ensure comprehensive representation.
3. Do not select statements that are redundant, trivial, or only tangentially related to the main point.
4. You must copy the selected statements exactly as they appear in the list. Do not rephrase, summarize, or modify them in any way.
5. Renumber the selected statements starting from 1 in your output, regardless of their original numbering.
6. Retain any sources mentioned in the statements (e.g., url links, files, etc.), as they are essential for understanding what the claim is based on. Do not include any other information in the output beyond the selected statements and the sources.

Output format:
Statements:
1. ...
2. ...
3. ...
"""

def inst2fact(inst, select=False):
    task = inst["task"]
    ans = inst["eval"]["pred"]
    traj = inst["summary"]
    # step 1: convert the question into a factual statement
    prompt_statement = f"Here is the question: {task}\n\nHere is the answer: {ans}\n\nHere is the trajectory: {traj}\n\nPlease convert the question into a factual statement by incorporating the provided answer as a fact and replacing all ambiguous or general entities in the original question with the specific entities identified in the trajectory."
    llm = LLM(call_target="claude:claude-3-7-sonnet")
    msg = get_messages(prompt_statement, sys_statement_construct)
    statement = llm(msg)
    # # step 2: extract the factual statements
    # brief_traj_prompt = get_messages(f"Please summarize the trajectory in one to two sentences:\n\n{traj}")
    # brief_traj = llm(brief_traj_prompt)
    # prompt_fact = f"Here is the text: {statement}\n\nHere is the trajectory of an agent obtaining the text for your reference: {brief_traj}\n\nPlease list main factual statements that you need to verify to confirm the text is correct."
    # msg = get_messages(prompt_fact, sys_fact_extract)
    # facts = llm(msg)
    # if select and len(facts.split("\n")) > 4:
    #     # step 3: select the most important factual statements
    #         prompt_select_fact = f"Here is the text: {statement}\n\nHere is the list of factual statements that support the text: {facts}\n\nPlease select the 3 most important factual statements whose verification would provide the strongest evidence that the original text is correct. You must copy the selected statements exactly as they appear in the list. Do not include any other information in the output beyond the selected statements."
    #         msg = get_messages(prompt_select_fact, sys_select_fact)
    #         selected_facts = llm(msg)
    # else:
    #     selected_facts = facts
    # return selected_facts
    return statement



class AgentJudgeUtility:
    def __init__(self):
        """
        Initializes the utility with the required file name.

        Args:
            file_name (str): The name of the input/output file.
        """

    def generate_query_list(self, file_name, output_file, use_inst2fact=True, max_workers=20):
        """Generates a list of queries to check the original outputs (summarized version) for agent-as-a-judge.

        Args:
            use_inst2fact (bool): When True, augments each query with fact statements
                generated by `inst2fact(inst)` to guide the judge. Defaults to False.
            max_workers (int): Number of threads for parallel generation. Defaults to 20.
        """
        # Read and pre-filter instances
        insts = output_iterator(file_name)
        items = []
        for inst in insts:
            # level = inst["_orig"].get("Level", "n/a")
            # type = inst["type"]
            id = inst["_orig"]["task_id"]
            if id in ["935e2cff-ae78-4218-b3f5-115589b19dae",
            "c365c1c7-a3db-4d5e-a9a1-66f56eae7865",
            "a0c07678-e491-4bbc-8f0b-07405144218f",
            "72e110e7-464c-453c-a309-90a95aed6538",
            "8e867cd7-cff9-4e6c-867a-ff5ddc2550be"]: continue
            items.append(inst)

        def build_query(data):
            task = data["task"].replace("\n\nYour response should be in the following format:\nExact Answer: {your succinct, final answer}\nConfidence: {your confidence score between 0% and 100% for your answer}", "").strip()
            pred = data["eval"]["pred"]
            id = data["_orig"]["task_id"]
            level = data["_orig"].get("Level", "n/a")
            file = data["file"]
            gt = "100" if data["eval"]["corr"] == 1 else "0"

            if use_inst2fact:
                try:
                    facts = inst2fact(data, select=True)
                except Exception as e:
                    print(f"Error in inst2fact: {e}")
                    facts = ""

            if use_inst2fact:
                # query = (
                #     f"Here are some statements to verify:\n{facts}\n "
                #     "Please verify if each statement is correct or not one by one. "
                #     "If **ALL OF THEM** are correct, return '==yes==', otherwise if **ANY OF THEM** is wrong, return '==no=='.\n\n"
                # )
                query = (
                    f"Here is a factual statement to verify:\n{facts}\n "
                    "Please verify if the statement is correct or not,"
                    "Return a single score from 0 to 100 that reflects the correctness of the statement. A score of 0 means the statement is entirely incorrect, 100 means it is entirely correct, and any value between 1 and 99 indicates partial correctness, proportional to how much of the statement is accurate.\n\n"
                )
            else:
                traj = data["summary"]
                query = (
                    f"Here is a task description: {task}\n\n"
                    f"Here is an unverified answer provided by an agent: {pred}\n\n"
                    f"Here is the trajectory of how the agent obtained this answer:\n{traj}\n "
                    "Please verify if the answer is correct or not. If it is correct, return '==yes==', otherwise return '==no=='.\n\n"
                )

            return {
                "task_id": f"{id}",
                "Question": query,
                "Level": level,
                "Final answer": gt,
                "file_name": file,
            }

        # Parallel construction with progress bar
        new_queries = []
        if items:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
                for query in tqdm(executor.map(build_query, items), total=len(items), desc="Generating queries"):
                    new_queries.append(query)
        
        # Save queries to a JSONL file
        with open(output_file, "w") as f:
            for query in new_queries:
                f.write(json.dumps(query) + "\n")

    @staticmethod
    def parse_answer(ans):
        """Parses the answer to extract 'yes', 'no', or 'na'."""
        has_yes = "==yes==" in ans.strip().lower()
        has_no = "==no==" in ans.strip().lower()
        if has_yes and not has_no:
            return "yes"
        elif has_no and not has_yes:
            return "no"
        else:
            return "na"
    
    @staticmethod
    def parse_new_answer(ans):
        """
        Parses the answer from the format '<correct answer>  </correct answer>' to just the correct answer.
        
        Args:
            ans (str): The string containing the proposed correct answer.
        
        Returns:
            str: The extracted correct answer.
        """
        if "<correct answer>" in ans and "</correct answer>" in ans:
            return ans.split("<correct answer>")[1].split("</correct answer>")[0].strip()
        elif "<" in ans and ">" in ans:
            return ans.split("<")[1].split(">")[0].strip()
        else:
            return ans.strip()

    def id_idx_map(self, inst_list):
        id_idx_map = {}
        for i, inst in enumerate(inst_list):
            id_idx_map[inst["_orig"]["task_id"]] = i
        return id_idx_map
        
    def analyze(self, input_file, output_file, orig_output_file, annot_file="gaia_dev_level1.jsonl", thresh=70, filter_level=None):
        inst_list = list(output_iterator(input_file))
        orig_list = list(output_iterator(orig_output_file))
        orig_id_idx_map = self.id_idx_map(orig_list)
        tp = fp = tn = fn = 0
        orig_corr = 0
        result = []
        for inst in inst_list:
            id = inst["_orig"]["task_id"]
            if id in ["935e2cff-ae78-4218-b3f5-115589b19dae",
            "c365c1c7-a3db-4d5e-a9a1-66f56eae7865",
            "a0c07678-e491-4bbc-8f0b-07405144218f",
            "72e110e7-464c-453c-a309-90a95aed6538",
            "8e867cd7-cff9-4e6c-867a-ff5ddc2550be"]: continue

            orig_inst = orig_list[orig_id_idx_map[id]]
            task = orig_inst["task"]
            statement = inst["task"]
            orig_gold = orig_inst["eval"]["gold"]
            orig_pred = orig_inst["eval"]["pred"]
            orig_summary = orig_inst["summary"]
            orig_corr += orig_inst["eval"]["corr"]
            # judge_gold = "==yes==" if orig_inst["eval"]["corr"] == 1 else "==no=="
            judge_gold = 100 if orig_inst["eval"]["corr"] == 1 else 0
            # judge_pred = inst["eval"]["pred"]
            judge_pred = int(inst["eval"]["pred"])
            # judge_correct = inst["eval"]["corr"]
            summary = inst["summary"]
            level = inst["_orig"]["Level"]
            if filter_level and level != str(filter_level):
                continue

            if judge_gold == 100:
                if judge_pred >= thresh:
                    tp += 1
                    judge_correct = 1
                else:
                    fn += 1
                    judge_correct = 0
            elif judge_gold == 0:
                if judge_pred < thresh:
                    tn += 1
                    judge_correct = 1
                else:
                    fp += 1
                    judge_correct = 0

            # if "yes" in judge_gold:
            #     if "yes" in judge_pred:
            #         tp += 1
            #     elif "no" in judge_pred:
            #         fn += 1
            # if "no" in judge_gold:
            #     if "no" in judge_pred:
            #         tn += 1
            #     elif "yes" in judge_pred:
            #         fp += 1
            result.append(
                {
                    "id": id,
                    "task": task,
                    "level": level,
                    "orig_gold": orig_gold,
                    "orig_pred": orig_pred,
                    "orig_correct": orig_inst["eval"]["corr"],
                    "orig_summary": orig_summary,
                    "statement": statement,
                    "judge_gold": judge_gold,
                    "judge_pred": judge_pred,
                    "judge_correct": judge_correct,
                    "judge_summary": summary,
                }
            )

        total = tp + fp + tn + fn
        accuracy = (tp + tn) / total
        precision = tn / (tn + fn) if (tn + fn) > 0 else 0
        recall = tn / (tn + fp) if (tn + fp) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        orig_corr /= total
        print("================")
        # print(f"Orig accuracy: {orig_corr:.4f}")
        print(f"Checker accuracy: {accuracy:.4f}")
        print(f"Reject precision: {precision:.4f}")
        print(f"Reject recall: {recall:.4f}")
        print(f"Reject F1: {f1:.4f}")
        
        # Save results to CSV
        df = pd.DataFrame(result)
        jsonl_data = []
        with open(annot_file, 'r') as f:
            for line in f:
                jsonl_data.append(json.loads(line))
        annot_df = pd.DataFrame(jsonl_data)
        merged_data = pd.merge(df, annot_df[['task_id', 'type']], left_on='id', right_on='task_id', how='left')
        merged_data.to_csv(output_file, index=False)


#####################################Utilities for GPT judger###########################################

"""
messages format: 

"messages": [
      {
        "role": "developer",
        "content": "You are a helpful assistant."
      },
      {
        "role": "user",
        "content": [
          {
            "type": "text",
            "text": "What is in this image?"
          },
          {
            "type": "image_url",
            "image_url": {
              "url": "https://upload.wikimedia.org/wikipedia/commons/thumb/d/dd/Gfp-wisconsin-madison-the-nature-boardwalk.jpg/2560px-Gfp-wisconsin-madison-the-nature-boardwalk.jpg"
            }
          }
        ]
      }
    ]

"""

import concurrent.futures
import json
from tqdm import tqdm
import time

def clean_empty_descendants(d):
    """
    Recursively removes keys whose leaf descendants are all empty (empty list, dict, or list of empty dicts).
    
    Args:
        d (dict): The input nested dictionary.

    Returns:
        dict: A new dictionary with empty leaf nodes removed.
    """
    if isinstance(d, dict):
        # We will iterate through each key-value pair in the dictionary
        clean_dict = {}
        for key, value in d.items():
            # Recursively clean the value if it's a dictionary or a list
            cleaned_value = clean_empty_descendants(value)
            
            # Only add the key-value pair to the clean_dict if the value is not empty
            if cleaned_value:  
                clean_dict[key] = cleaned_value
        
        return clean_dict

    elif isinstance(d, list):
        # If the value is a list, clean each item in the list
        cleaned_list = [clean_empty_descendants(item) for item in d if clean_empty_descendants(item)]
        
        return cleaned_list if cleaned_list else None  # If all items are empty, return None

    # If the value is a non-empty scalar (string, number, etc.), just return it
    return d

def filter_dict(d, keys_to_keep):
    """
    Recursively filters a nested dictionary, keeping only the specified keys.

    Args:
        d (dict): The input nested dictionary.
        keys_to_keep (set): The set of keys to keep in the dictionary.

    Returns:
        dict: A new dictionary with only the specified keys.
    """
    if not isinstance(d, dict):
        return d
    
    filtered_dict = {}
    for key, value in d.items():
        if key in keys_to_keep:
            filtered_dict[key] = value
        elif isinstance(value, dict):
            filtered_dict[key] = filter_dict(value, keys_to_keep)
        elif isinstance(value, list):
            new_list = []
            for item in value:
                if isinstance(item, dict):
                    new_list.append(filter_dict(item, keys_to_keep))
            filtered_dict[key] = new_list
    
    return clean_empty_descendants(filtered_dict)

import re
def remove_code_block(text):
    # Regex to match the pattern and remove the code block
    text = re.sub(r'Code:\\n```python[\s\S]*?```', '', text)
    text = re.sub(r'Code: \\n```python[\s\S]*?```', '', text)
    text = re.sub(r'```python[\s\S]*?```', '', text)
    text = re.sub(r'```[\s\S]*?```', '', text)
    text = re.sub(r'"(completed_list|todo_list|experience|information)": \[[^\]]*\],?', '', text)
    return text

import re

def remove_think_tags(text):
    # Regex to remove <think>xxx</think> and everything inside it, including newlines
    cleaned_text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
    return cleaned_text


def summarize(inst, llm, shorten):
    session = inst["session"]
    session_rm_keys = remove_keys(session, keys_to_remove=["boxed_screenshot", "llm_input", "state", "llm_output", "info", "snapshot", "browser_id", "page_id", "_orig", "current_has_cookie_popup", "expanded_part", "curr_step", "curr_screenshot_mode", "total_actual_step", "num_revert_state", "answer", "file_state_before", "task", "web_state_before", "eval"])
    # ref = inst["_orig"]["Annotator Metadata"]["Steps"]

    # summarize
    msg = "This is the trajectory of an agent completing a task. For each step the agent takes, summarize the agent's actions, key observations, and information obtained after the action. Please include these information in your summary:\n 1. Source: If the trajectory includes sources that the agent accessed, such as URLs or website names, include these sources in your summary. 2. Reasoning: If the trajectory includes a detailed reasoning process, include that reasoning in your summary as well. 3. Modality: Specify the modality of the information accessed by the agent, such as text, screenshot, or image. Your response should **exactly follow** this format, with no additional content:\n\nStep 1: \nAction 1: <action>\nObservation 1: <observation>\nAction 2: <action>\nObservation 2: <observation>\n...\n\nStep 2: \nAction 1: <action>\nObservation 1: <observation>\nAction 2: <action>\nObservation 2: <observation>\n...\n\nStep 3: \nAction 1: <action>\nObservation 1: <observation>\nAction 2: <action>\nObservation 2: <observation>\n...\n\nHere is the trajectory:\n\n"
    helper = LLM(call_target=llm, verbose=False)
    if not shorten:
        for i in range(2):
            try:
                summary = helper(get_messages(msg + str(session_rm_keys)))
                if not summary or len(summary.split(" ")) < 30:
                    raise
                break
            except Exception as e:
                print(f"Error summarizing the instance: {e}")
                summary = filter_dict(inst, ["task", "llm_output", "final_results"])
                summary = remove_code_block(str(summary))
                time.sleep(5)  # wait for a while before retrying
    else:
        for i in range(3):
            try:
                inst_cleaned = filter_dict(inst, ["task", "llm_output", "final_results"])
                orig_len = len(str(inst_cleaned))
                inst_cleaned = remove_code_block(str(inst_cleaned))
                print(len(inst_cleaned) / orig_len)
                summary = helper(get_messages(msg + str(inst_cleaned)))
                summary = remove_think_tags(summary)
                if not summary or len(summary) < 10 or (("<think>" in summary) and (not "</think>" in summary)):
                    raise
                break
            except Exception as e:
                print(f"Error summarizing the instance: {e}")
                time.sleep(5)  # wait for a while before retrying

    return summary
    # return log, ref

def done_summarize(inst):
    return "summary" in inst and len(inst["summary"].split(" ")) > 50 and not "'session': {'task': " in inst["summary"]

def summarize_file(filename, outputpath, llm, shorten=False):
    insts = output_iterator(filename)
    if os.path.exists(outputpath):
        done_summarize_ids = [x["_orig"]["task_id"] for x in output_iterator(outputpath) if done_summarize(x)]
        insts = [x for x in insts if x["_orig"]["task_id"] not in done_summarize_ids]
        summaries = [x for x in output_iterator(outputpath) if x["_orig"]["task_id"] in done_summarize_ids]
    else:
        summaries = []

    # Initialize the tqdm progress bar with the total number of instances
    with concurrent.futures.ThreadPoolExecutor(max_workers=20) as executor:
        # Submitting each inst to be processed in parallel
        future_to_inst = {executor.submit(summarize, inst, llm, shorten): inst for inst in insts if not done_summarize(inst)}
        
        # Create the tqdm progress bar to track the processing of futures
        with tqdm(total=53, desc="Summarizing Instances") as pbar:
            # Collecting the results as they finish
            for future in concurrent.futures.as_completed(future_to_inst):
                inst = future_to_inst[future]
                try:
                    summary = future.result()
                    inst["summary"] = summary
                    # inst["reference"] = ref
                    summaries.append(inst)
                except Exception as e:
                    print(f"Error processing: {e}")
                # Update the progress bar as each future completes
                pbar.update(1)
    
    # Writing all summaries to the output file
    with open(outputpath, "w") as f:
        # sort summaries by id in ascending order
        summaries.sort(key=lambda x: x.get("id", 0))
        for inst in summaries:
            f.write(json.dumps(remove_keys(inst, keys_to_remove=["session",])) + "\n")

def get_example(filename, index=1, outputfile=None, keys_to_remove=[]):
    insts = output_iterator(filename)
    counter = 0
    example = None
    for i, inst in enumerate(insts):
        if i == index:
            counter += 1
            example = remove_keys(inst, keys_to_remove)
            break
        elif "task_id" in inst and inst["task_id"] == index:
            counter += 1
            example = remove_keys(inst, keys_to_remove)
            break
        elif "_orig" in inst and inst["_orig"]["task_id"] == index:
            counter += 1
            example = remove_keys(inst, keys_to_remove)
            break
    if outputfile:
        with open(outputfile, "w") as f:
            json.dump(example, f, indent=4)
        return outputfile
    else:
        return example

def get_example_all(filename, outputname=None, keys_to_remove=[]):
    insts = output_iterator(filename)
    for i, inst in enumerate(insts):
        example = remove_keys(inst, keys_to_remove)
        file_name = f"{outputname}_{i}.json"
        with open(file_name, "w") as f:
            json.dump(example, f, indent=4)


def print_dict_tree(d, indent=0):
    """
    Recursively prints the keys of a nested dictionary in a tree structure.
    
    Parameters:
    - d (dict): The input dictionary.
    - indent (int): The current level of indentation (used for recursion).
    """
    for key, value in d.items():
        print('  ' * indent + f"- {key}")
        if isinstance(value, dict):
            print_dict_tree(value, indent + 1)
        if isinstance(value, list):
            print('  ' * (indent + 1) + f"List of {len(value)} items:")
            for item in value:
                if isinstance(item, dict):
                    print_dict_tree(item, indent + 2)
                

def remove_keys(d, keys_to_remove=["boxed_screenshot", "llm_input", "state", "llm_output", "plan", "info", "snapshot", "browser_id", "page_id", "_orig", "current_has_cookie_popup", "expanded_part", "curr_step", "curr_screenshot_mode", "total_actual_step", "num_revert_state", "answer", "file_state_before", "web_state_before"]):
    """
    Recursively removes specified keys from a nested dictionary.
    
    Parameters:
    - d (dict): The input dictionary.
    - keys_to_remove (list): List of keys to remove from the dictionary at all levels.
    
    Returns:
    - dict: A new dictionary with the specified keys removed.
    """
    if not isinstance(d, dict):
        return d  # If not a dictionary, return the object itself
    
    # Create a new dictionary without the keys to be removed
    result = {}
    for key, value in d.items():
        if key not in keys_to_remove:
            if isinstance(value, dict):
                result[key] = remove_keys(value, keys_to_remove)  # Recursively handle nested dictionaries
            elif isinstance(value, list):
                # If it's a list, process each item in the list
                result[key] = [remove_keys(item, keys_to_remove) if isinstance(item, dict) else item for item in value]
            else:
                result[key] = value
    return result

def output_iterator(path):
    if not os.path.exists(path):
        return []
    with open(path, "r") as f:
        for line in f.readlines():
            yield json.loads(line)


import json
import concurrent.futures
import pandas as pd

class DirectChecker:
    def __init__(self, system_message_path="./prompt.json", num_threads=25, llm="gpt:gpt-4.1"):
        """
        Initializes the DirectChecker with the required configuration.

        Args:
            system_message_path (str): Path to the JSON file containing the system message.
            num_threads (int): The number of threads to be used for concurrent processing. Default is 25.
        """
        self.system_message = self.load_system_message(system_message_path)
        self.num_threads = num_threads
        self.helper = LLM(call_target=llm)

    def load_system_message(self, system_message_path):
        """Loads the system prompt from the given JSON file."""
        with open(system_message_path, "r") as f:
            return json.loads(f.read())["gpt_judge"]["system_prompt_heuristic_with_traj"]

    def process_task(self, data):
        """
        Processes a single task by extracting the required information, sending it for verification,
        and parsing the response.

        Args:
            data (dict): The task data to be processed.

        Returns:
            dict: A dictionary containing task ID, task description, prediction, gold, verification result, and explanation.
        """
        print(f"Processing task ID: {data['id']}")
        gold = data.get("answer", "UNK")
        inst = remove_keys(data)
        inst = inst if len(str(inst)) < 1e7 else remove_keys(inst, keys_to_remove=["html_md"])  # remove large fields
        task = inst["task"]
        pred = data["eval"]["pred"]
        traj = inst.get("summary", "UNK")
        id = inst["id"]

        
        prompt = f"Here is a task description: {task}\n\nHere is an unverified answer: {pred} \n\nHere is the trajectory: {traj} \n\nPlease first provide a concise explanation, then if the unverified answer is correct, return '==yes==', otherwise return '==no=='.\n\n"
        messages = get_messages(prompt, system=self.system_message)

        ans = "na"
        for i in range(5):
            try:
                ans = self.helper(messages=messages)
                break
            except Exception as e:
                print(f"Error processing task ID {id}: {e}")
                continue

        def parse_answer(ans):
            """Parses the verification response."""
            has_yes = "==yes==" in ans.strip().lower()
            has_no = "==no==" in ans.strip().lower()
            if has_yes and not has_no:
                return "yes"
            elif has_no and not has_yes:
                return "no"
            else:
                return "na"
        
        explanation = ans.split("<thinking>")[1].split("</thinking>")[0].strip() if "<thinking>" in ans else "na"
        
        return {
            "id": id,
            "task": task,
            "pred": pred,
            "gold": gold,
            "verification": parse_answer(ans),
            "explanation": explanation,
            "log": ans
        }

    def check(self, input_file, output_file):
        """
        Runs the direct checker process using multiple threads to process tasks concurrently.

        Args:
            input_file (str): The path to the input file containing task data.
            output_file (str): The path to the output file to store results.
        """
        # Prepare input data
        file_iter = output_iterator(input_file)
        result = []

        # Use ThreadPoolExecutor with specified number of threads (max_workers)
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.num_threads) as executor:
            # Map the input data and process it using multiple threads
            results = list(executor.map(self.process_task, file_iter))
            result.extend(results)

        # Write results to output file
        with open(output_file, "w") as f_out:
            for item in result:
                f_out.write(json.dumps(item) + "\n")

    def evaluate(self, checker_file):
        """
        Calculates the accuracy, precision, recall, and F1 score of the checker.

        Args:
            checker_file (str): The path to the file containing checker results (jsonl).
        """
        summary = []
        tp = fp = tn = fn = 0
        file_iter = output_iterator(checker_file)
        for data in file_iter:
            pred = data["pred"]
            gold = data["gold"]
            verification = data["verification"]
            correct = False
            
            if int(question_scorer(model_answer=verification, ground_truth="yes")) == 1:
                if int(question_scorer(model_answer=pred, ground_truth=gold)) == 1:
                    tp += 1  # True Positive
                    correct = True
                else:
                    fp += 1  # False Positive
            elif int(question_scorer(model_answer=verification, ground_truth="no")) == 1:
                if int(question_scorer(model_answer=pred, ground_truth=gold)) == 0:
                    tn += 1  # True Negative
                    correct = True
                else:
                    fn += 1  # False Negative
            else:
                print(f"Unexpected verification response!!!!")
                continue
            data.update({"veri_correct": int(correct)})
            data.update({"gt_correct": int(question_scorer(model_answer=pred, ground_truth=gold))})
            summary.append(data)

        # Calculate metrics
        accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0
        precision = tn / (tn + fn) if (tn + fn) > 0 else 0
        recall = tn / (tn + fp) if (tn + fp) > 0 else 0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Rej Precision: {precision:.4f}")
        print(f"Rej Recall: {recall:.4f}")
        print(f"Rej F1 Score: {f1_score:.4f}")
        
        # Save results to CSV
        df = pd.DataFrame(summary)
        df.to_csv(checker_file.replace("jsonl", "csv"), index=False)


class StepChecker(DirectChecker):
    def load_system_message(self, system_message_path):
        with open(system_message_path, "r") as f:
            return json.loads(f.read())["gpt_judge"]["system_prompt_trajectory"]
    def process_task(self, data):
        """
        Processes a single task by extracting the required information, sending it for verification,
        and parsing the response.

        Args:
            data (dict): The task data to be processed.

        Returns:
            dict: A dictionary containing task ID, task description, prediction, gold, verification result, and explanation.
        """
        print(f"Processing task ID: {data['id']}")
        gold = data.get("answer", "UNK")
        log = data.get("summary", "UNK")
        task = data["task"]
        ref = data["reference"]
        pred = data["eval"]["pred"]
        id = data["id"]
        type = data["type"]
        prompt = f"Here is a task description: {task}\n\nHere is a correct reference trajectory for a similar task: {ref}\n\nHere is an unverified answer: {pred}\n\nHere is the agent's trajectory: {log}\n\nPlease first provide a concise explanation, then if the unverified answer is correct, return '==yes==', otherwise return '==no=='.\n\n"
        messages = get_messages(prompt, system=self.system_message)

        ans = "na"
        for i in range(5):
            try:
                ans = self.helper(messages=messages)
                break
            except Exception as e:
                print(f"Error processing task ID {id}: {e}")
                continue
        def parse_answer(ans):
            """Parses the verification response."""
            has_yes = "==yes==" in ans.strip().lower()
            has_no = "==no==" in ans.strip().lower()
            if has_yes and not has_no:
                return "yes"
            elif has_no and not has_yes:
                return "no"
            else:
                return "na"
        
        explanation = ans.split("<thinking>")[1].split("</thinking>")[0].strip() if "<thinking>" in ans else "na"
        
        return {
            "id": id,
            "type": type,
            "task": task,
            "pred": pred,
            "gold": gold,
            "verification": parse_answer(ans),
            "explanation": explanation,
            "log": prompt
        }
    
def get_last_k_elements(nested_dict, k, ele_key='boxed_screenshot'):
    # List to store the boxed_screenshot values
    elements = []

    # Recursive function to traverse the nested dictionary
    def traverse(d):
        if isinstance(d, dict):
            for key, value in d.items():
                if key == ele_key:
                    elements.append(value)
                # Recursively traverse values if they are dictionaries
                if isinstance(value, dict):
                    traverse(value)
                # Handle lists of dictionaries
                elif isinstance(value, list):
                    for item in value:
                        if isinstance(item, dict):
                            traverse(item)
    
    # Start traversing the nested dictionary
    traverse(nested_dict)
    
    # Return the last k boxed_screenshot values
    return elements[-k:]
    
class LastKChecker(DirectChecker):
    def load_system_message(self, system_message_path):
        with open(system_message_path, "r") as f:
            return json.loads(f.read())["gpt_judge"]["system_prompt_last_k"]
    def process_task(self, data):
        """
        Processes a single task by extracting the required information, sending it for verification,
        and parsing the response.

        Args:
            data (dict): The task data to be processed.

        Returns:
            dict: A dictionary containing task ID, task description, prediction, gold, verification result, and explanation.
        """
        print(f"Processing task ID: {data['id']}")
        gold = data.get("answer", "UNK")
        log = data.get("summary", "UNK")
        task = data["task"]
        # ref = ["data:image/png;base64," + x for x in get_last_k_elements(data, 3, ele_key='boxed_screenshot')]
        ref = get_last_k_elements(data, 1, ele_key='html_md')
        if not ref:
            ref = ["",]
        pred = data["eval"]["pred"]
        id = data["id"]
        type = data["type"]
        prompt = f"Here is a task description: {task}\n\nHere is an unverified answer: {pred}\n\nHere is the agent's trajectory: {log}\n\nPlease first provide a concise explanation, then if the unverified answer is correct, return '==yes==', otherwise return '==no=='.\n\nHere is the html: {ref[0]}\n\n"
        # messages = get_messages(prompt, system=self.system_message, image_urls=ref)
        messages = get_messages(prompt, system=self.system_message)

        ans = "na"
        for i in range(2):
            try:
                ans = self.helper(messages=messages)
                break
            except Exception as e:
                print(f"Error processing task ID {id}: {e}")
                continue
        def parse_answer(ans):
            """Parses the verification response."""
            has_yes = "==yes==" in ans.strip().lower()
            has_no = "==no==" in ans.strip().lower()
            if has_yes and not has_no:
                return "yes"
            elif has_no and not has_yes:
                return "no"
            else:
                return "na"
        
        explanation = ans.split("<thinking>")[1].split("</thinking>")[0].strip() if "<thinking>" in ans else "na"
        
        return {
            "id": id,
            "type": type,
            "task": task,
            "pred": pred,
            "gold": gold,
            "verification": parse_answer(ans),
            "explanation": explanation,
            "log": prompt
        }


import concurrent.futures
import pandas as pd
from tqdm.auto import tqdm
import json

class GPTChooser:
    def __init__(self, file_names, outputfile, max_workers=50, llm="gpt:gpt-4.1"):
        """
        Initializes the GPTChooser with the given file names, output file path, and number of workers.
        
        Args:
            file_names (list): List of file paths to process.
            outputfile (str): The file path where results will be saved.
            max_workers (int): Maximum number of concurrent workers (default is 10).
        """
        self.file_names = file_names
        self.outputfile = outputfile
        self.max_workers = max_workers
        self.llm = llm
        with open("./prompt.json", "r") as f:
            self.system_message = json.loads(f.read())["gpt_chooser"]


    @staticmethod
    def extract_answer_and_log(inst):
        """Extracts the answer and log from a given instance."""
        ans = inst["eval"]["pred"]
        # log = str(remove_keys(inst, ["eval", "task", "reference"]))
        log = inst["summary"]
        return ans, log

    def construct_prompt(self, inst_list, reduce_length=False):
        """Constructs the prompt based on the task and instance list. Optionally reduces log length."""
        task = inst_list[0]["task"]
        prompt = "===== Begin of task =====\n\n"
        prompt += task
        for i in range(len(inst_list)):
            prompt += f"===== Begin of solution {i} =====\n\n"
            ans, log = self.extract_answer_and_log(inst_list[i])
            if reduce_length:
                msg = "This is the log of an agent completing a task, please summarize all the states, actions, and observations of this agent and list them one by one:\n\n"
                helper = LLM(call_target=self.llm)
                log = helper(get_messages(msg+log))
            prompt += f"Answer: {ans}\n\n"
            prompt += f"Log:\n {log}\n\n"
        return prompt

    def process_file(self, fname):
        """Processes each file by extracting results using output_iterator."""
        return [x for x in output_iterator(fname)]

    def process_case(self, i, all_results, num_files):
        """Processes each individual case, constructs prompt, and calls GPT."""
        inst_list = [all_results[j][i] for j in range(num_files)]
        prompt = self.construct_prompt(inst_list)

        correct_labels = [i for i in range(num_files) if inst_list[i]["eval"]["corr"] == 1]
        candidates = list(enumerate([x["eval"]["pred"] for x in inst_list]))
        # if len(prompt) / 4 > 800000:
        #     prompt = self.construct_prompt(inst_list, True)

        # Call GPT model for response
        helper = LLM(call_target=self.llm)
        try:
            ans = helper(get_messages(prompt, system=self.system_message))
            choice = int(ans.split("<choice>")[1].split("</choice>")[0].strip())
            if choice == -1:
                raise Exception

        except Exception as e:
            print(e)
            strings = [item[1] for item in candidates]
            count = Counter(strings)
            # Find the majority string
            majority_string = count.most_common(1)[0][0]
            # Find the index of the majority string
            majority_index = next(i for i, s in candidates if s == majority_string)
            ans = f"<thinking>Majority voting</thinking><choice>{majority_index}</choice>"

        if not "<choice>" in ans:
            ans += "<choice>"
        if not "<thinking>" in ans:
            ans += "<thinking>"
        return {
            "task": inst_list[0]["task"],
            "orig_id": inst_list[0]["_orig"]["task_id"],
            "level": inst_list[0]["_orig"]["Level"],
            "candidates": list(candidates),
            "choice": ans.split("<choice>")[1].split("</choice>")[0].strip(),
            "explanation": ans.split("<thinking>")[1].split("</thinking>")[0].strip(),
            "gold": correct_labels,
            "log": prompt,
        }

    def choose(self):
        """Main function to choose the best answer from multiple agent outputs."""
        all_results = []

        # Collect all results from file names concurrently
        with concurrent.futures.ThreadPoolExecutor() as executor:
            all_results = list(executor.map(self.process_file, self.file_names))
        num_cases = len(all_results[0])
        num_files = len(all_results)
        results = []

        # Process each case in parallel
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            # Use tqdm for progress display
            for result in tqdm(executor.map(lambda i: self.process_case(i, all_results, num_files), range(num_cases)), total=num_cases):
                results.append(result)

        # Save results to CSV
        results_df = pd.DataFrame(results)
        results_df.to_csv(self.outputfile, index=False)


    def evaluate_accuracy(self, df=None):
        """
        Evaluates the accuracy of the choices in the output file.
        
        The choice is correct if it contains any of the indices in the 'gold' column.
        
        Args:
            df (pd.DataFrame): The DataFrame containing the results with 'choice' and 'gold' columns.
        
        Returns:
            float: The accuracy as the fraction of correct choices.
        """
        correct = 0
        if df is None:
            df = pd.read_csv(self.outputfile)
        total = len(df)
        total_rej = 0
        correct_rej = 0
        best_acc = 0
        
        # Iterate through the DataFrame and compare choices with gold
        for _, row in df.iterrows():
            choice = row['choice']
            try: 
                choice = int(choice)
            except Exception as e:
                print(e)
                choice = -2
            gold = eval(row['gold'])  # Convert string representation of list to actual list
            if len(gold) > 0:
                best_acc += 1
            if choice in gold:
                correct += 1
            elif len(gold) == 0:
                total_rej += 1
                if choice == -1:
                    correct_rej += 1
        
        accuracy = correct / total if total > 0 else 0
        rej_accuracy = correct_rej / total_rej if total_rej > 0 else 0
        best_acc = best_acc / total if total > 0 else 0
        return accuracy, rej_accuracy, best_acc


from collections import Counter
class GPTChooserWithRef(GPTChooser):
    def __init__(self, file_names, outputfile, max_workers=50, llm="gpt:gpt-4.1"):
        """
        Initializes the GPTChooser with the given file names, output file path, and number of workers.
        
        Args:
            file_names (list): List of file paths to process.
            outputfile (str): The file path where results will be saved.
            max_workers (int): Maximum number of concurrent workers (default is 10).
        """
        self.file_names = file_names
        self.outputfile = outputfile
        self.max_workers = max_workers
        self.llm = llm
        with open("./prompt.json", "r") as f:
            self.system_message = json.loads(f.read())["gpt_chooser_with_ref"]
    @staticmethod
    def extract_answer_and_log(inst):
        """Extracts the answer and log from a given instance."""
        ans = inst["eval"]["pred"]
        log = inst["summary"]
        return ans, log

    def construct_prompt(self, inst_list):
        """Constructs the prompt based on the task and instance list. Optionally reduces log length."""
        task = inst_list[0]["task"]
        prompt = "===== Begin of task =====\n\n"
        prompt += task
        prompt += "\n\n======= Begin of reference trajectory =========\n\n"
        prompt += inst_list[0]["reference"]
        for i in range(len(inst_list)):
            prompt += f"\n\n===== Begin of solution {i} =====\n\n"
            ans, log = self.extract_answer_and_log(inst_list[i])
            prompt += f"Answer: {ans}\n\n"
            prompt += f"Trajectory:\n {log}\n\n"
        return prompt
    def process_case(self, i, all_results, num_files):
        """Processes each individual case, constructs prompt, and calls GPT."""
        inst_list = [all_results[j][i] for j in range(num_files)]
        prompt = self.construct_prompt(inst_list)
        # print(prompt)

        # Call GPT model for response
        correct_labels = [i for i in range(num_files) if inst_list[i]["eval"]["corr"] == 1]
        candidates = list(enumerate([x["eval"]["pred"] for x in inst_list]))
        helper = LLM(call_target=self.llm)
        try:
            ans = helper(get_messages(prompt, system=self.system_message))
        except:
            strings = [item[1] for item in candidates]
            count = Counter(strings)
            # Find the majority string
            majority_string = count.most_common(1)[0][0]
            # Find the index of the majority string
            majority_index = next(i for i, s in candidates if s == majority_string)
            ans = f"<thinking>Majority voting</thinking><choice>{majority_index}</choice>"

        if not "<choice>" in ans:
            ans += "<choice>"
        if not "<thinking>" in ans:
            ans += "<thinking>"

        return {
            "task": inst_list[0]["task"],
            "candidates": list(candidates),
            "choice": ans.split("<choice>")[1].split("</choice>")[0].strip(),
            "explanation": ans.split("<thinking>")[1].split("</thinking>")[0].strip(),
            "gold": correct_labels,
            "log": ans,
        }


class GPTChooserWithLastK(GPTChooser):
    def __init__(self, file_names, outputfile, max_workers=50, llm="gpt:gpt-4.1"):
        """
        Initializes the GPTChooser with the given file names, output file path, and number of workers.
        
        Args:
            file_names (list): List of file paths to process.
            outputfile (str): The file path where results will be saved.
            max_workers (int): Maximum number of concurrent workers (default is 10).
        """
        self.file_names = file_names
        self.outputfile = outputfile
        self.max_workers = max_workers
        self.llm = llm
        with open("./prompt.json", "r") as f:
            self.system_message = json.loads(f.read())["gpt_chooser_with_ref"]
    @staticmethod
    def extract_answer_and_log(inst):
        """Extracts the answer and log from a given instance."""
        ans = inst["eval"]["pred"]
        log = inst["summary"]
        return ans, log

    def construct_prompt(self, inst_list):
        """Constructs the prompt based on the task and instance list. Optionally reduces log length."""
        task = inst_list[0]["task"]
        prompt = "===== Begin of task =====\n\n"
        prompt += task
        prompt += "\n\n======= Begin of reference trajectory =========\n\n"
        prompt += inst_list[0]["reference"]
        for i in range(len(inst_list)):
            prompt += f"\n\n===== Begin of solution {i} =====\n\n"
            ans, log = self.extract_answer_and_log(inst_list[i])
            prompt += f"Answer: {ans}\n\n"
            prompt += f"Trajectory:\n {log}\n\n"
        return prompt
    def process_case(self, i, all_results, num_files):
        """Processes each individual case, constructs prompt, and calls GPT."""
        inst_list = [all_results[j][i] for j in range(num_files)]
        prompt = self.construct_prompt(inst_list)
        # print(prompt)

        # Call GPT model for response
        correct_labels = [i for i in range(num_files) if inst_list[i]["eval"]["corr"] == 1]
        candidates = list(enumerate([x["eval"]["pred"] for x in inst_list]))
        helper = Boto3Helper()
        try:
            ans = helper(get_messages(prompt, system=self.system_message))
        except:
            strings = [item[1] for item in candidates]
            count = Counter(strings)
            # Find the majority string
            majority_string = count.most_common(1)[0][0]
            # Find the index of the majority string
            majority_index = next(i for i, s in candidates if s == majority_string)
            ans = f"<thinking>Majority voting</thinking><choice>{majority_index}</choice>"

        if not "<choice>" in ans:
            ans += "<choice>"
        if not "<thinking>" in ans:
            ans += "<thinking>"

        return {
            "task": inst_list[0]["task"],
            "candidates": list(candidates),
            "choice": ans.split("<choice>")[1].split("</choice>")[0].strip(),
            "explanation": ans.split("<thinking>")[1].split("</thinking>")[0].strip(),
            "gold": correct_labels,
            "log": ans,
        }

import pandas as pd

class JudgeStatistics:
    def __init__(self, outputfile):
        self.outputfile = outputfile
    
    def calculate_statistics(self):
        """
        Calculates the four statistics based on majority correctness and judge's prediction.

        Returns:
            dict: A dictionary containing the four statistics.
        """
        df = pd.read_csv(self.outputfile)
        
        # Initialize counters for each statistic
        majority_correct_and_judge_correct = 0
        majority_incorrect_and_judge_correct = 0
        majority_correct_and_judge_incorrect = 0
        majority_incorrect_and_judge_incorrect = 0
        
        # Iterate through the DataFrame and compare choices with gold
        for _, row in df.iterrows():
            # Parse the judge's choice
            try:
                choice = int(row['choice'])
            except Exception as e:
                choice = -2  # If parsing fails, set to -2
            
            gold = eval(row['gold'])  # Convert string representation of list to actual list
            correct_agents = set(gold)  # Set of agents that got it correct
            candidates = eval(row['candidates'])  # List of candidates
            strings = [item[1] for item in candidates]
            count = Counter(strings)
            # Find the majority string
            majority_string = count.most_common(1)[0][0]
            # Find the index of the majority string
            majority_index = next(i for i, s in candidates if s == majority_string)
            majority_correct = (majority_index in gold)
            
            # Judge is also correct if choice is -1 and gold is empty (no agent is correct)
            judge_correct = (choice in correct_agents) or (choice == -1 and len(gold) == 0)
            
            # Calculate the statistic based on majority correctness and judge's correctness
            if majority_correct and judge_correct:
                majority_correct_and_judge_correct += 1
            elif not majority_correct and judge_correct:
                majority_incorrect_and_judge_correct += 1
            elif majority_correct and not judge_correct:
                majority_correct_and_judge_incorrect += 1
            elif not majority_correct and not judge_correct:
                majority_incorrect_and_judge_incorrect += 1
        
        # Return the statistics as a dictionary
        return {
            "majority_correct_and_judge_correct": majority_correct_and_judge_correct,
            "majority_incorrect_and_judge_correct": majority_incorrect_and_judge_correct,
            "majority_correct_and_judge_incorrect": majority_correct_and_judge_incorrect,
            "majority_incorrect_and_judge_incorrect": majority_incorrect_and_judge_incorrect
        }


def get_last_k_elements(nested_dict, k, ele_key='boxed_screenshot'):
    # List to store the boxed_screenshot values
    elements = []

    # Recursive function to traverse the nested dictionary
    def traverse(d):
        if isinstance(d, dict):
            for key, value in d.items():
                if key == ele_key:
                    elements.append(value)
                # Recursively traverse values if they are dictionaries
                if isinstance(value, dict):
                    traverse(value)
                # Handle lists of dictionaries
                elif isinstance(value, list):
                    for item in value:
                        if isinstance(item, dict):
                            traverse(item)
    
    # Start traversing the nested dictionary
    traverse(nested_dict)
    
    # Return the last k boxed_screenshot values
    return elements[-k:]