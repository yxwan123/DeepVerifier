from ..agents.model import OpenaiHelper
import json
import os
from .gaia_scorer import question_scorer
import pandas as pd

class AgentJudgeUtility:
    def __init__(self, file_name):
        """
        Initializes the utility with the required file name.

        Args:
            file_name (str): The name of the input/output file.
        """
        self.file_name = file_name
        self.new_queries = []

    def generate_query_list(self):
        """Generates a list of queries to check the original answers for agent-as-a-judge."""
        with open(f"quick_scorer/{self.file_name}.output.jsonl", "r") as f:
            for line in f.readlines():
                data = json.loads(line)
                task = data["task"]
                pred = data["session"]["steps"][-1]["end"]["final_results"]["output"]
                gold = data.get("answer", "UNK")
                id = data["id"]
                level = data["_orig"]["Level"]
                file = data["file"]
                gt = "==yes==" if int(question_scorer(model_answer=pred, ground_truth=gold)) == 1 else "==no=="

                self.new_queries.append({
                    "task_id": f"{id}",
                    "Question": f"Here is a task description: {task}\n\n Here is an unverified answer: {pred}\n\n Please verify if the answer is correct or not. If it is correct, return '==yes==', otherwise return '==no==' and specify the correct answer in this format: '<correct answer>  </correct answer>'.\n\n",
                    "Level": level,
                    "Final answer": gt,
                    "file_name": file
                })
        
        # Save queries to a JSONL file
        with open(f"quick_scorer/{self.file_name}.selfscore.jsonl", "w") as f:
            for query in self.new_queries:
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

    def calculate_accuracy(self, output_id, base_dir="quick_scorer"):
        """
        Calculates the accuracy, precision, recall, and F1 score based on the agent-judger's output.
        
        Args:
            output_id (str): The output file identifier (e.g., "0", "1", "2").
        
        Saves the results to a CSV file.
        """
        result = []
        tp = fp = tn = fn = 0
        
        with open(f"quick_scorer/{self.file_name}.output.jsonl", "r") as f:
            ref1 = f.readlines()  # Unverified answers
            with open(f"{base_dir}/{self.file_name}.selfscore.output{output_id}.jsonl", "r") as f2:
                ref2 = f2.readlines()  # Checker answers
                for line1, line2 in zip(ref1, ref2):
                    inst1 = json.loads(line1)
                    inst2 = json.loads(line2)
                    pred1 = inst1["session"]["steps"][-1]["end"]["final_results"]["output"]  # Unverified answer
                    pred2 = inst2["session"]["steps"][-1]["end"]["final_results"]["output"]  # Checker answer
                    gt = inst1.get("answer", "UNK")
                    correct = False
                    new_ans = self.parse_new_answer(pred2)
                    if int(question_scorer(model_answer=self.parse_answer(pred2), ground_truth="yes")) == 1:
                        if int(question_scorer(model_answer=pred1, ground_truth=gt)) == 1:
                            tp += 1
                            correct = True
                        else:
                            fp += 1
                    elif int(question_scorer(model_answer=self.parse_answer(pred2), ground_truth="no")) == 1:
                        if int(question_scorer(model_answer=pred1, ground_truth=gt)) == 0:
                            tn += 1
                            correct = True
                        else:
                            fn += 1

                    result.append({
                        "id": inst1["id"],
                        "task": inst1["task"],
                        "unverified": pred1,
                        "gold": gt,
                        "verification": self.parse_answer(pred2),
                        "gt_verification": "yes" if int(question_scorer(model_answer=pred1, ground_truth=gt)) == 1 else "no",
                        "new_answer": new_ans,
                        "log": pred2
                    })

        total = tp + fp + tn + fn
        accuracy = (tp + tn) / total
        precision = tn / (tn + fn) if (tn + fn) > 0 else 0
        recall = tn / (tn + fp) if (tn + fp) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        print(f"Checker accuracy: {accuracy:.4f}")
        print(f"Reject precision: {precision:.4f}")
        print(f"Reject recall: {recall:.4f}")
        print(f"Reject F1: {f1:.4f}")
        
        # Save results to CSV
        df = pd.DataFrame(result)
        df.to_csv(f"{base_dir}/{self.file_name}.selfscore{output_id}.csv", index=False)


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

def summarize(inst):
    log_inst = remove_keys(inst, keys_to_remove=["boxed_screenshot", "llm_input", "state", "llm_output", "info", "snapshot", "browser_id", "page_id", "_orig", "current_has_cookie_popup", "expanded_part", "curr_step", "curr_screenshot_mode", "total_actual_step", "num_revert_state", "answer", "file_state_before", "task", "web_state_before", "eval"])
    # ref = inst["_orig"]["Annotator Metadata"]["Steps"]

    # summarize
    msg = "This is the trajectory of an agent completing a task, for each step the agent takes, please summarize the agent's action, key observations and information obtained after the action. If the trajectory includes detailed reasoning process, please also inlude the reasoning process in your summary. Your response should be in this format without any additional contents:\n\nStep 1: \nAction 1: <action>\nObservation 1: <observation>\nAction 2: <action>\nObservation 2: <observation>\n...\n\nStep 2: \nAction 1: <action>\nObservation 1: <observation>\nAction 2: <action>\nObservation 2: <observation>\n...\n\nStep 3: \nAction 1: <action>\nObservation 1: <observation>\nAction 2: <action>\nObservation 2: <observation>\n...\n\nHere is the trajectory:\n\n"
    helper = OpenaiHelper()
    for i in range(2):
        try:
            log = helper.call_chat(get_messages(msg + str(log_inst)), model="gpt-4.1", max_tokens=20000, temperature=0.2, top_p=0.95, stop=None, stream=False, response_format=None)
            break
        except Exception as e:
            print(f"Error summarizing the instance: {e}")
            log = str(log_inst)
            time.sleep(5)  # wait for a while before retrying

    # # paraphrase the log
    # paraphrase_prompt = "Here is an annotation of reasoning procedure, I want to teach someone the procedure but not disclosing the answer, so please replace any real names, entities, numbers, and answers with a placeholder like A, B, X, Y, etc, respond with only the processed procedure, do not include any other contents:\n\n"

    # p_msg = get_messages(paraphrase_prompt + ref)
    # for i in range(2):
    #     try:
    #         ref = helper.call_chat(messages=p_msg, model="gpt-4.1", max_tokens=20000, temperature=0.2, top_p=0.95, stop=None, stream=False, response_format=None)
    #         break
    #     except Exception as e:
    #         print(f"Error paraphrasing the reference steps: {e}")
    #         ref = str(ref)
    #         time.sleep(5)  # wait for a while before retrying
    return log
    # return log, ref

def summarize_file(filename, outputpath):
    insts = output_iterator(filename)
    summaries = []

    # Initialize the tqdm progress bar with the total number of instances
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
        # Submitting each inst to be processed in parallel
        future_to_inst = {executor.submit(summarize, inst): inst for inst in insts}
        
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
    for i, inst in enumerate(insts):
        if i == index:
            example = remove_keys(inst, keys_to_remove)
            break
    if outputfile:
        with open(outputfile, "w") as f:
            json.dump(example, f, indent=4)
    return example



def get_messages(prompt, system="You are a helpful assistant.", image_urls=None):
    """
    Constructs a message list for the OpenAI API based on the provided prompt and system message.
    
    Parameters:
    - prompt (str): The user input or question.
    - system (str): The system message to guide the assistant's behavior.
    
    Returns:
    - list: A list of messages formatted for the OpenAI API.
    """
    if not image_urls:
        return [
            {
                "role": "developer",
                "content": system
            },
            {
                "role": "user",
                "content": prompt
            }
        ]
    else:
        return [
            {
                "role": "developer",
                "content": system
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": prompt
                    },
                ] + [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": image_url
                        }
                    } for image_url in image_urls
                ]
            }
        ]
# ans = helper.call_chat(messages=messages, model="gpt-4.1", max_tokens=32768, temperature=0.2, top_p=0.95, stop=None, stream=False, response_format=None)
# print(ans)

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
    with open(path, "r") as f:
        for line in f.readlines():
            yield json.loads(line)


import json
import concurrent.futures
import pandas as pd

prompt_path = os.path.join(os.getenv("PYTHONPATH", "../../"), "System", "prompt.json")

class DirectChecker:
    def __init__(self, system_message_path=prompt_path, num_threads=25):
        """
        Initializes the DirectChecker with the required configuration.

        Args:
            system_message_path (str): Path to the JSON file containing the system message.
            num_threads (int): The number of threads to be used for concurrent processing. Default is 25.
        """
        self.system_message = self.load_system_message(system_message_path)
        self.num_threads = num_threads
        self.helper = OpenaiHelper()

    def load_system_message(self, system_message_path):
        """Loads the system prompt from the given JSON file."""
        with open(system_message_path, "r") as f:
            return json.loads(f.read())["gpt_judge"]["system_prompt_heuristic_with_traj"]

    def process_task(self, task, pred, traj,):
        """
        Processes a single task by extracting the required information, sending it for verification,
        and parsing the response.

        Args:
            data (dict): The task data to be processed.

        Returns:
            dict: A dictionary containing task ID, task description, prediction, gold, verification result, and explanation.
        """
        
        prompt = f"Here is a task description: {task}\n\nHere is an unverified answer: {pred} \n\nHere is the trajectory: {traj} \n\nPlease first provide a concise explanation, then if the unverified answer is correct, return '==yes==', otherwise return '==no=='.\n\n"
        messages = get_messages(prompt, system=self.system_message)

        ans = "yes"
        for i in range(5):
            try:
                ans = self.helper.call_chat(messages=messages, model="gpt-4.1", max_tokens=2048, temperature=0.2, top_p=0.95, stop=None, stream=False, response_format=None)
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
                return "yes"
        
        explanation = ans.split("<think>")[1].split("</think>")[0].strip() if "<think>" in ans else "na"
        
        return parse_answer(ans), {
            "trajectory": traj,
            "pred": pred,
            "verification": parse_answer(ans),
            "explanation": explanation,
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

import re
def rule_filter_final_action_message(final_message):
    if not 'stop' in final_message:
        return True
    patterns = [r'stop.*not found', r'stop.*none', r'stop.*\'\'', r'stop.*""']
    return any(bool(re.search(p, final_message, re.IGNORECASE | re.DOTALL)) for p in patterns)

def rule_filter_end_message(end_message):
    patterns = [r'output.*not found', r'output.*none', r'output.*\'\'', r'output.*""']
    return any(bool(re.search(p, end_message, re.IGNORECASE | re.DOTALL)) for p in patterns)

def rule_checker(inst):
    has_pattern = False
    has_pattern = has_pattern or rule_filter_final_action_message(str(inst["steps"][-1]["action"]["code"]))
    has_pattern = has_pattern or rule_filter_end_message(str(inst["steps"][-1]["end"]))
    return "no" if has_pattern else "yes"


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
                ans = self.helper.call_chat(messages=messages, model="gpt-4.1", max_tokens=2048, temperature=0.2, top_p=0.95, stop=None, stream=False, response_format=None)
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
        
        explanation = ans.split("<think>")[1].split("</think>")[0].strip() if "<think>" in ans else "na"
        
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
                ans = self.helper.call_chat(messages=messages, model="gpt-4.1", max_tokens=2048, temperature=0.2, top_p=0.95, stop=None, stream=False, response_format=None)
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
        
        explanation = ans.split("<think>")[1].split("</think>")[0].strip() if "<think>" in ans else "na"
        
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
    def __init__(self, file_names, outputfile, max_workers=10):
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
                helper = OpenaiHelper()
                log = helper.call_chat(get_messages(msg+log), model="gpt-4.1", max_tokens=20000, temperature=0.0, top_p=0.95, stop=None, stream=False, response_format=None)
            prompt += f"Answer: {ans}\n\n"
            prompt += f"Log:\n {log}\n\n"
        return prompt

    def process_file(self, fname):
        """Processes each file by extracting results using output_iterator."""
        return [remove_keys(x) for x in output_iterator(fname)]

    def process_case(self, i, all_results, num_files):
        """Processes each individual case, constructs prompt, and calls GPT."""
        inst_list = [all_results[j][i] for j in range(num_files)]
        prompt = self.construct_prompt(inst_list)

        correct_labels = [i for i in range(num_files) if inst_list[i]["eval"]["corr"] == 1]
        candidates = list(enumerate([x["eval"]["pred"] for x in inst_list]))
        # if len(prompt) / 4 > 800000:
        #     prompt = self.construct_prompt(inst_list, True)

        # Call GPT model for response
        helper = OpenaiHelper()
        try:
            ans = helper.call_chat(
                get_messages(prompt, system=self.system_message),
                model="gpt-4.1",
                max_tokens=2048,
                temperature=0.2,
                top_p=0.95,
                stop=None,
                stream=False,
                response_format=None
            )
        except:
            strings = [item[1] for item in candidates]
            count = Counter(strings)
            # Find the majority string
            majority_string = count.most_common(1)[0][0]
            # Find the index of the majority string
            majority_index = next(i for i, s in candidates if s == majority_string)
            ans = f"<think>Majority voting</think><choice>{majority_index}</choice>"


        if not "<choice>" in ans:
            ans += "<choice>"
        if not "<think>" in ans:
            ans += "<think>"

        return {
            "task": inst_list[0]["task"],
            "candidates": list(candidates),
            "choice": ans.split("<choice>")[1].split("</choice>")[0].strip(),
            "explanation": ans.split("<think>")[1].split("</think>")[0].strip(),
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

    def evaluate_accuracy(self):
        """
        Evaluates the accuracy of the choices in the output file.
        
        The choice is correct if it contains any of the indices in the 'gold' column.
        
        Args:
            df (pd.DataFrame): The DataFrame containing the results with 'choice' and 'gold' columns.
        
        Returns:
            float: The accuracy as the fraction of correct choices.
        """
        correct = 0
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
    def __init__(self, file_names, outputfile, max_workers=10):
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
        helper = OpenaiHelper()
        try:
            ans = helper.call_chat(
                get_messages(prompt, system=self.system_message),
                model="gpt-4.1",
                max_tokens=2048,
                temperature=0.1,
                top_p=0.95,
                stop=None,
                stream=False,
                response_format=None
            )
        except:
            strings = [item[1] for item in candidates]
            count = Counter(strings)
            # Find the majority string
            majority_string = count.most_common(1)[0][0]
            # Find the index of the majority string
            majority_index = next(i for i, s in candidates if s == majority_string)
            ans = f"<think>Majority voting</think><choice>{majority_index}</choice>"

        if not "<choice>" in ans:
            ans += "<choice>"
        if not "<think>" in ans:
            ans += "<think>"

        return {
            "task": inst_list[0]["task"],
            "candidates": list(candidates),
            "choice": ans.split("<choice>")[1].split("</choice>")[0].strip(),
            "explanation": ans.split("<think>")[1].split("</think>")[0].strip(),
            "gold": correct_labels,
            "log": ans,
        }


class GPTChooserWithLastK(GPTChooser):
    def __init__(self, file_names, outputfile, max_workers=10):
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
        helper = OpenaiHelper()
        try:
            ans = helper.call_chat(
                get_messages(prompt, system=self.system_message),
                model="gpt-4.1",
                max_tokens=2048,
                temperature=0.1,
                top_p=0.95,
                stop=None,
                stream=False,
                response_format=None
            )
        except:
            strings = [item[1] for item in candidates]
            count = Counter(strings)
            # Find the majority string
            majority_string = count.most_common(1)[0][0]
            # Find the index of the majority string
            majority_index = next(i for i, s in candidates if s == majority_string)
            ans = f"<think>Majority voting</think><choice>{majority_index}</choice>"

        if not "<choice>" in ans:
            ans += "<choice>"
        if not "<think>" in ans:
            ans += "<think>"

        return {
            "task": inst_list[0]["task"],
            "candidates": list(candidates),
            "choice": ans.split("<choice>")[1].split("</choice>")[0].strip(),
            "explanation": ans.split("<think>")[1].split("</think>")[0].strip(),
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