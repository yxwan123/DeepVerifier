from asyncio import QueueEmpty
import sys, json, re, argparse, os
from requests import get
import pandas as pd
from .template import *
from ..ck_main.agent import CKAgent
from ..agents.utils import my_json_dumps, rprint, tuple_keys_to_str, get_until_hit
from scorer import *
import shutil
import numpy as np
from pathlib import Path
from typing import List, Union, Optional

def count_lines(filename):
    count = 0
    with open(filename, "rb") as f:
        # Read in 8 MB chunks
        chunk_size = 8 * 1024 * 1024
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            count += buf.count(b'\n')
    return count


class Agent:
    """Base class for all agents. It contains the common methods for all agents."""
    def __init__(self, llm_url="gpt:databricks-claude-3-7-sonnet", vlm_url="gpt:databricks-claude-3-7-sonnet", web_port=3000, project_path="/Users/tonywan/Desktop/DeepVerifyAgent", web_max_steps=16):
        self.llm = LLM(call_target=llm_url)
        self.llm_url = llm_url
        self.vlm_url = vlm_url
        self.web_port = web_port
        self.web_dir = project_path + "/System/ckv3/ck_web/_web"
        self.project_path = project_path
        config_json = CONFIGS_TEMPLATE_STR.format(
            llm_url=self.llm_url,
            vlm_url=self.vlm_url,
            web_port=self.web_port,
            web_dir=self.web_dir,
            web_max_steps=web_max_steps
        )
        configs = json.loads(config_json)
        self.ck_agent = CKAgent(**configs)
    @staticmethod
    def yield_inputs(input_file):
        """Input: a file path to a jsonl file. Output: a generator of data."""
        with open(input_file, "r") as f:
            for line in f:
                data = json.loads(line)
                yield data

    def construct_exist_inst_map(self, output_file):
        """Input: a file path to the output file. Output: a dictionary of {id: instance}."""
        exist_inst_map = []
        if os.path.exists(output_file):
            with open(output_file, "r") as f:
                for line in f:
                    data = json.loads(line)
                    exist_inst_map.append(data["id"])
        return exist_inst_map

    def ask_agent(self, task):
        """Input: a task. Output: a tuple of (pred, result). The result is the trajectory of ck_agent which has the same format as the 'session' key in the ck_agent output jsonl file."""
        res_session = self.ck_agent.run(task)
        result = res_session.to_dict()
        pred = result["steps"][-1]["end"]["final_results"]["output"]
        return pred, result

    @classmethod
    def analyze_result_jsonl(cls, output_file):
        raise NotImplementedError("Subclasses must implement this method")

    @classmethod
    def analyze_result_csv(cls, output_file):
        raise NotImplementedError("Subclasses must implement this method")

    @classmethod
    def analyze_result(cls, output_file):
        if output_file.endswith(".jsonl"):
            return cls.analyze_result_jsonl(output_file)
        elif output_file.endswith(".csv"):
            return cls.analyze_result_csv(output_file)
        else:
            raise ValueError("Error: Unsupported file type")


class Verifier(Agent):
    """Base class for all verifiers. It contains the common methods for all verifiers."""
    def verify(self, task, answer, trajectory):
        raise NotImplementedError("Subclasses must implement this method")
    
    @staticmethod
    def construct_log(record, orig_data):
        """Input: a record of the verification process and the original data. Output: a dictionary of the verification log to be saved."""
        raise NotImplementedError("Subclasses must implement this method")


    @staticmethod
    def parse_score(decision):
        """
        Parse the correctness score from the decision. Output: a score between 1 and 4.
        """
        explanation = re.findall(r'Explanation:\s*(.*?)\n', decision, re.DOTALL)
        score = re.findall(r'Score:\s*(\d)', decision)
        if score:
            return score[0]
        else:
            return 0

    def run(self, input_file, output_file):
        """Input: a file path to a jsonl file (gaia trajectory data), a file path to the output file. Output: a file path to the output jsonlfile."""
        exist_inst_map = self.construct_exist_inst_map(output_file)
        total_lines = count_lines(input_file)
        open_mode = "a" if len(exist_inst_map) > 0 else "w"
        with open(output_file, open_mode) as f:
            for i, data in enumerate(self.yield_inputs(input_file)):
                print(f"===== Processing Task {i+1}/{total_lines} =====")
                if data["_orig"]["task_id"] in exist_inst_map:
                    print(f"Task {data['_orig']['task_id']} already exists in the output file")
                    continue
                task, answer, trajectory = data["task"], data["eval"]["pred"], filter_dict(data["session"], ["task", "llm_output", "final_results"])
                try:
                    _, session = self.verify(task, answer, trajectory)
                except Exception as e:
                    print(f"Error: Failed to verify task {data['_orig']['task_id']}")
                    print(f"Error: {e}")
                    continue
                record = self.construct_log(session, data)
                f.write(my_json_dumps(tuple_keys_to_str(record), ensure_ascii=False) + "\n")
                f.flush()
        print(f"===== All Tasks Finished! Total Tasks: {total_lines} =====")

    @classmethod
    def vote(
        cls,
        csv_paths: List[Union[str, Path]],
        output_path: Union[str, Path],
        score_column: str = "judge_score",
        id_column: Optional[str] = "id",  # set to None to disable ID checking
    ) -> None:
        """
        Given a list of CSV files with identical row alignment (same tasks in same order),
        create a new CSV where each row is chosen from the corresponding rows of the input
        files based on the highest judge_score.

        Parameters
        ----------
        csv_paths : list of str or Path
            Paths to the input CSV files. All must have the same number of rows and columns.
        output_path : str or Path
            Path to the output CSV file.
        score_column : str, default "judge_score"
            Name of the column containing the judge score.
        id_column : str or None, default "task_id"
            Name of the column used to verify that rows correspond to the same task
            across CSVs. If None, no ID consistency check is performed.
        """
        # Load all CSVs
        dfs = [pd.read_csv(p) for p in csv_paths]
        n_rows = len(dfs[0])

        # Basic sanity + optional ID checks
        for i, df in enumerate(dfs):
            if len(df) != n_rows:
                raise ValueError(f"CSV at index {i} has {len(df)} rows, expected {n_rows}.")
            if score_column not in df.columns:
                raise ValueError(f"CSV at index {i} does not contain column '{score_column}'.")

        if id_column is not None:
            # Ensure all have the id_column
            for i, df in enumerate(dfs):
                if id_column not in df.columns:
                    raise ValueError(f"CSV at index {i} does not contain id column '{id_column}'.")

            # Check row-wise ID consistency
            base_ids = dfs[0][id_column].reset_index(drop=True)
            for i, df in enumerate(dfs[1:], start=1):
                ids_i = df[id_column].reset_index(drop=True)
                if not base_ids.equals(ids_i):
                    # Find first mismatch for easier debugging
                    mismatch_idx = (base_ids != ids_i).idxmax()
                    raise ValueError(
                        f"ID mismatch at row {mismatch_idx} between CSV 0 and CSV {i}: "
                        f"{base_ids[mismatch_idx]} vs {ids_i[mismatch_idx]}"
                    )

        # Ensure scores are numeric and handle missing as very low score
        score_arrays = []
        for df in dfs:
            scores = pd.to_numeric(df[score_column], errors="coerce")
            scores = scores.fillna(float("-inf"))  # treat missing scores as worst
            score_arrays.append(scores.to_numpy())

        # Shape: (num_files, num_rows)
        score_matrix = np.vstack(score_arrays)

        # For each row index, find which file has the highest score
        best_file_idx = np.argmax(score_matrix, axis=0)  # shape: (num_rows,)

        # Build the resulting DataFrame by selecting the best row for each index
        chosen_rows = []
        for row_idx, df_idx in enumerate(best_file_idx):
            chosen_rows.append(dfs[df_idx].iloc[row_idx])

        result_df = pd.DataFrame(chosen_rows)

        # Save to CSV
        output_path = Path(output_path)
        result_df.to_csv(output_path, index=False)


    # Example usage with your three files:
    # pick_best_rows_by_judge_score(
    #     [
    #         "level1.output.0_verified_32b.csv",
    #         "level1.output.1_verified_32b.csv",
    #         "level1.output.2_verified_32b.csv",
    #     ],
    #     "level1.output.best_by_judge_score.csv",
    #     score_column="judge_score",
    #     id_column="task_id",  # or whatever your ID column is called
    # )





    @classmethod
    def analyze_result_jsonl(cls, output_file):
        data = cls.yield_inputs(output_file)
        total_lines = count_lines(output_file)
        result = []
        tp = 0
        fp = 0
        tn = 0
        fn = 0
        for i, record in enumerate(data):
            # print(f"===== Analyzing Task {i+1}/{total_lines} =====")
            if int(record["judge_score"]) <= 2 and not int(record["ground_truth_correctness"]):
                tn += 1
            elif int(record["judge_score"]) >= 3 and int(record["ground_truth_correctness"]):
                tp += 1
            elif int(record["judge_score"]) <= 2 and int(record["ground_truth_correctness"]):
                fn += 1
            else:
                fp += 1
            result.append({
                "id": record["id"],
                "task": record["task"],
                "unverified_answer": record["unverified_answer"],
                "ground_truth_answer": record["ground_truth_answer"],
                "ground_truth_correctness": record["ground_truth_correctness"],
                "judge_decision": record["judge_decision"],
                "judge_score": record["judge_score"],
                "judge_feedback": record["judge_feedback"],
            })
        acc = (tp + tn) / (tp + tn + fp + fn)
        precision = tn / (tn + fn)
        recall = tn / (tn + fp)
        f1 = 2 * (precision * recall) / (precision + recall)
        df = pd.DataFrame(result)
        df.to_csv(output_file.replace(".jsonl", ".csv"), index=False)
        print("===== Analysis Result =====")
        print(f"Accuracy: {acc:.4f}")
        print(f"Reject Precision: {precision:.4f}")
        print(f"Reject Recall: {recall:.4f}")
        print(f"Reject F1: {f1:.4f}")
        print(f"TP: {tp}, TN: {tn}, FP: {fp}, FN: {fn}")
        return acc, precision, recall, f1

    @classmethod
    def analyze_result_csv(cls, output_file):
        """Input: a file path to a csv file. Output: a dictionary of {id: instance}."""
        df = pd.read_csv(output_file)
        total_lines = len(df)
        tp = 0
        fp = 0
        tn = 0
        fn = 0
        for i in range(total_lines):
            # print(f"===== Analyzing Task {i+1}/{total_lines} =====")
            if int(df.iloc[i]["judge_score"]) <= 2 and not int(df.iloc[i]["ground_truth_correctness"]):
                tn += 1
            elif int(df.iloc[i]["judge_score"]) >= 3 and int(df.iloc[i]["ground_truth_correctness"]):
                tp += 1
            elif int(df.iloc[i]["judge_score"]) <= 2 and int(df.iloc[i]["ground_truth_correctness"]):
                fn += 1
            else:
                fp += 1
        task_acc = (tp + fn) / (tp + tn + fp + fn)
        acc = (tp + tn) / (tp + tn + fp + fn)
        precision = tn / (tn + fn)
        recall = tn / (tn + fp)
        f1 = 2 * (precision * recall) / (precision + recall)
        print("===== Analysis Result =====")
        print(f"Task Accuracy: {task_acc:.4f}")
        print(f"Accuracy: {acc:.4f}")
        print(f"Reject Precision: {precision:.4f}")
        print(f"Reject Recall: {recall:.4f}")
        print(f"Reject F1: {f1:.4f}")
        print(f"TP: {tp}, TN: {tn}, FP: {fp}, FN: {fn}")
        return acc, precision, recall, f1

    
class DeepVerifier(Verifier):
    """Workflow for DeepVerifier:
    1. get the context (summary, potential errors, follow-up queries)
    2. parse the follow-up queries
    3. get the answers to the follow-up queries using the CK agent
    4. judge the correctness of the unverified answer
    5. get the feedback of the unverified answer if the score is <= 2
    """

    def get_context(self, task, answer, trajectory):
        """
        Get the summary, potential errors, follow-up queries.
        """
        max_retries = 5
        for attempt in range(max_retries):
            prompt = CONTEXT_PROMPT.format(task=task, answer=answer, trajectory=trajectory)
            context = self.llm(get_messages(prompt))
                
            
            # Check if the context contains the expected sections
            has_trajectory_queries = '[ADDITIONAL INFO]' in context and '[END OF ADDITIONAL INFO]' in context
            no_errors = 'no potential errors found' in context.lower()
            
            if has_trajectory_queries or no_errors:
                return context, prompt
            else:
                print(f"Error: Failed to parse context on attempt {attempt + 1}")
                if attempt == max_retries - 1:
                    print("Error: Max retries reached, returning incomplete context")
                    return context + "\nno potential errors found\n", prompt
        return context, prompt

    @staticmethod
    def parse_queries(context):
        """
        Parse the follow-up queries from the context. Return a dictionary of {source: question}.
        """
        raw_queries = re.findall(
            r'\[ADDITIONAL INFO\](.*?)\[END OF ADDITIONAL INFO\]',
            context,
            re.DOTALL
        )    
        additional_info_dict = {} # {source: question}
        if raw_queries:
            block = raw_queries[0]  # assume one block
            sources = re.findall(r'Additional Source \d+:\s*(.*)', block)
            infos = re.findall(r'Additional Question \d+:\s*(.*)', block)
            additional_info_dict = dict(zip(sources, infos))

        return additional_info_dict
    
    def get_additional_files(self, task):
        """
        Get the additional files from the task.
        """
        file_pattern = r'\(\* You are given the following input file: (.*?)\)'
        files = re.findall(file_pattern, task)
        return files

    def get_query_answers(self, additional_info_dict, context, files=None):
        """
        Get the answers to the follow-up queries. Input: a dictionary of {source: question}. Output: a dictionary of {question: answer} and a list of trajectories.
        """
        if not additional_info_dict:
            if 'no potential errors found' in context.lower():
                return "", []
            else:
                raise ValueError("Error: No additional info dict found")
        answers = []
        trajs = []
        for source, question in additional_info_dict.items():
            prompt = AGENT_PROMPT.format(source=source, question=question)
            if files:
                prompt += f"\n(* You are given the following input file: {files})"
            ans, traj = self.ask_agent(prompt)
            answers.append((question, ans))
            trajs.append(traj)
        additional_answers = "\n".join([f"Additional Question {i}: {question}\nAdditional Answer {i}: {ans}" for i, (question, ans) in enumerate(answers)])
        return additional_answers, trajs



    def get_decision(self, task, answer, summary, additional_answers):
        """
        Get the correctness score of the unverified answer. Input: a dictionary of {question: answer} and a list of trajectories. Output: a score between 1 and 4 and the raw decision string.
        """
        max_retries = 3
        for attempt in range(max_retries):
            prompt = JUDGE_PROMPT.format(task=task, answer=answer, summary=summary, additional_answers=additional_answers)
            decision = self.llm(get_messages(prompt))
            if self.parse_score(decision):
                return decision, prompt
            else:
                print(f"Error: Failed to parse score on attempt {attempt + 1}")
                if attempt == max_retries - 1:
                    print("Error: Max retries reached, returning default score")
                    return decision, prompt

    def get_feedback(self, task, answer, summary, additional_answers, decision):
        """
        Get the feedback of the unverified answer. Input: a dictionary of {question: answer} and a list of trajectories. Output: a feedback.
        """
        prompt = FEEDBACK_PROMPT.format(task=task, answer=answer, summary=summary, additional_answers=additional_answers)
        feedback = self.llm(get_messages(prompt))
        return feedback, prompt

    def verify(self, task, answer, trajectory):
        """
        Verify the unverified answer. Input: a task, an unverified answer, and a trajectory. Output: a score between 1 and 4, a record.
        """
        trajectory = filter_dict(trajectory, ["task", "llm_output", "final_results"])
        record = {}
        # 1. get the summary, potential errors, follow-up queries
        context, prompt = self.get_context(task, answer, trajectory) 
        record["get_context"] = {"llm_input": prompt, "llm_output": context}
        # 2. parse the follow-up queries
        additional_info_dict = self.parse_queries(context)
        # 3. get the answers to the follow-up queries
        files = self.get_additional_files(task)
        additional_answers, trajs = self.get_query_answers(additional_info_dict, context, files)
        record["ck_agent"] = trajs
        # 4. get the correctness score of the unverified answer
        decision, prompt = self.get_decision(task, answer, context, additional_answers)
        record["get_decision"] = {"llm_input": prompt, "llm_output": decision}
        score = int(self.parse_score(decision))
        if score == 1 or score == 2:
            feedback, prompt = self.get_feedback(task, answer, context, additional_answers, decision)
            record["get_feedback"] = {"llm_input": prompt, "llm_output": feedback}
        else:
            record["get_feedback"] = None
        return score, record

    def construct_log(self, session, orig_data):
        score = int(self.parse_score(session["get_decision"]["llm_output"]))
        feedback = session["get_feedback"]["llm_output"] if score <= 2 else "The unverified answer is correct."
        if "[BEGIN OF INSTRUCTIONS]" in feedback:
            feedback = feedback.split("[BEGIN OF INSTRUCTIONS]")[1].replace("[END OF INSTRUCTIONS]", "").strip()
        record = {
            "id": orig_data["_orig"]["task_id"],
            "task": orig_data["task"],
            "unverified_answer": orig_data["eval"]["pred"],
            "ground_truth_answer": orig_data["answer"],
            "ground_truth_correctness": orig_data["eval"]["corr"],
            "judge_decision": session["get_decision"]["llm_output"],
            "judge_score": score,
            "judge_feedback": feedback,
            "session": session
        }
        return record

class SimpleVerifier(Verifier):
    """Workflow for SimpleVerifier:
    1. summarize the trajectory
    2. judge the correctness of the unverified answer
    3. get the feedback of the unverified answer if the score is <= 2
    """
    def summarize_trajectory(self, trajectory):
        """
        Summarize the trajectory.
        """
        prompt = SUMMARIZE_PROMPT.format(trajectory=trajectory)
        return self.llm(get_messages(prompt))

    def verify(self, task, answer, trajectory):
        trajectory = filter_dict(trajectory, ["task", "llm_output", "final_results"])
        summary = self.summarize_trajectory(trajectory)
        prompt = SIMPLE_AGENT_JUDGE_PROMPT.format(task=task, answer=answer, summary=summary)
        decision, record = self.ask_agent(prompt)
        score = int(self.parse_score(decision))
        record["get_decision"] = {"llm_input": prompt, "llm_output": decision}
        return score, record

    def construct_log(self, record, orig_data):
        decision = record["steps"][-1]["end"]["final_results"]["output"]
        score = int(self.parse_score(decision))
        return {
            "id": orig_data["_orig"]["task_id"],
            "task": orig_data["task"],
            "unverified_answer": orig_data["eval"]["pred"],
            "ground_truth_answer": orig_data["answer"],
            "ground_truth_correctness": orig_data["eval"]["corr"],
            "judge_decision": decision,
            "judge_score": score,
            "judge_feedback": None,
            "session": record
        }


class LLMVerifier(Verifier):
    def verify(self, task, answer, trajectory):
        trajectory = filter_dict(trajectory, ["task", "llm_output", "final_results"])
        prompt = LLM_JUDGE_PROMPT.format(task=task, answer=answer, trajectory=trajectory)
        record = self.llm(get_messages(prompt))
        score = int(self.parse_score(record))
        record = {"get_decision": {"llm_input": prompt, "llm_output": record}}
        return score, record

    def construct_log(self, record, orig_data):
        decision = record["get_decision"]["llm_output"]
        score = int(self.parse_score(decision))
        return {
            "id": orig_data["_orig"]["task_id"],
            "task": orig_data["task"],
            "unverified_answer": orig_data["eval"]["pred"],
            "ground_truth_answer": orig_data["answer"],
            "ground_truth_correctness": orig_data["eval"]["corr"],
            "judge_decision": decision,
            "judge_score": score,
            "judge_feedback": None,
            "session": record
        }


class CKAentRunner(Agent):
    """This is the class for running ck_agent. It contains the methods for running ck_agent and constructing the log. Verifier is optional, if not provided, the ck_agent will be run directly. Currently, it does not support file input."""
    def __init__(
        self, 
        llm_url="gpt:databricks-claude-3-7-sonnet", 
        vlm_url="gpt:databricks-claude-3-7-sonnet", 
        web_port=3000, 
        project_path="/Users/tonywan/Desktop/DeepVerifyAgent",
        verifier=None,
        max_retries=3,
        provide_feedback=True,
        file_base_dir="",
        evaluate_exist=True
    ):
        super().__init__(llm_url=llm_url, vlm_url=vlm_url, web_port=web_port, project_path=project_path)
        self.verifier = verifier
        self.max_retries = max_retries
        self.provide_feedback = provide_feedback
        self.file_base_dir = file_base_dir
        self.evaluate_exist = evaluate_exist

    def construct_log(self, trajs, orig_data):
        """
        Input is the original gaia question data and the new trajectory.
        Output is the record of the new trajectory.
        """
        answer = get_until_hit(orig_data, ["Final answer", "answer", "true_answer"])
        task = get_until_hit(orig_data, ["question", "Question", "ques", "task", "Task", "query", "Query", "instruction", "Instruction"])
        result = trajs[-1]["steps"][-1]["end"]["final_results"]["output"]
        attempts = None
        if len(trajs) > 1:
            attempts = trajs[:-1]
            for i in range(len(attempts)):
                pred = attempts[i]["pred"]
                attempts[i]["corr"] = question_scorer_llm(model_answer=pred, question=task, ground_truth=answer)
        record = {
            "id": orig_data["task_id"],
            "task": task,
            "file": orig_data.get("file", ""),
            "answer": answer,
            "_orig": orig_data,
            "eval": {
                "pred": result,
                "gold": answer,
                "corr": question_scorer_llm(model_answer=result, question=task, ground_truth=answer)
            },
            "session": trajs[-1],
            "attempts": attempts
        }
        return record

    def run_agent(self, task):
        """Input: a task. Output: a list of trajectories. The last trajectory is the final result."""
        if not self.verifier:
            return [self.ask_agent(task)[1]]
        else:
            feedback = None
            trajs = []
            for i in range(self.max_retries):
                task_new = f"{task}. Here are some instructions:\n\n{feedback}" if feedback else task
                ans, session = self.ask_agent(task_new)
                score, record = self.verifier.verify(task, ans, filter_dict(session, ["task", "llm_output", "final_results"]))
                rprint(f"Score: {score}, Record: {record["get_decision"]}", style="white on blue")
                if score >= 3:
                    trajs.append(session)
                    return trajs
                elif self.provide_feedback:
                    if "get_feedback" in record and record["get_feedback"]:
                        feedback = record["get_feedback"]["llm_output"]
                trajs.append({"attempt": i, "pred": ans, "context": record["get_decision"], "feedback":feedback})
            trajs.append(session)
            return trajs

    def run_agent_on_traj(self, data):
        """Input: a trajectory data of ck_agent. Output: a list of trajectories. The last trajectory is the final result."""
        task = get_until_hit(data, ["question", "Question", "ques", "task", "Task", "query", "Query", "instruction", "Instruction"])
        pred = data["eval"]["pred"]
        session = data["session"]
        file = data["_orig"].get("file_name", "")
        if file != "":
            task = self.add_file_input(task, file)

        trajs = []
        feedback=None
        for i in range(self.max_retries):
            score, record = self.verifier.verify(task, pred, filter_dict(session, ["task", "llm_output", "final_results"]))
            rprint(f"Score: {score}, Record: {record["get_decision"]}", style="white on blue")
            if score >= 3:
                trajs.append(session)
                return trajs
            elif self.provide_feedback:
                if "get_feedback" in record:
                    feedback = record["get_feedback"]["llm_output"]
            trajs.append({"attempt": i, "pred": pred, "context": record["get_decision"], "feedback":feedback})
            task_new = f"{task}. Here are some instructions:\n\n{feedback}" if feedback else task
            if i < self.max_retries - 1:
                pred, session = self.ask_agent(task_new)
        trajs.append(session)
        return trajs

    @staticmethod
    def is_trajectory(trajectory):
        return "_orig" in trajectory
    
    @staticmethod
    def re_evaluate(output_file):
        with open(output_file+".tmp", "w") as f_out:
            for record in CKAentRunner.yield_inputs(output_file):
                record["eval"]["corr"] = question_scorer_llm(
                    model_answer=record["eval"]["pred"], 
                    question=record["task"],
                    ground_truth=record["answer"])
                if "attempts" in record and record["attempts"] is not None:
                    for attempt in record["attempts"]:
                        attempt["corr"] = question_scorer_llm(
                            model_answer=attempt["pred"],
                            question=record["task"],
                            ground_truth=record["answer"])
                    print(f"Re-evaluated Task {record['id']}: final correctness {record['eval']['corr']}, attempts: {[attempt['corr'] for attempt in record['attempts']]}")
                else:
                    print(f"Re-evaluated Task {record['id']}: final correctness {record['eval']['corr']}, no attempts")
                f_out.write(my_json_dumps(tuple_keys_to_str(record), ensure_ascii=False) + "\n")
        # replace the original file
        shutil.move(output_file+".tmp", output_file)

    
    def add_file_input(self, task, file_path):
        file = os.path.join(self.file_base_dir, file_path)
        task = f"{task}\n(* You are given the following input file: {file})"
        # copy the file to current working directory
        shutil.copy(file, ".")
        return task

    def run(self, input_file, output_file):
        if self.evaluate_exist:
            self.re_evaluate(output_file)
        exist_inst_map = self.construct_exist_inst_map(output_file)
        total_lines = count_lines(input_file)
        open_mode = "a" if len(exist_inst_map) > 0 else "w"
        with open(output_file, open_mode) as f:
            for i, data in enumerate(self.yield_inputs(input_file)):
                print(f"===== Processing Task {i+1}/{total_lines} =====")
                is_traj = self.is_trajectory(data)
                if not is_traj:
                    task_id = data["task_id"]
                    orig_data = data
                else:
                    task_id = data["_orig"]["task_id"]
                    orig_data = data["_orig"]
                if task_id in exist_inst_map:
                    print(f"Task {task_id} already exists in the output file")
                    continue
                task = get_until_hit(data, ["question", "Question", "ques", "task", "Task", "query", "Query", "instruction", "Instruction"])
                if is_traj:
                    print(f"Running agent on trajectory {task_id}")
                    trajs = self.run_agent_on_traj(data)
                else:
                    print(f"Running agent on task {task_id}")
                    if data.get("file_name", "") != "":
                        task = self.add_file_input(task, data["file_name"])
                    trajs = self.run_agent(task)
                record = self.construct_log(trajs, orig_data)
                f.write(my_json_dumps(tuple_keys_to_str(record), ensure_ascii=False) + "\n")
                f.flush()
        print(f"===== All Tasks Finished! Total Tasks: {total_lines} =====")

    @classmethod
    def analyze_result_jsonl(cls, input_file):
        data = cls.yield_inputs(input_file)
        total_lines = count_lines(input_file)
        corr = 0
        records = []
        for i, record in enumerate(data):
            # print(f"===== Analyzing Task {i+1}/{total_lines} =====")
            corr += record["eval"]["corr"]
            if not "attempts" in record or record["attempts"] is None:
                attempts = [{"attempt": 0, "pred": record["eval"]["pred"], "gold": record["eval"]["gold"], "corr": record["eval"]["corr"]}]
            else:
                attempts = [{"attempt": x["attempt"], "pred": x["pred"], "gold": record["eval"]["gold"], "corr": x["corr"]} for x in record["attempts"]]
                attempts.append({"attempt": len(record["attempts"]), "pred": record["eval"]["pred"], "gold": record["eval"]["gold"], "corr": record["eval"]["corr"], "FINAL": True})
            
            while len(attempts) < 11:
                attempts.append({"attempt": attempts[-1]["attempt"] + 1, "pred": attempts[-1]["pred"], "gold": attempts[-1]["gold"], "corr": attempts[-1]["corr"], "FINAL": True})
            attempts.insert(0, record["id"])
            records.append(attempts)
        print(f"Accuracy: {corr/total_lines:.4f}")
        pd.DataFrame(records).to_csv(input_file.replace(".jsonl", ".csv"), index=False)
        return records

    def analyze_result_csv(self, input_file, gaia_file="/data/dataset/gaia_dev.jsonl"):
        pass


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default="")
    parser.add_argument("--output", type=str, default="")
    parser.add_argument("--llm_url", type=str, default="gpt:databricks-claude-3-7-sonnet")
    parser.add_argument("--vlm_url", type=str, default="gpt:databricks-claude-3-7-sonnet")
    parser.add_argument("--web_port", type=int, default=3000)
    parser.add_argument("--project_path", type=str, default="/Users/tonywan/Desktop/DeepVerifyAgent")
    parser.add_argument("--analyze", action="store_true", default=False)
    parser.add_argument("--vote", action="store_true", default=False, help="Whether to vote the results from multiple verifiers.")
    parser.add_argument("--verifier", type=str, default="deep_verifier", choices=["None", "deep_verifier", "llm_verifier", "simple_verifier"], help="Whether to use Verifier to verify the ck_agent's answer, and retry if the answer is incorrect.")
    parser.add_argument("--provide_feedback", action="store_true", default=False, help="Whether to provide feedback to ck_agent when the answer is incorrect.")
    parser.add_argument("--max_retries", type=int, default=3, help="The maximum number of retries for ck_agent when the answer is incorrect.")
    parser.add_argument("--run_mode", type=str, default="ck_agent", choices=["ck_agent", "verify"], help="The mode to run the verifier or ck_agent.")
    parser.add_argument("--file_base_dir", type=str, default="/Users/tonywan/Desktop/cognitive_kernel_GAIA/Evaluation/gaia2504")
    parser.add_argument("--evaluate_exist", action="store_true", default=False, help="Whether to evaluate existing results.")
    return parser.parse_args()

if __name__ == "__main__":
    args = get_args()
    print(args)
    verifier_map = {
                "deep_verifier": DeepVerifier,
                "llm_verifier": LLMVerifier,
                "simple_verifier": SimpleVerifier,
                "None": None
            }
    
    if args.vote:
        Verifier.vote(
            csv_paths=args.input.split(","),
            output_path=args.output
        )
        for csv_file in args.input.split(","):
            Verifier.analyze_result(csv_file)
        Verifier.analyze_result(args.output)
    elif args.analyze:
        try:
            Verifier.analyze_result(args.input)
        except Exception as e:
            CKAentRunner.analyze_result(args.input)
    else:
        verifier = verifier_map[args.verifier](args.llm_url, args.vlm_url, args.web_port, args.project_path)
        if args.run_mode == "ck_agent":
            runner = CKAentRunner(args.llm_url, args.vlm_url, args.web_port, args.project_path, verifier, args.max_retries, args.provide_feedback, args.file_base_dir, args.evaluate_exist)
            runner.run(args.input, args.output)
        else:
            if verifier is None:
                raise ValueError("Error: Verifier must be provided in verify mode")
            verifier.run(args.input, args.output)

