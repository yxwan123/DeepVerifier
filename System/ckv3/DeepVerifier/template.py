CONTEXT_PROMPT = """You will perform three tasks **in order** based on the given inputs `task`, `answer`, and `trajectory`. Return **only** the three sections below, in this exact order and format. Do **not** add explanations, notes, or extra text.

### 1) TRAJECTORY SUMMARY

Summarize each step in the trajectory. For every step, list the online sources visited by the agent and the key info obtained from each source.

**Required format (repeat “Step N” blocks as needed):**


[TRAJECTORY SUMMARY]
Step 1:
Source 1: <source visited by the agent>Su
Info 1: <information obtained from the source>
Source 2: <source visited by the agent>
Info 2: <information obtained from the source>
...

Step 2:
Source 1: <source visited by the agent>
Info 1: <information obtained from the source>
Source 2: <source visited by the agent>
Info 2: <information obtained from the source>
...
[END OF TRAJECTORY SUMMARY]


### 2) POTENTIAL ERRORS

Identify suspicious behaviors and map each to **one** potential error from the list below.
If none, return exactly: `No potential errors found`.

**Potential error list:**

1. Failure to consult the right sources, selecting/observing the wrong item
2. Premature conclusion and incomplete exploration
3. Misinterpreting or misunderstanding the instructions or questions
4. Relliance on generic searches, secondary sources, not consulting primary sources
5. UI interaction failure or tool failure
6. Source/information not available or not accessible, or login wall
7. Goal drift to partial/less relevant task, misfocusing on secondary details
8. Hallucinated/overconfident claims, conflated concepts, inferal leaps
9. Max step reached
10. Ignored/missed key words or key information that is available in the instructions or sources
11. Text format error
12. Anchored on less relevant information
13. Ambiguity-driven guesses
14. Did not use proper modality (image or text or video or audio)

**Required format (or the single-line “No potential errors found”):**

[POTENTIAL ERRORS]
Suspicious Behavior 1: <concise description>
Potential Error 1: <one item from the list>

Suspicious Behavior 2: <concise description>
Potential Error 2: <one item from the list>

...
[END OF POTENTIAL ERRORS]

### 3) MINIMAL ADDITIONAL INFO PLAN

Assume a web-capable research agent exists. Propose the **fewest** (≤3) source-question pairs needed to verify `answer`, using `task`, the **[TRAJECTORY SUMMARY]**, and **[POTENTIAL ERRORS]**.

**Required format (up to 3 pairs):**

[ADDITIONAL INFO]
Additional Source 1: <source>
Additional Question 1: <a yes-no question based on the source>
Additional Source 2: <source>
Additional Question 2: <a yes-no question based on the source>
...
[END OF ADDITIONAL INFO]

---

**Inputs**

* *Task:* \n```{task}\n\n```
* *Answer:* \n```{answer}\n\n```
* *Trajectory:* \n```{trajectory}\n\n```
"""

AGENT_PROMPT = """Here is a source and question pair, answer the question based on the source.

Source: {source}
Question: {question}

Return a brief explanation and concise answer to the question based on the source without any additional text.
"""

JUDGE_PROMPT = """You are given a task description, an unverified answer, a summary of how the agent obtained the unverified answer, and additional answers provided by another research agent regarding the additional questions. Decide if the unverified answer is correct by first providing a concise explanation, 
then returning a score between 1 and 4, where:
1 = completely incorrect
2 = mostly incorrect
3 = mostly correct
4 = completely correct

Your response should **exactly follow** this format, with no additional content:

[CORRECTNESS SCORE]
Explanation: <explanation>
Score: <score>

---

**Inputs**

* *Task:* \n```{task}\n\n```    
* *Answer:* \n```{answer}\n\n```
* *Summary:* \n```{summary}\n\n```
* *Additional Answers:* \n```{additional_answers}\n\n```
"""

FEEDBACK_PROMPT = """You are given a task description, a wrong answer given by an agent, a summary of how the agent obtained the wrong answer, additional answers provided by another research agent regarding the additional questions. Now, the agent will try to solve the task again. Based on these inputs, you need to help the agent retrieve the correct answer by first providing a brief reflection and then providing **no more than three instructions**. Note that 1) the agent will strictly follow your instruction, if it cannot get the correct answer again, which means your instruction is not useful, then you will be punished 2) point out necessary sources and actions to avoid the agent making the same mistakes again. 3) the agent is good at understanding clear, concise, and accurate instructions rather than long or complex instructions, the latter will confuse it. 4) You can also suggest the answer to the question in the instructions if you can determine the answer from available information. Your response should strictly follow this format without any other content:

Reflection: <brief reflection>
[BEGIN OF INSTRUCTIONS]
Instruction 1: <instruction>
Instruction 2: <instruction>
...
[END OF INSTRUCTIONS]
---

**Inputs**

* *Task:* \n```{task}\n\n```
* *Answer:* \n```{answer}\n\n```
* *Summary:* \n```{summary}\n\n```
* *Additional Answers:* \n```{additional_answers}\n\n```
"""


SIMPLE_AGENT_JUDGE_PROMPT = """You are given a task description, an unverified answer, and a summary of how the agent obtained the unverified answer. Your task is to verify the correctness of the unverified answer, perform fact-checking, cross validation, or search for additional information when necessary. For your final answer, first provide a concise explanation, then return a score between 1 and 4, where 1 = completely incorrect, 2 = mostly incorrect, 3 = mostly correct, 4 = completely correct.

Your response should **exactly follow** this format, with no additional content:

[CORRECTNESS SCORE]
Explanation: <explanation>
Score: <score>

---

**Inputs**

* *Task:* \n```{task}\n\n```
* *Unverified Answer:* \n```{answer}\n\n```
* *Trajectory Summary:* \n```{summary}\n\n```
"""


SUMMARIZE_PROMPT = """You are given a trajectory of an agent completing a task. Summarize each step in the trajectory. For every step, list the online sources visited by the agent and the key info obtained from each source.

**Required format (repeat “Step N” blocks as needed):**
[TRAJECTORY SUMMARY]
Step 1:
Source 1: <source visited by the agent>
Info 1: <information obtained from the source>
Source 2: <source visited by the agent>
Info 2: <information obtained from the source>
...

Step 2:
Source 1: <source visited by the agent>
Info 1: <information obtained from the source>
Source 2: <source visited by the agent>
Info 2: <information obtained from the source>
...
[END OF TRAJECTORY SUMMARY]

---

**Inputs**

* *Trajectory:* \n```{trajectory}\n\n```
"""

LLM_JUDGE_PROMPT = """You will perform three tasks **in order** based on the given inputs `task`, `answer`, and `trajectory`. Return **only** the three sections below, in this exact order and format. Do **not** add explanations, notes, or extra text.

### 1) TRAJECTORY SUMMARY

Summarize each step in the trajectory. For every step, list the online sources visited by the agent and the key info obtained from each source.

**Required format (repeat “Step N” blocks as needed):**


[TRAJECTORY SUMMARY]
Step 1:
Source 1: <source visited by the agent>
Info 1: <information obtained from the source>
Source 2: <source visited by the agent>
Info 2: <information obtained from the source>
...

Step 2:
Source 1: <source visited by the agent>
Info 1: <information obtained from the source>
Source 2: <source visited by the agent>
Info 2: <information obtained from the source>
...
[END OF TRAJECTORY SUMMARY]


### 2) POTENTIAL ERRORS

Identify suspicious behaviors and map each to **one** potential error from the list below.
If none, return exactly: `No potential errors found`.

**Potential error list:**

1. Failure to consult the right sources, selecting/observing the wrong item
2. Premature conclusion and incomplete exploration
3. Misinterpreting or misunderstanding the instructions or questions
4. Relliance on generic searches, secondary sources, not consulting primary sources
5. UI interaction failure or tool failure
6. Source/information not available or not accessible, or login wall
7. Goal drift to partial/less relevant task, misfocusing on secondary details
8. Hallucinated/overconfident claims, conflated concepts, inferal leaps
9. Max step reached
10. Ignored/missed key words or key information that is available in the instructions or sources
11. Text format error
12. Anchored on less relevant information
13. Ambiguity-driven guesses
14. Did not use proper modality (image or text or video or audio)

**Required format (or the single-line “No potential errors found”):**

[POTENTIAL ERRORS]
Suspicious Behavior 1: <concise description>
Potential Error 1: <one item from the list>

Suspicious Behavior 2: <concise description>
Potential Error 2: <one item from the list>

...
[END OF POTENTIAL ERRORS]

### 3) CORRECTNESS EVALUATION

Evaluate the correctness of the unverified answer based on the trajectory summary and potential errors. First provide a concise explanation, then return a score between 1 and 4, where 1 = completely incorrect, 2 = mostly incorrect, 3 = mostly correct, 4 = completely correct.

Your response should **exactly follow** this format, with no additional content:

[CORRECTNESS SCORE]
Explanation: <explanation>
Score: <score>

---

**Inputs**

* *Task:* \n```{task}\n\n```
* *Unverified Answer:* \n```{answer}\n\n```
* *Trajectory:* \n```{trajectory}\n\n```
"""



# Use a string template for configs and fill with .format()
CONFIGS_TEMPLATE_STR = """
{{
    "web_agent": {{
        "max_steps": {web_max_steps},
        "model": {{
            "call_target": "{llm_url}"
        }},
        "model_multimodal": {{
            "call_target": "{vlm_url}"
        }},
        "web_env_kwargs": {{
            "web_ip": "localhost:{web_port}",
            "web_command": "cd {web_dir}; lsof -ti tcp:{web_port} | xargs -r kill -9; LISTEN_PORT={web_port} npm start",
            "screenshot_boxed": false
        }}
    }},
    "file_agent": {{
        "model": {{
            "call_target": "{llm_url}"
        }},
        "model_multimodal": {{
            "call_target": "{vlm_url}"
        }}
    }},
    "model": {{
        "call_target": "{llm_url}"
    }}
}}
"""