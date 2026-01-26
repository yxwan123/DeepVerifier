# Example Analyze: ./verify.sh analyze ../ck_outputs/GAIA_web_out_0_part0_verified.jsonl
# Example Verify: ./verify.sh 0 [mode]
# Interactive mode: ./verify.sh
cd ../System

if [ -z "$1" ]; then
    read -p "Enter the mode [analyze | verify | ck_agent ]: " RUN_MODE
    # if the input is a numer then read the run mode, else read the input file
    if [[ "$RUN_MODE" == "analyze" ]]; then
        read -p "Enter the input file (jsonl or csv): " input_file
    else
        read -p "Enter the run id: " RUN_ID
        read -p "Enter the input file: " input_file
        read -p "Enter the onput file: " output_file
    fi
else 
    if ! [[ "$1" == "analyze" ]]; then
        RUN_ID=$1
        # Check if RUN_ID is an integer
        if ! [[ $RUN_ID =~ ^[0-9]+$ ]]; then
            echo "Error: RUN_ID must be an integer"
            exit 1
        fi
    fi
fi
    

if [[ "$1" == "analyze" || "$RUN_MODE" == "analyze" ]]; then 
    if [ -z "$input_file" ]; then
        if [ -z "$2" ]; then
            read -p "Enter the input file (jsonl or csv): " input_file
        else
            input_file=$2
        fi
    fi
    python -m ckv3.DeepVerifier.verifier --analyze --input $input_file
    exit 0
fi


if [ -z "$RUN_MODE" ]; then
    if [ -z "$2" ]; then
        RUN_MODE="ck_agent"
    else
        RUN_MODE=$2
    fi
fi


# default_input=../data/dataset/browse_comp_100_part$RUN_ID
# default_output=../data/dataset/browse_comp_100_part$RUN_ID\_verified.jsonl

# default_input=../data/dataset/gaia_dev_part$RUN_ID
# default_output=../ck_outputs/gaia_dev_part$RUN_ID\_3.7_deep.jsonl

default_input=../data/dataset/gaia_dev.jsonl
default_output=../ck_outputs/gaia_dev_3.7_deep_1.jsonl

if [ -z "$input_file" ]; then
    input_file=$default_input
    output_file=$default_output
fi

python -m ckv3.DeepVerifier.verifier \
    --input $input_file \
    --output $output_file \
    --llm_url gpt:gpt-4.1 \
    --vlm_url gpt:gpt-4.1 \
    --run_mode ck_agent \
    --web_port 303$RUN_ID \
    --verifier deep_verifier \
    --max_retries 10 \
    --provide_feedback \
    --project_path /Users/tonywan/Desktop/DeepVerifyAgent \
    --file_base_dir /Users/tonywan/Desktop/cognitive_kernel_GAIA/Evaluation/gaia2504 \
    --evaluate_exist

# databricks-claude-3-7-sonnet