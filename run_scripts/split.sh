input_file=$1
part_num=$2

# if no argument is provided, use interactive mode
if [ -z "$1" ]; then
    read -p "Enter the input file: " input_file
    read -p "Enter the number of parts to split into: " part_num
fi

split -l $(( $(wc -l < $input_file) / $part_num )) -a 1 -d $input_file ${input_file%.jsonl}_part

# replace the --input line (only match the line with --input) in run_verifier.sh with the new input file
sed -i '' "s|default_input=.*|default_input=${input_file%.jsonl}_part\$RUN_ID|" verify.sh

sed -i '' "s|default_output=.*|default_output=${input_file%.jsonl}_part\$RUN_ID\\\\_verified.jsonl|" verify.sh