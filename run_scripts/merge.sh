input_file=$1
input_file_suffix=$2
part_num_start=$3
part_num_end=$4
output_file=$5

# if no argument is provided, use interactive mode
if [ -z "$1" ]; then
    read -p "Enter the input file: " input_file
    read -p "Enter the input file suffix: " input_file_suffix
    read -p "Enter the start part number: " part_num_start
    read -p "Enter the end part number: " part_num_end
    read -p "Enter the output file: " output_file
fi

rm -f "$output_file"

for i in $(seq $part_num_start $part_num_end); do
    file="${input_file}_part${i}_${input_file_suffix}.jsonl"
    if [ -f "$file" ]; then
        echo "Merging $file"
        cat "$file" >> "$output_file"
    fi
done
