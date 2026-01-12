


accelerate launch docvqa_main.py \
        --model_folder layoutlmv3-base-generate-uncased-e100-resize1024-amend \
        --dataset_file data/docvqa_cached_extractive_all_lowercase_True_msr_True_extraction_v3_enumeration \
        --mode test \
        --batch_size 8 \
        --input_max_length 1024 \
        --use_msr \
        --use_generation=1

