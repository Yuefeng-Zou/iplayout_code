from scipy.stats import poisson
import numpy as np
import math
import time


def merge_intervals(intervals):
    intervals = sorted(intervals, key=lambda x : x[0])
    merged = []
    for interval in intervals:
        # if the list of merged intervals is empty or if the current
        # interval does not overlap with the previous, simply append it.
        if not merged or merged[-1][1] <= interval[0]:
            merged.append(interval)
        else:
        # otherwise, there is overlap, so we merge the current and previous
        # intervals.
            merged[-1][1] = max(merged[-1][1], interval[1])

    return merged


def BertMaskedLanguageModeling(tokenizer, words, mask_ratio, random_token=False, tokens=None):
    sub_words_count = []
    sentence = []
    # 切分words
    for w in words:
        sub_words = w.split()
        sub_words_count.append(len(sub_words))
        sentence += sub_words
    sent_length = len(sentence)
    mask_num = math.ceil(sent_length * mask_ratio)
    mask = np.random.choice(sent_length, mask_num, replace=False)
    mask = set(mask)

    target = []
    for i in range(sent_length):
        if i in mask:
            target.append(sentence[i])
            if not random_token:
               sentence[i] = tokenizer.mask_token
            else: 
                assert tokens is not None
                rand = np.random.random()
                if rand < 0.8:
                    sentence[i] = tokenizer.mask_token
                elif rand < 0.9:
                    # sample random token according to input distribution
                    sentence[i] = np.random.choice(list(tokens))
    # 合并words
    res_words = ['']*len(words)
    for i, count in enumerate(sub_words_count):
        res_words[i] = ' '.join(sentence[:count])
        sentence = sentence[count:]
    return res_words, ' '.join(target), len(mask) / sent_length


def SpanBertMaskedLanguageModeling(tokenizer, words, mask_ratio, tokens=None, random_state=0, Lambda=3, random_token=False): 
    sub_words_count = []
    sentence = []
    # 切分words
    for w in words:
        sub_words = w.split()
        sub_words_count.append(len(sub_words))
        sentence += sub_words
    sent_length = len(sentence)
    mask_num = math.ceil(sent_length * mask_ratio)
    mask_times = math.ceil(mask_num / Lambda)

    spans = []
    mask = set()
    mask_lens = poisson.rvs(mu=3, size=mask_times, random_state=random_state)

    for t in range(mask_times):
        # 随机选取mask起点
        anchor = np.random.choice(sent_length)
        while anchor in mask:
            anchor = np.random.choice(sent_length)
        left = anchor
        right = min(anchor + mask_lens[t], sent_length)
        spans.append([left, right])
        mask = mask.union(set(range(left, right)))
    
    spans = merge_intervals(spans)
    assert len(mask) == sum([e - s for s,e in spans])
    
    target = []
    # span level
    rand = np.random.random()
    for start, end in spans:
        for i in range(start, end):
            assert i in mask
            target.append(sentence[i])
            if not random_token:
               sentence[i] = tokenizer.mask_token
            else:
                assert tokens is not None
                if rand < 0.8:
                    sentence[i] = tokenizer.mask_token
                elif rand < 0.9:
                    # sample random token according to input distribution
                    sentence[i] = np.random.choice(tokens)
    # 合并words
    res_words = ['']*len(words)
    for i, count in enumerate(sub_words_count):
        res_words[i] = ' '.join(sentence[:count])
        sentence = sentence[count:]
    return res_words, ' '.join(target), len(mask) / sent_length


if __name__=='__main__':
    from transformers import AutoProcessor, AutoModelForQuestionAnswering
    from datasets import load_dataset
    import torch
    from tqdm import tqdm
    from line_profiler import LineProfiler
    lp = LineProfiler()
    # lp.add_function(SpanBertMaskedLanguageModeling)
    lp_wrapper = lp(SpanBertMaskedLanguageModeling)

    processor = AutoProcessor.from_pretrained("microsoft/layoutlmv3-base", apply_ocr=False)
    tokenizer = processor.tokenizer
    dataset = load_dataset("/mnt/cncv_zhangbei_nas/xiaoxing/donut/dataset/IIT-CDIP/", split="train", cache_dir='/mnt/cncv_zhangbei_nas/xiaoxing/huggingface/datasets', num_proc=50)

    avg_time = []
    avg_ratio = []
    for i, example in tqdm(enumerate(dataset)):
        if i > 1000:
            break
        # gt = json.loads(example['ground_truth'])['gt_parses'][0]
        # image = example["image"]
        # question = gt['question']
        words = example["words"]
        boxes = example["bboxes"]
        
        # res = tokenizer(words, boxes = boxes)
        # tokens = list(tokenizer.vocab.keys())
        t0 = time.time()
        res_words, target, ratio = SpanBertMaskedLanguageModeling(tokenizer=tokenizer, words=words, mask_ratio=0.3, random_state=i)
        avg_ratio.append(ratio)
        avg_time.append(time.time() - t0)
    print(f'avg time: {np.mean(avg_time)}, avg ratio: {np.mean(avg_ratio)}')
    # lp_wrapper(tokenizer=tokenizer, words=words, mask_ratio=0.3, random_state=0)
    # lp.print_stats()
    
    