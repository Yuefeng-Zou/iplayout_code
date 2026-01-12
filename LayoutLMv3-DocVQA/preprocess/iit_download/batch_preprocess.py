

import os

from tqdm import tqdm
from datasets import load_dataset, DatasetDict, Dataset
from transformers import BeitForMaskedImageModeling, AutoImageProcessor
import json

def load_local_dataset(path, root='./huggingface_datasets/', 
                         cache_dir='.cache/huggingface/datasets', **kwargs):
    path = os.path.join(root, path)
    dataset = load_dataset(path, cache_dir=cache_dir, **kwargs)
    return dataset

print('load dit model ...')
model = BeitForMaskedImageModeling.from_pretrained("microsoft/dit-base")
image_processor = AutoImageProcessor.from_pretrained("microsoft/dit-base")
model.eval()
model.cuda()
num_patches = model.config.image_size // model.config.patch_size # 14

def normalize_bbox(bbox, width, height):
    return [
        int(1000 * (bbox[0] / width)),
        int(1000 * (bbox[1] / height)),
        int(1000 * (bbox[2] / width)),
        int(1000 * (bbox[3] / height)),
    ]

def align_ocr_result(ocr_result, iw, ih, patch_tokens):

    all_words, all_bbox, aligned_patches, aligned_patch_tokens = [], [], [], []
    all_line_bbox = []
    for line in ocr_result:
        text = line['text'] # 行文本
        x1, y1, x2, y2 = line['bbox']

        x1 = max(0, min(x1, iw-1))
        x2 = max(0, min(x2, iw-1))
        y1 = max(0, min(y1, ih-1))
        y2 = max(0, min(y2, ih-1))

        if len(text) == 0:
            continue

        alpha_width = (x2-x1)/ len(text)

        words = text.split(' ')

        start = x1
        for word in words:
            word_width = len(word)*alpha_width
            
            word_end = start + max(int(word_width), 1)

            start = max(0, min(start, iw-1))
            word_end = max(0, min(word_end, iw-1))
            word_bbox = [start, y1, word_end, y2]

            cx, cy = (start+word_end)/2, (y1+y2)/2

            aligned_patch = int(cy / ih * num_patches) * num_patches + int(cx / iw * num_patches)

            if aligned_patch>= num_patches*num_patches:
                print(f'warning: patch超出范围, line={line}, iw={iw}, ih={ih}, cx={cx}, cy={cy}')
                aligned_patch = num_patches*num_patches-1

            aligned_patch_token = patch_tokens[aligned_patch]

            start = int(start + word_width + alpha_width) # +空格的宽度

            all_words.append(word)
            all_bbox.append(word_bbox)
            aligned_patches.append(aligned_patch)
            aligned_patch_tokens.append(aligned_patch_token)
            all_line_bbox.append([x1, y1, x2, y2])
    
    return all_words, all_bbox, all_line_bbox, aligned_patches, aligned_patch_tokens




def convert_iitcdip_to_cache(examples, norm_bbox=True):
    '''

    new_examples
       - words
       - bboxes: norm -> 1000
       - aligned_patches
       - aligned_patch_tokens
       - patch_tokens
       - image_path
    '''

    data_dict = {}

    # get patch_tokens
    pixel_values = image_processor(images=examples['image'], return_tensors="pt").pixel_values
    outputs = model(pixel_values.cuda(), bool_masked_pos=None)
    batch_patch_tokens = outputs.logits.argmax(-1).cpu().numpy().tolist()

    new_all_data = {'words':[], 'bboxes':[], 'line_bboxes':[],
                    'aligned_patches':[], 'aligned_patch_tokens':[],
                   'patch_tokens':[],  'image_path':[]}
    
    for idx, patch_tokens in enumerate(batch_patch_tokens):
        image = examples['image'][idx]
        image_filename = examples['image_filename'][idx]
        ground_truth = examples['ground_truth'][idx]

        iw, ih = image.size
        ocr_result = json.loads(ground_truth)['ocr_result']

        words, bboxes, line_bboxes, aligned_patches, aligned_patch_tokens = align_ocr_result(ocr_result, iw, ih, patch_tokens)

        if norm_bbox:
            bboxes = [normalize_bbox(t, iw, ih) for t in bboxes]
            line_bboxes = [normalize_bbox(t, iw, ih) for t in line_bboxes]

        new_all_data['words'].append(words)
        new_all_data['bboxes'].append(bboxes)
        new_all_data['line_bboxes'].append(line_bboxes)
        new_all_data['aligned_patches'].append(aligned_patches)
        new_all_data['aligned_patch_tokens'].append(aligned_patch_tokens)
        new_all_data['patch_tokens'].append(patch_tokens)
        new_all_data['image_path'].append(image_filename)
        # new_all_data['image'].append(image_filename)

    return new_all_data


if __name__ == '__main__':
    
    norm_bbox = True


    iit_dataset = load_local_dataset('vdu/iit_cdip')

    dataset = iit_dataset.map(convert_iitcdip_to_cache,
                            fn_kwargs={"norm_bbox": norm_bbox,},
                            batched=True, batch_size=16,
                            remove_columns=iit_dataset["train"].column_names
                            )


    cached_filename = f"datas/iitcdip_test_normbbox_{norm_bbox}"
    dataset.save_to_disk(cached_filename)