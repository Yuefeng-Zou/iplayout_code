

from datasets import load_from_disk, DatasetDict

dataset_file = '/mnt/cncv_zhangbei_nas/open_dataset/UCSF_IDL/huggingface_datas/ucsf_idl_fghjk'
dataset = load_from_disk(dataset_file)

print(dataset)

# %%
import numpy as np
def calculate_overlap_area(b1, b2):
    # 计算两个矩形的重叠面积
    x_overlap = max(0, min(b1[2], b2[2]) - max(b1[0], b2[0]))
    y_overlap = max(0, min(b1[3], b2[3]) - max(b1[1], b2[1]))
    overlap_area = x_overlap * y_overlap
    return overlap_area

def get_relative_position(bbox1, bbox2):
    # 判断b2相对于b1的位置
    x1, y1, x2, y2 = bbox1
    a1, b1, a2, b2 = bbox2
    
    regions = {

        1: [x1, 0, x2, y1],  # 'up'
        2: [x1, y2, x2, 1000], # 'down'
        3: [0, y1, x1, y2],    # 'left'
        4: [x2, y1, 1000, y2], # 'right'
        5: [0, 0, x1, y1],     # 'leftup'
        6: [0, y2, x1, 1000],  # 'leftdown'
        7: [x2, 0, 1000, y1],  # 'rightup'
        8: [x2, y2, 1000, 1000], # 'rightdown'
        0: [x1, y1, x2, y2],    # 'overlap'

    }

    max_overlap_area = 0
    max_region = None

    for region, coords in regions.items():
        overlap_area = calculate_overlap_area(coords, bbox2)
        if overlap_area > max_overlap_area:
            max_overlap_area = overlap_area
            max_region = region

    return max_region

def get_right_num(row):
    right_num = 0
    bboxes = row['line_bboxes']
    # new_bboxes = []
    # for i in range(len(bboxes)):
    #     if i ==0:
    #         new_bboxes.append(bboxes[i])
    #     if bboxes[i] == bboxes[i-1]:
    #         continue
    #     else:
    #         new_bboxes.append(bboxes[i])
    # bboxes = new_bboxes
    for i, bbox in enumerate(bboxes):
        if i>0 and i<len(bboxes)-1:
            relative_position = get_relative_position(bboxes[i-1], bboxes[i])
            if relative_position == 3 or relative_position == 4:
                right_num += 1
    return right_num


def split_func(row):
    words, bboxes, line_words, line_bboxes = row['words'], row['bboxes'], row['line_words'], row['line_bboxes']
    new_words = []
    new_bboxes = []
    for line_word, line_bbox in zip(line_words, line_bboxes):
        if line_word.startswith('Source: https') or line_word.startswith('Source:https'):
            continue

        split_words = line_word.split(' ')

        new_words.extend(split_words)
        new_bboxes.extend([line_bbox]*len(split_words))

    row['words'] = new_words
    row['bboxes'] = new_bboxes
    row['line_bboxes'] = new_bboxes
    # FIXME
    if len(row['aligned_patches']) > len(new_words):
        row['aligned_patches'] = row['aligned_patches'][:len(new_words)]
        row['aligned_patch_tokens'] = row['aligned_patch_tokens'][:len(new_words)]
        
    if len(row['aligned_patches']) < len(new_words):
        row['aligned_patches'] += [0]*(len(new_words) - len(row['aligned_patches']))
        row['aligned_patch_tokens'] += [0]*(len(new_words) - len(row['aligned_patch_tokens']))
    return row



####
aa = list(range(0, 5000000))
random.shuffle(aa)
tmp_train = dataset['train'].select(aa)
tmp_val = dataset['validation'].select(range(0, 5000))
# tmp_train = dataset['train'].select(range(0, 50000))

filter_train = tmp_train.filter(lambda example: get_right_num(example) > 5, num_proc=16)
filter_val = tmp_val.filter(lambda example: get_right_num(example) > 5, num_proc=16)

map_train = filter_train.map(split_func, num_proc=16)
map_val = filter_val.map(split_func, num_proc=16)


new_data = DatasetDict({'train':map_train, 'validation': map_val})


cached_filename = '/mnt/cncv_zhangbei_nas/open_dataset/UCSF_IDL/huggingface_datas/ucsf_idl_fghjk_20k'
new_data.save_to_disk(cached_filename)



#######################
from PIL import Image, ImageDraw, ImageFont
font = ImageFont.truetype('/mnt/cncv_zhangbei_nas/songbai/fonts/font.TTF', 20) 

relative_dict = ['overlap', 'up', 'down', 'left', 'right', 'leftup', 'leftdown', 'rightup', 'rightdown']
def show_datasets(row):
    img = Image.open(row['image_path']).convert('RGB').resize((1000,1000))
    draw = ImageDraw.Draw(img)
    bboxes = row['line_bboxes']
    new_bboxes = []
    for i in range(len(bboxes)):
        if i ==0:
            new_bboxes.append(bboxes[i])
        if bboxes[i] == bboxes[i-1]:
            continue
        else:
            new_bboxes.append(bboxes[i])
    bboxes = new_bboxes
    for i, bbox in enumerate(bboxes):
        if i>0 and i<len(bboxes)-1:
            relative_position = get_relative_position(bboxes[i-1], bboxes[i])
            cx1, cy1 = (bboxes[i][0] + bboxes[i][2])//2, (bboxes[i][1] + bboxes[i][3])//2
            cx2, cy2 = (bboxes[i-1][0] + bboxes[i-1][2])//2, (bboxes[i-1][1] + bboxes[i-1][3])//2
            draw.line((cx1, cy1, cx2, cy2), fill = 128, width=3)
            draw.text((cx2, cy2), relative_dict[relative_position], fill='red', align ="left", font=font) 
        draw.rectangle(bbox, outline='red')
    return img

def calculate_overlap_area(b1, b2):
    # 计算两个矩形的重叠面积
    x_overlap = max(0, min(b1[2], b2[2]) - max(b1[0], b2[0]))
    y_overlap = max(0, min(b1[3], b2[3]) - max(b1[1], b2[1]))
    overlap_area = x_overlap * y_overlap
    return overlap_area

def get_relative_position(bbox1, bbox2):
    # 判断b2相对于b1的位置
    x1, y1, x2, y2 = bbox1
    a1, b1, a2, b2 = bbox2
    
    regions = {
        0: [x1, y1, x2, y2],    # 'overlap'
        1: [x1, 0, x2, y1],  # 'up'
        2: [x1, y2, x2, 1000], # 'down'
        3: [0, y1, x1, y2],    # 'left'
        4: [x2, y1, 1000, y2], # 'right'
        5: [0, 0, x1, y1],     # 'leftup'
        6: [0, y2, x1, 1000],  # 'leftdown'
        7: [x2, 0, 1000, y1],  # 'rightup'
        8: [x2, y2, 1000, 1000], # 'rightdown'
    }

    max_overlap_area = 0
    max_region = None

    for region, coords in regions.items():
        overlap_area = calculate_overlap_area(coords, bbox2)
        if overlap_area > max_overlap_area:
            max_overlap_area = overlap_area
            max_region = region

    return max_region