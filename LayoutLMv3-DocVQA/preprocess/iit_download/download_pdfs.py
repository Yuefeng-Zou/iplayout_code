import os
import glob

import os
import json
from tqdm import tqdm

from PIL import Image
Image.MAX_IMAGE_PIXELS = 933120000

from pathlib import Path
from pdf2image import convert_from_path
from typing import List
from joblib import Parallel, delayed
import requests
import time

ROOT = '/mnt/cncv_zhangbei_nas/open_dataset/UCSF_IDL/'
PDF_ROOT = os.path.join(ROOT, 'pdfs')


def normalize_box(box : List[int], width : int, height : int, size : tuple = (1000, 1000)):
    """
    Takes a bounding box and normalizes it to a thousand pixels. If you notice it is
    just like calculating percentage except takes 1000 instead of 100.
    """
    return [
        int(size[0] * (box[0] / width)),
        int(size[1] * (box[1] / height)),
        int(size[0] * (box[2] / width)),
        int(size[1] * (box[3] / height)),
    ]

def download_and_parse_pdf(ocr_file):
    
    stem = Path(ocr_file).stem # ffbb0014
    catalogue = f'{stem[0]}/{stem[1]}/{stem[2]}/{stem[3]}/{stem}' # f/f/b/b/ffbb0014
    folder = os.path.join(PDF_ROOT, catalogue)   # ./f/f/b/b/ffbb0014
    os.makedirs(folder, exist_ok=True)
    
    # download pdf
    url = "https://download.industrydocuments.ucsf.edu"
    download_url = f'{url}/{catalogue}/{stem}.pdf'  # https://download.industrydocuments.ucsf.edu/f/f/b/b/ffbb0014/ffbb0014.pdf
    dest_file = f'{folder}/{stem}.pdf'
    
    if os.path.exists(dest_file):
        return 

    flag = 0
    try:
        response = requests.get(download_url)
        filename = Path(dest_file)
        filename.write_bytes(response.content)
        flag = 1
    except:
        flag = 0

    if flag == 0:
        print(f'download {download_url} failed.')
        return 
        
    # parse 并且保存 pdf
    rets = []
    
    imgs = convert_from_path(dest_file)
    ocr_annos = json.load(open(ocr_file))[1]
    for pg_num, img in enumerate(imgs):
        
        img_file = f'{folder}/{stem}_{pg_num}.jpg'
        dest_anno_file = f'{folder}/{stem}_{pg_num}.json'
        
        pg_ocr = [x for x in ocr_annos["Blocks"] if "Text" in x and (x["Page"] -1 == pg_num)]
        
        if len(pg_ocr) < 10:
            # word太少，跳过
            continue
        words = []
        bounding_boxes = []
    
        line_words = []
        line_bounding_boxes = []
        for entry in pg_ocr:
            BlockType = entry['BlockType']
            bbox = entry["Geometry"]["BoundingBox"]
            x, y, w, h = bbox['Left'], bbox['Top'], bbox["Width"], bbox["Height"]
            bbox = [x, y, x + w, y + h]
            bbox = normalize_box(bbox, width=1, height=1, size= (1000, 1000))
            if entry['BlockType'] == 'LINE':
                line_words.append(entry['Text'])
                line_bounding_boxes.append(bbox)
            else:
                words.append(entry['Text'])
                bounding_boxes.append(bbox)
            #ocr.append({"word": entry["Text"], "bbox": bbox})

        anno = {'img_file' : img_file, 'bbox' : bounding_boxes, 'words' : words, 'line_bounding_boxes': line_bounding_boxes, 'line_words': line_words}
        json.dump(anno, open(dest_anno_file, 'w'))
        
        img.save(img_file)
        
        rets.append(anno)
    return rets

def download_help(task_args, i):
    pbar = tqdm(task_args) if i==0 else task_args
    
    for idx,url in enumerate(pbar):
        try:
            ret = download_and_parse_pdf(url)
        except:
            print(f'error {url}') 
        
        # if idx % 100 == 0:
        #     print(f'{i}: {idx}/{len(pbar)}')
    print(f'{i}th end')


if __name__ == '__main__':

    thread_num = 50

    

    root_folders = ['f','g', 'h', 'j', 'k']
    # root_folders = ['f', 'g']
    # root_folders = ['k']
    subfolders_type1 = os.listdir(ROOT+'f')
    subfolders_type2 = os.listdir(ROOT+'f/f')

    all_folder = len(subfolders_type1) * len(subfolders_type2)*len(root_folders)

    num = 0
    for r in root_folders:
        # for s1 in subfolders_type1:
            # for s2 in subfolders_type2:
        print(f'{num}/{all_folder}')
        json_files = glob.glob(os.path.join(ROOT, r) + "/**/*.json", recursive=True)
        # json_files = glob.glob(os.path.join(ROOT, r, s1, s2) + "/**/*.json", recursive=True)
        # json_files = glob.glob(os.path.join(ROOT, r, s1) + "/**/*.json", recursive=True)
        json_files = list(json_files)
        print(len(json_files))

        # download_help(json_files, 0)
        multi_work = Parallel(n_jobs=thread_num, backend='multiprocessing')
        results = multi_work(delayed(download_help)(json_files[i::thread_num], i ) for i in range(thread_num))
        num += 1

