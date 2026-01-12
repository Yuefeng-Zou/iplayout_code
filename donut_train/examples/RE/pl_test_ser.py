import sys
sys.path.insert(0, '../../')
import pytorch_lightning as pl
from lightning_module import DonutDataPLModule, REModelPLModule, SERModelPLModule
from torch.utils.data import DataLoader
from donut import KeyValueExtractionDataset, TokenClassDataset
from sconf import Config
import torch
import os
import numpy as np
from PIL import ImageDraw, Image, ImageFont

def parse_relations(tokenizer, image, pred_sent):
    result = []
    w, h = image.size
    for cur_rel in pred_sent:
        s, e = cur_rel['head']
        text = tokenizer.decode(item['input_ids'][b][s:e])
        bbox = item['bbox'][b][s:e][0]
        bbox = [int(bbox[0]*w/1000), int(bbox[1]*h/1000), int(bbox[2]*w/1000), int(bbox[3]*h/1000)]
        ocr_info_head = {
            "transcription": text,
            "bbox": bbox
        }
        s, e = cur_rel['tail']
        text = tokenizer.decode(item['input_ids'][b][s:e])
        bbox = item['bbox'][b][s:e][0]
        bbox = [int(bbox[0]*w/1000), int(bbox[1]*h/1000), int(bbox[2]*w/1000), int(bbox[3]*h/1000)]
        ocr_info_tail = {
            "transcription": text,
            "bbox": bbox
        }
        result.append([ocr_info_head, ocr_info_tail])
    return result
    

def draw_box_txt(bbox, text, draw, font, font_size, color):

    # draw ocr results outline
    bbox = ((bbox[0], bbox[1]), (bbox[2], bbox[3]))
    draw.rectangle(bbox, fill=color)

    # draw ocr results
    # tw = font.getsize(text)[0]
    # th = font.getsize(text)[1]
    # start_y = max(0, bbox[0][1] - th)
    # draw.rectangle(
    #     [(bbox[0][0] + 1, start_y), (bbox[0][0] + tw + 1, start_y + th)],
    #     fill=(0, 0, 255))
    # draw.text((bbox[0][0] + 1, start_y), text, fill=(255, 255, 255), font=font)

def draw_re_results(image,
                    result,
                    font_path="/mnt/cncv_zhangbei_nas/xiaoxing/dev_projects/PaddleOCR_Structure/doc/fonts/simfang.ttf",
                    font_size=18):
    np.random.seed(0)
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    elif isinstance(image, str) and os.path.isfile(image):
        image = Image.open(image).convert('RGB')
    img_new = image.copy()
    draw = ImageDraw.Draw(img_new)

    font = ImageFont.truetype(font_path, font_size, encoding="utf-8")
    color_head = (0, 0, 255)
    color_tail = (255, 0, 0)
    color_line = (0, 255, 0)

    for ocr_info_head, ocr_info_tail in result:
        draw_box_txt(ocr_info_head["bbox"], ocr_info_head["transcription"],
                     draw, font, font_size, color_head)
        draw_box_txt(ocr_info_tail["bbox"], ocr_info_tail["transcription"],
                     draw, font, font_size, color_tail)

        center_head = (
            (ocr_info_head['bbox'][0] + ocr_info_head['bbox'][2]) // 2,
            (ocr_info_head['bbox'][1] + ocr_info_head['bbox'][3]) // 2)
        center_tail = (
            (ocr_info_tail['bbox'][0] + ocr_info_tail['bbox'][2]) // 2,
            (ocr_info_tail['bbox'][1] + ocr_info_tail['bbox'][3]) // 2)

        draw.line([center_head, center_tail], fill=color_line, width=5)

    img_new = Image.blend(image, img_new, 0.5)
    return img_new

pretrain_path = '/mnt/cncv_zhangbei_nas/xiaoxing/dev_projects/donut/examples/RE/result/train_layoutlmv3_large_funsd_ser/inner_position_with_pretrain'
# pretrain_path = '/mnt/cncv_zhangbei_nas/xiaoxing/dev_projects/donut/examples/RE/result/train_layoutlmv3_large_funsd_ser/normal_position_ids'
config = Config(os.path.join(pretrain_path, 'config.yaml'))
# config.model = 'LayoutLMv3EXP'
config.pretrained_model_name_or_path = pretrain_path
config.use_songbai = False


if not isinstance(config.dataset_name_or_paths, list):
    config.dataset_name_or_paths = [config.dataset_name_or_paths]
val_dataset = TokenClassDataset(
                    dataset_name_or_path='dataset/funsd_layoutlmv3.py',
                    split=f'validation',
                    config=config
                )

batch_size = 1
val_dataloader = DataLoader(
                    val_dataset,
                    batch_size=batch_size,
                    num_workers=config.num_workers,
                    pin_memory=True,
                    shuffle=False,
                    # collate_fn=val_dataset.collator
                )
model_module = SERModelPLModule(config)
if 1:
    model = model_module.model
    save_image_dir = os.path.join(pretrain_path, 'result_images')
    os.makedirs(save_image_dir, exist_ok=True)
    for i, item in enumerate(val_dataloader):
        # if i>20:
        #     break
        gt_relations = []
        with torch.no_grad():
            outputs = model(**item)
            # import pdb;pdb.set_trace()
            ser_labels = item['labels']
            token_predictions = outputs.logits.tolist()
            entities = outputs.entities
            for b in range(len(re_labels)):
                sample = val_dataset[i*batch_size + b]
                image = sample['image']
                
                rel_sent = []
                for head, tail in zip(re_labels[b]["head"], re_labels[b]["tail"]):
                    rel = {}
                    rel["head_id"] = head
                    rel["head"] = (entities[b]["start"][rel["head_id"]], entities[b]["end"][rel["head_id"]])
                    rel["head_type"] = entities[b]["label"][rel["head_id"]]

                    rel["tail_id"] = tail
                    rel["tail"] = (entities[b]["start"][rel["tail_id"]], entities[b]["end"][rel["tail_id"]])
                    rel["tail_type"] = entities[b]["label"][rel["tail_id"]]

                    rel["type"] = 1

                    rel_sent.append(rel)
                # gt_relations.append(rel_sent)
                pred_sent = pred_relations[b]
                pred_sent = sorted(pred_sent, key=lambda x: (x['head_id'], x['tail_id']))
                rel_sent = sorted(rel_sent, key=lambda x: (x['head_id'], x['tail_id']))

                if rel_sent != pred_sent:
                # if (i*batch_size + b)>30:
                    print(i*batch_size + b)
                    pred_image = draw_re_results(image, parse_relations(val_dataset.tokenizer, image, pred_sent))
                    gt_image = draw_re_results(image, parse_relations(val_dataset.tokenizer, image, rel_sent))
                    pred_image.save(os.path.join(save_image_dir, f"{i*batch_size + b}_pred.png"))
                    gt_image.save(os.path.join(save_image_dir, f"{i*batch_size + b}_gt.png"))

# eval trainer
trainer = pl.Trainer(accelerator="gpu", gpus=torch.cuda.device_count(), precision=16)
trainer.validate(model=model_module, dataloaders=val_dataloader)