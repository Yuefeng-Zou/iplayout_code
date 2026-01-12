import os
os.environ['HF_HOME']="/mnt/cncv_zhangbei_nas/songbai/.cache/huggingface"

from torch.utils.data import DataLoader
from accelerate import Accelerator
from functools import partial
from tqdm import tqdm
import random
import torch
import numpy as np
import argparse
from transformers import PreTrainedModel, LayoutLMv3ForQuestionAnswering, LayoutLMv3TokenizerFast, \
    LayoutLMv3FeatureExtractor, RobertaModel, LayoutLMv3Config, LayoutLMv3Model, LayoutLMv2Processor, LayoutLMv2FeatureExtractor
from transformers import LayoutLMv2ForQuestionAnswering, LayoutLMv2TokenizerFast, AutoModelForQuestionAnswering, AutoTokenizer, AutoFeatureExtractor
from src.utils import get_optimizers, create_and_fill_np_array, write_data, anls_metric_str, postprocess_qa_predictions
from src.data.tokenization import tokenize_docvqa, DocVQACollator
from accelerate.utils import set_seed
from src.layoutlmv3_gen import LayoutLMv3ForConditionalGeneration, CustomizedEncoderDecoderModel
from accelerate import DistributedDataParallelKwargs
from transformers.models.bart.modeling_bart import shift_tokens_right, BartDecoder, BartConfig
from transformers import BartModel
import torch
import torch.nn as nn


#ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
# not adding find unused because all are used 

from datasets import load_from_disk, DatasetDict, concatenate_datasets, Dataset

# import logging
# logging.basicConfig(
#     format="%(asctime)s - %(levelname)s - %(name)s -   %(message)s",
#     datefmt="%m/%d/%Y %H:%M:%S",
#     level=logging.INFO,
# )
# logger = logging.getLogger(__name__)
# logger.setLevel(logging.INFO)

import logging
from accelerate.logging import get_logger
logger = get_logger(__name__, log_level="INFO")


def resize_position_embeddings(self, new_num_position_embeddings):
    """
    Resizes position embeddings of the model if `new_num_position_embeddings != config["max_position_embeddings"]`.

    Arguments:
        new_num_position_embeddings (`int`):
            The number of new position embedding matrix. If position embeddings are learned, increasing the size
            will add newly initialized vectors at the end, whereas reducing the size will remove vectors from the
            end.
    """
    num_position_embeds_diff = new_num_position_embeddings - self.config.max_position_embeddings

    # no resizing needs to be done if the length stays the same
    if num_position_embeds_diff == 0:
        return

    print(f"Setting `config.max_position_embeddings={new_num_position_embeddings}`...")
    self.config.max_position_embeddings = new_num_position_embeddings

    old_position_embeddings_weight = self.embeddings.position_embeddings.weight
    
    # 根据需要将 self.embeddings 改为任意参数
    # 如layoutlmv3对应的position_embeddings为 self.layoutlmv3.embeddings.position_embeddings
    self.embeddings.position_embeddings = nn.Embedding(
        self.config.max_position_embeddings, self.config.hidden_size
    )

    with torch.no_grad():
        if num_position_embeds_diff > 0:
            self.embeddings.position_embeddings.weight[:-num_position_embeds_diff] = old_position_embeddings_weight
        else:
            self.embeddings.position_embeddings.weight = old_position_embeddings_weight[:num_position_embeds_diff]



# def resize_position_embeddings_v1(self, new_num_position_embeddings, align_corners=True):
#     """
#     Resizes position embeddings of the model if `new_num_position_embeddings != config["max_position_embeddings"]`.

#     Arguments:
#         new_num_position_embeddings (`int`):
#             The number of new position embedding matrix. If position embeddings are learned, increasing the size
#             will add newly initialized vectors at the end, whereas reducing the size will remove vectors from the
#             end.
#     """
#     num_position_embeds_diff = new_num_position_embeddings - self.config.max_position_embeddings

#     # no resizing needs to be done if the length stays the same
#     if num_position_embeds_diff == 0:
#         return

#     print('****'*10)
#     print(f"Setting `config.max_position_embeddings={new_num_position_embeddings}`...")
#     self.config.max_position_embeddings = new_num_position_embeddings

#     old_position_embeddings_weight = self.embeddings.position_embeddings.weight

#     new_position_embeddings_weight = nn.functional.interpolate(old_position_embeddings_weight.transpose(0,1).unsqueeze(0), size=new_num_position_embeddings, mode='linear', align_corners=align_corners).squeeze(0).transpose(0,1)
#     print(new_position_embeddings_weight.shape)
#     # 根据需要将 self.embeddings 改为任意参数
#     # 如layoutlmv3对应的position_embeddings为 self.layoutlmv3.embeddings.position_embeddings
#     self.embeddings.position_embeddings = nn.Embedding(
#         self.config.max_position_embeddings, self.config.hidden_size
#     )
#     self.embeddings.position_embeddings.weight = torch.nn.Parameter(new_position_embeddings_weight)


def resize_position_embeddings_v2(self, new_num_position_embeddings, align_corners=True):
    """
    Resizes position embeddings of the model if `new_num_position_embeddings != config["max_position_embeddings"]`.

    Arguments:
        new_num_position_embeddings (`int`):
            The number of new position embedding matrix. If position embeddings are learned, increasing the size
            will add newly initialized vectors at the end, whereas reducing the size will remove vectors from the
            end.
    """
    num_position_embeds_diff = new_num_position_embeddings - self.config.max_position_embeddings

    # no resizing needs to be done if the length stays the same
    if num_position_embeds_diff == 0:
        return

    print('****'*10)
    print(f"Setting `config.max_position_embeddings={new_num_position_embeddings}`...")
    self.config.max_position_embeddings = new_num_position_embeddings

    old_position_embeddings_weight = self.embeddings.position_embeddings.weight

    new_position_embeddings_weight = nn.functional.interpolate(old_position_embeddings_weight.transpose(0,1).unsqueeze(0), size=new_num_position_embeddings, mode='linear', align_corners=align_corners).squeeze(0).transpose(0,1)
    print(new_position_embeddings_weight.shape)
    # 根据需要将 self.embeddings 改为任意参数
    # 如layoutlmv3对应的position_embeddings为 self.layoutlmv3.embeddings.position_embeddings
    self.embeddings.position_embeddings = nn.Embedding(
        self.config.max_position_embeddings, self.config.hidden_size
    )
    self.embeddings.position_embeddings.weight = torch.nn.Parameter(new_position_embeddings_weight)


import random


def aug_box_func(box, dx=10, dy=10):
    new_box = []

    for i in range(len(box)):

        if box[i] == [0,0,0,0]:
            new_box.append(box[i])
            continue

        if box[i] == box[i-1]:
            new_box.append(new_box[i-1])
            continue

        diff_x = random.randint(-dx,dx)
        diff_y = random.randint(-dy,dy)

        x1 = box[i][0] + diff_x
        y1 = box[i][1] + diff_y
        x2 = box[i][2] + diff_x
        y2 = box[i][3] + diff_y

        x1 = min(999, max(x1, 0))
        y1 = min(999, max(y1, 0))
        x2 = min(999, max(x2, 0))
        y2 = min(999, max(y2, 0))

        new_box.append([x1,y1,x2,y2])
        
    return new_box



    
def aug_box(examples):
    examples["bbox"] = [aug_box_func(bbox) for bbox in examples["bbox"]]
    return examples

# accelerate launch docvqa_main.py --dataset_file data/docvqa_cached_extractive_all_lowercase_True_msr_False_extraction_v3_enumeration --use_generation=0
def parse_arguments():
    parser = argparse.ArgumentParser()

    parser.add_argument("--device", default="cuda:0", type=str)
    parser.add_argument('--dataset_file', default="data/docvqa_cached_extractive_all_lowercase_True_msr_True_include_test", type=str)
    parser.add_argument("--model_folder", default="layoutlmv3-extractive-uncased", type=str)

    parser.add_argument("--mode", default="train", type=str, choices=["train", "test"])
    parser.add_argument("--batch_size", default=8, type=int, help="Total batch size for training.")
    parser.add_argument("--learning_rate", default=3e-5, type=float, help="The peak learning rate.")
    parser.add_argument("--num_epochs", default=100, type=int)
    parser.add_argument('--seed', type=int, default=42, help="random seed for initialization")
    parser.add_argument('--max_grad_norm', default=1.0, type=float, help='gradient clipping max norm')
    parser.add_argument('--fp16', default=True, action='store_true', help="Whether to use 16-bit 32-bit training")

    parser.add_argument('--pretrained_model_name', default='microsoft/layoutlmv3-base', type=str, help="pretrained model name")
    parser.add_argument('--resume_model_path', default='', type=str, help="resume model path,采用strict=True加载")
    parser.add_argument('--pretrain_model_path', default='', type=str, help="预训练模型权重,采用strict=False加载")
    parser.add_argument('--use_generation', default=0, type=int, choices=[0, 1], help="Whether to use generation to perform experiments")
    parser.add_argument('--decoder', default="facebook/bart-base", help="The pretrained decoder to use if using generation")
    parser.add_argument('--stride', default=0, type=int, help="document stride for sliding window, >0 means sliding window, overlapping window")
    parser.add_argument('--ignore_unmatched_span', default=1, type=int, help="ignore unmatched span during training, if not ignored, we treat CLS as the start/end.")

    parser.add_argument('--extraction_nbest', default=20, type=int, help="The nbest span to compare with the ground truth during extraction")
    parser.add_argument('--max_answer_length', default=100, type=int,  help="The maximum answer length")
    parser.add_argument('--use_msr', default=False, action='store_true')
    parser.add_argument('--aug_box', default=False, action='store_true')
    parser.add_argument('--freeze_encoder', default=False, action='store_true')
    parser.add_argument('--gradient_accumulation_steps', default=1, type=int)
    parser.add_argument('--warmup_step', default=0.048, type=float)
    parser.add_argument('--input_max_length', default=514, type=int)
    parser.add_argument('--out_dir',  default='./output/debug/', type=str)
    parser.add_argument('--no_relative_attention_bias',  default=False, action="store_true")
    parser.add_argument('--no_spatial_attention_bias',  default=False, action="store_true")
    args = parser.parse_args()
    return args


def train(args,
          accelerator,
          tokenizer: AutoTokenizer,
          model: PreTrainedModel,
          train_dataloader: DataLoader,
          num_epochs: int, val_metadata,
          valid_dataloader: DataLoader = None,
          valid_dataset_before_tokenized: Dataset = None
          ):

    t_total = int(len(train_dataloader) * num_epochs)

    optimizer, scheduler = get_optimizers(model=model, learning_rate=args.learning_rate, num_training_steps=t_total,
                                          warmup_step=args.warmup_step, eps=1e-8)
    model, optimizer, train_dataloader, valid_dataloader, scheduler = accelerator.prepare(model, optimizer, train_dataloader,
                                                                               valid_dataloader, scheduler)

    best_anls = -1
    os.makedirs(f"{args.out_dir}/model_files/{args.model_folder}", exist_ok=True)  ## create model files. not raise error if exist
    os.makedirs(f"{args.out_dir}/results", exist_ok=True)  ## create model files. not raise error if exist
    for epoch in range(num_epochs):
        total_loss = 0
        model.train()
        epoch_step_num = len(train_dataloader)
        with accelerator.accumulate(model):
            tqdm_bar = tqdm(enumerate(train_dataloader, 1), desc="--training batch", total=len(train_dataloader), disable=not accelerator.is_local_main_process)
            # for iter, batch in tqdm(enumerate(train_dataloader, 1), desc="--training batch", total=len(train_dataloader)):
            for iter, batch in enumerate(train_dataloader, 1):
                with torch.cuda.amp.autocast(enabled=bool(args.fp16)):
                    output = model(**batch)
                    loss = output.loss
                total_loss += loss.item()
                accelerator.backward(loss)
                accelerator.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                model.zero_grad()
                tqdm_bar.set_postfix(loss=f'{loss.item():.2f}')
                tqdm_bar.update(1)
                accelerator.log({"train_loss": loss.item()}, step=iter+epoch*epoch_step_num)
            accelerator.print(
                f"Finish epoch: {epoch}, loss: {total_loss:.2f}, mean loss: {total_loss / len(train_dataloader):.2f}",
                flush=True)
            if valid_dataloader is not None:
                model.eval()
                anls = evaluate(args=args, accelerator=accelerator, tokenizer=tokenizer, valid_dataloader=valid_dataloader, model=model,
                                metadata=val_metadata,
                                res_file=f"{args.out_dir}/results/{args.model_folder}.res.json",
                                err_file=f"{args.out_dir}/results/{args.model_folder}.err.json", valid_dataset_before_tokenized=valid_dataset_before_tokenized)
                if anls > best_anls:
                    accelerator.print(f"[Model Info] Saving the best model... with best ANLS: {anls}")
                    module = model.module if hasattr(model, 'module') else model
                    torch.save(module.state_dict(), f"{args.out_dir}/model_files/{args.model_folder}/state_dict.pth")
                    best_anls = anls

            accelerator.print(f"[Model Info] Saving model at epoch {epoch}...")
            module = model.module if hasattr(model, 'module') else model
            torch.save(module.state_dict(), f"{args.out_dir}/model_files/{args.model_folder}/last_state_dict.pth")

            accelerator.print("****Epoch Separation****")
            accelerator.log({"anls": anls}, step=epoch)
            logger.info(f'epoch={epoch}, train_loss={total_loss / len(train_dataloader):.4f}, val_anls={anls}, best_anls={best_anls}', main_process_only=True)

    accelerator.end_training()
    return model


def evaluate(args,
             accelerator,
             tokenizer: AutoTokenizer, valid_dataloader: DataLoader, model: PreTrainedModel,
             valid_dataset_before_tokenized: Dataset, metadata,
             res_file=None, err_file=None):
    model.eval()
    if args.use_generation:
        all_pred_texts = []
        with torch.no_grad(), torch.cuda.amp.autocast(enabled=bool(args.fp16)):
            for index, batch in tqdm(enumerate(valid_dataloader), desc="--validation", total=len(valid_dataloader), disable=not accelerator.is_local_main_process):
                # assert "decoder_input_ids" not in batch
                # assert "labels" not in batch
                if 'decoder_input_ids' in batch:
                    batch.pop('decoder_input_ids')
                if 'labels' in batch:
                    batch.pop('labels')
                generated_ids = model(**batch, is_train=False, return_dict=True, max_length=100, num_beams=1)
                generated_ids = accelerator.pad_across_processes(generated_ids, dim=1, pad_index=tokenizer.pad_token_id, pad_first=False)  ## 1 is pad token id
                generated_ids = accelerator.gather_for_metrics(generated_ids)
                preds = [tokenizer.decode(g, skip_special_tokens=True, clean_up_tokenization_spaces=True).strip() for g in generated_ids]
                all_pred_texts.extend(preds)
        prediction_list = []
        for pred_text, one_data in zip(all_pred_texts, valid_dataset_before_tokenized):
            prediction_list.append({'questionId': one_data['questionId'],'answer':pred_text})
        # prediction_list = all_pred_texts
    else:
        all_start_logits = []
        all_end_logits = []
        with torch.no_grad(), torch.cuda.amp.autocast(enabled=bool(args.fp16)):
            for index, batch in tqdm(enumerate(valid_dataloader), desc="--validation", total=len(valid_dataloader), disable=not accelerator.is_local_main_process):
                batch.start_positions = None
                batch.end_positions = None
                outputs = model(**batch)
                start_logits = outputs.start_logits
                end_logits = outputs.end_logits
                start_logits = accelerator.pad_across_processes(start_logits, dim=1, pad_index=-100)
                end_logits = accelerator.pad_across_processes(end_logits, dim=1, pad_index=-100)
                all_start_logits.append(accelerator.gather_for_metrics(start_logits).cpu().numpy())
                all_end_logits.append(accelerator.gather_for_metrics(end_logits).cpu().numpy())

        max_len = max([x.shape[1] for x in all_start_logits])  # Get the max_length of the tensor
        eval_dataset = valid_dataloader.dataset
        # concatenate the numpy array
        start_logits_concat = create_and_fill_np_array(all_start_logits, eval_dataset, max_len)
        end_logits_concat = create_and_fill_np_array(all_end_logits, eval_dataset, max_len)
        # delete the list of numpy arrays
        del all_start_logits
        del all_end_logits

        outputs_numpy = (start_logits_concat, end_logits_concat)
        prediction_dict, prediction_list = postprocess_qa_predictions(dataset_before_tokenized = valid_dataset_before_tokenized,
                                                                      metadata=metadata, predictions=outputs_numpy,
                                                                      n_best_size=args.extraction_nbest, max_answer_length=args.max_answer_length)
        all_pred_texts = [prediction['answer'] for prediction in prediction_list]
    truth = [data["original_answer"] for data in valid_dataset_before_tokenized]
    accelerator.print(f"prediction: {all_pred_texts[:10]}")
    accelerator.print(f"gold_answers: {truth[:10]}")
    all_anls, anls = anls_metric_str(predictions=all_pred_texts, gold_labels=truth)
    accelerator.print(f"[Info] Average Normalized Lev.S : {anls} ", flush=True)
    if res_file is not None and accelerator.is_main_process:
        accelerator.print(f"Writing results to {res_file} and {err_file}")
        write_data(data=prediction_list, file=res_file)
    return anls

def freeze_part_params(model):
    for v in model.parameters():
        v.requires_grad = False

def main():
    args = parse_arguments()
    gradient_accumulation_steps=args.gradient_accumulation_steps
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)

    accelerator = Accelerator(gradient_accumulation_steps=gradient_accumulation_steps, 
                              log_with="tensorboard", project_dir=f"{args.out_dir}/logs/{args.model_folder}",
                            kwargs_handlers=[ddp_kwargs])
    accelerator.init_trackers("my_project")

    os.makedirs(f"{args.out_dir}/logs", exist_ok=True)
    f_handler = logging.FileHandler(f"{args.out_dir}/logs/{args.model_folder}.log")
    f_handler.setLevel(logging.INFO)
    f_format = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    f_handler.setFormatter(f_format)
    logger.logger.addHandler(f_handler)

    if args.mode == "train":
        for k in args.__dict__:
            logger.info(k + ": " + str(args.__dict__[k]), main_process_only=True)

    set_seed(args.seed, device_specific=True)

    pretrained_model_name = args.pretrained_model_name
    tokenizer = AutoTokenizer.from_pretrained(pretrained_model_name, use_fast=True)
    feature_extractor = AutoFeatureExtractor.from_pretrained(pretrained_model_name, apply_ocr=False)
    if args.use_generation:
        if "bart" in args.decoder:
            model = LayoutLMv3ForConditionalGeneration(
                LayoutLMv3Config.from_pretrained(pretrained_model_name, return_dict=True, 
                            has_relative_attention_bias=not args.no_relative_attention_bias,
                            has_spatial_attention_bias=not args.no_spatial_attention_bias))
            bart_config = BartConfig.from_pretrained(args.decoder)
            # bart_decoder = BartDecoder(bart_config, model.layoutlmv3.encoder.embeddings.word_embeddings)
            bart_decoder = BartDecoder(bart_config)
            
            old = BartModel.from_pretrained(args.decoder)
            bart_decoder.load_state_dict(old.decoder.state_dict())

            # bart_decoder.embed_tokens.weight = model.layoutlmv3.encoder.embeddings.word_embeddings.weight

            model.layoutlmv3.decoder = bart_decoder

            model.layoutlmv3.encoder.load_state_dict(LayoutLMv3Model.from_pretrained(pretrained_model_name).state_dict())
            model.config.decoder_start_token_id = model.config.eos_token_id
            model.config.is_encoder_decoder = True
            model.config.use_cache = True
            if args.pretrain_model_path != '':
                pretrain_weight = torch.load(args.pretrain_model_path, map_location="cpu")
                pretrain_weight = {k[11:]:v  for k,v in pretrain_weight.items() if k.startswith('layoutlmv3.')}
                model.layoutlmv3.encoder.load_state_dict(pretrain_weight, strict=False)
            if args.input_max_length != 514:
                model.resize_position_embeddings_v2(args.input_max_length)
                # model.resize_position_embeddings_v1(args.input_max_length)
        elif "roberta" in args.decoder:
            ## other approach.
            model = CustomizedEncoderDecoderModel.from_encoder_decoder_pretrained(pretrained_model_name, 
                                has_relative_attention_bias=not args.no_relative_attention_bias,
                                has_spatial_attention_bias=not args.no_spatial_attention_bias)
            model.config.decoder_start_token_id = tokenizer.cls_token_id
            model.config.eos_token_id = tokenizer.sep_token_id
            model.config.pad_token_id = tokenizer.pad_token_id
            model.config.bos_token_id = tokenizer.cls_token_id
            model.config.vocab_size = model.config.encoder.vocab_size
            model.config.max_length = 100
            model.config.no_repeat_ngram_size = 3
            model.config.early_stopping = True
            # model.config.length_penalty = 2.0
            model.config.num_beams = 1
            if args.input_max_length != 514:
                resize_position_embeddings_v2(model.encoder, args.input_max_length)
    else:
        model = AutoModelForQuestionAnswering.from_pretrained(pretrained_model_name, 
                                has_relative_attention_bias=not args.no_relative_attention_bias,
                                has_spatial_attention_bias=not args.no_spatial_attention_bias)
        if args.pretrain_model_path != '':
            model.load_state_dict(torch.load(args.pretrain_model_path, map_location="cpu"), strict=False)
        if args.input_max_length != 514:
            resize_position_embeddings_v2(model.layoutlmv3, args.input_max_length)
            # resize_position_embeddings(model.layoutlmv3, args.input_max_length)

    if args.resume_model_path !='' and os.path.exists(args.resume_model_path):
        print(f'load weights from {args.resume_model_path}')
        model.load_state_dict(torch.load(args.resume_model_path, map_location="cpu"), strict=True) 
    if args.freeze_encoder:
        freeze_part_params(model.layoutlmv3.encoder)
        
    collator = DocVQACollator(tokenizer, feature_extractor, pretrained_model_name=pretrained_model_name, model=model)
    dataset = load_from_disk(args.dataset_file)
    # dataset = DatasetDict({"train": dataset["train"].select(range(100)), "val": dataset['val'].select(range(100)), "test": dataset['test'].select(range(100))})
    
    data_root = '/mnt/cncv_zhangbei_nas/open_dataset/ocr/doc_vqa/icdar_vqa/'
    if 'infovqa' in args.dataset_file:
        image_dir = {"train": f"{data_root}/task3_infographics_vqa/train/infographicVQA_train_v1.0_images", 
                    "val": f"{data_root}/task3_infographics_vqa/val/infographicVQA_val_v1.0_images", 
                    "test": f"{data_root}/task3_infographics_vqa/test/infographicVQA_test_v1.0_images"}
    else:
        image_dir = {"train": f"{data_root}/task1_sp_docvqa/train", "val": f"{data_root}/task1_sp_docvqa/val", "test": f"{data_root}/task1_sp_docvqa/test"}

    use_msr = ("msr_True" in args.dataset_file) or args.use_msr
    tokenized = dataset.map(tokenize_docvqa,
                            fn_kwargs={"tokenizer": tokenizer,
                                       "img_dir": image_dir,
                                       "use_msr_ocr": use_msr,
                                       "use_generation": bool(args.use_generation),
                                       "doc_stride": args.stride,
                                       "input_max_length": args.input_max_length - 2,
                                       "ignore_unmatched_answer_span_during_train": bool(args.ignore_unmatched_span)},
                            batched=True, num_proc=8,
                            load_from_cache_file=False,
                            remove_columns=dataset["val"].column_names
                            )

    if args.aug_box:
        tokenized["train"].set_transform(aug_box)

    accelerator.print(tokenized)

    if args.mode == "train":
        train_dataloader = DataLoader(tokenized["train"].remove_columns("metadata"), batch_size=args.batch_size,
                                    shuffle=True, num_workers=4, pin_memory=True, collate_fn=collator)
        valid_dataloader = DataLoader(tokenized["val"].remove_columns("metadata"), batch_size=args.batch_size,
                                                    collate_fn=collator, num_workers=4, shuffle=False)
        # import pdb;pdb.set_trace()
        train(args=args,
              accelerator=accelerator,
              tokenizer=tokenizer,
              model=model,
              train_dataloader=train_dataloader,
              num_epochs=args.num_epochs,
              valid_dataloader=valid_dataloader,
              valid_dataset_before_tokenized=dataset["val"],
              val_metadata=tokenized["val"]["metadata"])
    else:
        # test_loader = DataLoader(tokenized["test"].remove_columns("metadata"), batch_size=args.batch_size,
        #                                             collate_fn=collator, num_workers=4, shuffle=False)
        # checkpoint = torch.load(f"model_files/{args.model_folder}/state_dict.pth", map_location="cpu")
        # model.load_state_dict(checkpoint, strict=True)
        # model, test_loader = accelerator.prepare(model, test_loader)
        # evaluate(args=args, accelerator=accelerator, tokenizer=tokenizer, valid_dataloader=test_loader, model=model,
        #          valid_dataset_before_tokenized=dataset["test"], metadata=tokenized["test"]["metadata"],
        #      res_file=f"results/{args.model_folder}.res.json", err_file=f"results/{args.model_folder}.err.json")
        test_loader = DataLoader(tokenized["test"].remove_columns("metadata"), batch_size=args.batch_size,
                                                    collate_fn=collator, num_workers=4, shuffle=False)
        checkpoint = torch.load(f"model_files/{args.model_folder}/state_dict.pth", map_location="cpu")
        model.load_state_dict(checkpoint, strict=True)
        model, test_loader = accelerator.prepare(model, test_loader)
        evaluate(args=args, accelerator=accelerator, tokenizer=tokenizer, valid_dataloader=test_loader, model=model,
                 valid_dataset_before_tokenized=dataset["test"], metadata=tokenized["test"]["metadata"],
             res_file=f"results/test/{args.model_folder}.test.res.json", err_file=f"results/test/{args.model_folder}.test.err.json")


if __name__ == "__main__":
    main()


