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
from accelerate.utils import set_seed
from accelerate import DistributedDataParallelKwargs
from transformers.models.bart.modeling_bart import shift_tokens_right, BartDecoder, BartConfig
from transformers import BartModel
from transformers import LayoutXLMTokenizerFast

from src.utils import get_optimizers, create_and_fill_np_array, write_data, anls_metric_str, postprocess_qa_predictions
from src.data.tokenization import tokenize_docvqa, DocVQACollator, tokenize_pretrain, PretrainingCollator, PretrainingCollatorV2
from src.layoutlmv3_gen import LayoutLMv3ForConditionalGeneration, CustomizedEncoderDecoderModel
from src.modeling_layoutlmv3_mask import LayoutLMv3ForPretraining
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
    


def aug_box_affine(box, rotate_angle=30, aug_ratio=0.5):
    new_box = []

    if random.uniform(0, 1) > aug_ratio:
        return box
    
    angle = random.randint(-rotate_angle, rotate_angle)
    M = cv2.getRotationMatrix2D((500, 500), angle, 1.0)

    for i in range(len(box)):

        if box[i] == [0,0,0,0]:
            new_box.append(box[i])
            continue

        if box[i] == box[i-1]:
            new_box.append(new_box[i-1])
            continue

        x1,y1,x2,y2 = box[i]
        src_points = np.array([[x1,y1], [x2,y1],[x2,y2],[x1,y2]]).reshape(1,-1,2)
        dst_points = cv2.transform(src_points, M)
        dst_points = dst_points.reshape(-1,2)

        new_x1 = min(dst_points[:, 0])
        new_y1 = min(dst_points[:, 1])
        new_x2 = max(dst_points[:, 0])
        new_y2 = max(dst_points[:, 1])

        new_x1 = min(999, max(new_x1, 0))
        new_y1 = min(999, max(new_y1, 0))
        new_x2 = min(999, max(new_x2, 0))
        new_y2 = min(999, max(new_y2, 0))

        new_box.append([new_x1, new_y1, new_x2, new_y2])
        
    return new_box


def aug_box(examples):
    # examples["bbox"] = [aug_box_func(bbox) for bbox in examples["bbox"]]
    examples["bbox"] = [aug_box_affine(bbox) for bbox in examples["bbox"]]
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
    parser.add_argument('--resume_model_path', default='', type=str, help="resume model path")
    parser.add_argument('--use_generation', default=0, type=int, choices=[0, 1], help="Whether to use generation to perform experiments")
    parser.add_argument('--decoder', default="facebook/bart-base", help="The pretrained decoder to use if using generation")
    parser.add_argument('--stride', default=0, type=int, help="document stride for sliding window, >0 means sliding window, overlapping window")
    parser.add_argument('--ignore_unmatched_span', default=1, type=int, help="ignore unmatched span during training, if not ignored, we treat CLS as the start/end.")

    parser.add_argument('--extraction_nbest', default =20, type=int, help="The nbest span to compare with the ground truth during extraction")
    parser.add_argument('--max_answer_length', default=100, type=int,  help="The maximum answer length")
    parser.add_argument('--use_msr', default=False, action='store_true')
    parser.add_argument('--aug_box', default=False, action='store_true')
    parser.add_argument('--freeze_encoder', default=False, action='store_true')
    parser.add_argument('--gradient_accumulation_steps', default=1, type=int)
    parser.add_argument('--warmup_step', default=0.048, type=float)
    parser.add_argument('--input_max_length', default=514, type=int)
    parser.add_argument('--out_dir',  default='./', type=str)
    parser.add_argument('--no_relative_attention_bias',  default=False, action="store_true")
    parser.add_argument('--no_spatial_attention_bias',  default=False, action="store_true")
    args = parser.parse_args()
    return args


def train(args,
          accelerator,
          tokenizer: AutoTokenizer,
          model: PreTrainedModel,
          train_dataloader: DataLoader,
          num_epochs: int, 
          valid_dataloader: DataLoader = None,
          valid_dataset_before_tokenized: Dataset = None
          ):

    t_total = int(len(train_dataloader) * num_epochs)

    optimizer, scheduler = get_optimizers(model=model, learning_rate=args.learning_rate, num_training_steps=t_total,
                                          warmup_step=args.warmup_step, eps=1e-8)
    model, optimizer, train_dataloader, valid_dataloader, scheduler = accelerator.prepare(model, optimizer, train_dataloader,
                                                                               valid_dataloader, scheduler)

    best_val_loss = 1000000
    os.makedirs(f"{args.out_dir}/model_files/{args.model_folder}", exist_ok=True)  ## create model files. not raise error if exist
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
                val_loss, _ = evaluate(args=args, accelerator=accelerator, tokenizer=tokenizer, valid_dataloader=valid_dataloader, model=model)
                if val_loss < best_val_loss:
                    accelerator.print(f"[Model Info] Saving the best model... with best Loss: {val_loss}")
                    module = model.module if hasattr(model, 'module') else model
                    torch.save(module.state_dict(), f"{args.out_dir}/model_files/{args.model_folder}/state_dict.pth")
                    best_val_loss = val_loss

            accelerator.print(f"[Model Info] Saving model at epoch {epoch}...")
            module = model.module if hasattr(model, 'module') else model
            torch.save(module.state_dict(), f"{args.out_dir}/model_files/{args.model_folder}/last_state_dict.pth")

            accelerator.print("****Epoch Separation****")
            accelerator.log({"val_loss": val_loss}, step=epoch)
            logger.info(f'epoch={epoch}, train_loss={total_loss / len(train_dataloader):.4f}, val_loss={val_loss}, best_val_loss={best_val_loss}', main_process_only=True)

    accelerator.end_training()
    return model


def evaluate(args,
             accelerator,
             tokenizer: AutoTokenizer, valid_dataloader: DataLoader, model: PreTrainedModel,
             ):
    model.eval()
    total_loss = 0
    detail_loss = {}
    with torch.no_grad(), torch.cuda.amp.autocast(enabled=bool(args.fp16)):
        for index, batch in tqdm(enumerate(valid_dataloader), desc="--val", total=len(valid_dataloader), disable=not accelerator.is_local_main_process):
            output = model(**batch)
            loss = output.loss
            total_loss += loss.item()
            loss_dict = output.loss_dict
            for k,v in loss_dict.items():
                if k in detail_loss:
                    detail_loss[k] += v.item()
                else:
                    detail_loss[k] = v.item()
           
        av_loss = total_loss / len(valid_dataloader)
        for k in detail_loss.keys():
            detail_loss[k] /= len(valid_dataloader)
    return av_loss, detail_loss

def freeze_part_params(model):
    for v in model.parameters():
        v.requires_grad = False

def main():
    args = parse_arguments()
    gradient_accumulation_steps=args.gradient_accumulation_steps
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    
    accelerator = Accelerator(gradient_accumulation_steps=gradient_accumulation_steps, 
                              log_with="tensorboard", project_dir=f"{args.out_dir}/results/{args.model_folder}",
                            kwargs_handlers=[ddp_kwargs])
    accelerator.init_trackers("my_project")

    f_handler = logging.FileHandler(f"{args.out_dir}/results/{args.model_folder}.log")
    f_handler.setLevel(logging.INFO)
    f_format = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    f_handler.setFormatter(f_format)
    logger.logger.addHandler(f_handler)

    if args.mode == "train":
        for k in args.__dict__:
            logger.info(k + ": " + str(args.__dict__[k]), main_process_only=True)

    set_seed(args.seed, device_specific=True)

    pretrained_model_name = args.pretrained_model_name
    if 'chinese' in pretrained_model_name:
        tokenizer = LayoutXLMTokenizerFast.from_pretrained(pretrained_model_name, pad_token='<pad>', use_fast=True)
    else:
        tokenizer = AutoTokenizer.from_pretrained(pretrained_model_name, use_fast=True)
    feature_extractor = AutoFeatureExtractor.from_pretrained(pretrained_model_name, apply_ocr=False)

    if 1:
        model = LayoutLMv3ForPretraining(
                LayoutLMv3Config.from_pretrained(pretrained_model_name, return_dict=True, 
                            has_relative_attention_bias=not args.no_relative_attention_bias,
                            has_spatial_attention_bias=not args.no_spatial_attention_bias))

        model.layoutlmv3.load_state_dict(LayoutLMv3Model.from_pretrained(pretrained_model_name).state_dict(), 
                                        strict=False)
        # import pdb;pdb.set_trace()
        # if 'base' in pretrained_model_name:
        #     model.layoutlmv3.load_state_dict(RobertaModel.from_pretrained('roberta-base').state_dict(), 
        #                                     strict=False)
        # else:
        #     model.layoutlmv3.load_state_dict(RobertaModel.from_pretrained('roberta-large').state_dict(), 
        #                                     strict=False)
        # import pdb;pdb.set_trace()
        # module = model.module if hasattr(model, 'module') else model
        # torch.save(module.state_dict(), f"pretrain_output/roberta_base_state_dict.pth")

        if args.input_max_length != 514:
            resize_position_embeddings_v2(model.layoutlmv3, args.input_max_length)
            # resize_position_embeddings(model.layoutlmv3, args.input_max_length)

    if args.resume_model_path !='' and os.path.exists(args.resume_model_path):
        print(f'load weights from {args.resume_model_path}')
        model.load_state_dict(torch.load(args.resume_model_path, map_location="cpu"), strict=False) 
    if args.freeze_encoder:
        freeze_part_params(model.layoutlmv3.encoder)
        
    collator = PretrainingCollator(tokenizer, feature_extractor,
                                pretrained_model_name=pretrained_model_name,
                                model=model,
                                max_length=args.input_max_length-2)
    # collator = PretrainingCollatorV2(tokenizer, feature_extractor,
    #                             pretrained_model_name=pretrained_model_name,
    #                             model=model,
    #                             max_length=args.input_max_length-2)
    dataset = load_from_disk(args.dataset_file)

    # dataset = DatasetDict({
    #     'train': dataset['train'].select(range(0, len(dataset['train'])//1000)),
    #     'validation': dataset['validation']
    # })

    
    use_msr = ("msr_True" in args.dataset_file) or args.use_msr
    tokenized = dataset.map(tokenize_pretrain,
                            fn_kwargs={"tokenizer": tokenizer,
                                        "input_max_length": args.input_max_length-2},
                            batched=True, num_proc=8,
                            load_from_cache_file=False,
                            remove_columns=dataset["validation"].column_names
                            ) # validation
    
    if args.aug_box:
        tokenized["train"].set_transform(aug_box)

    accelerator.print(tokenized)

    if args.mode == "train":
        train_dataloader = DataLoader(tokenized["train"], batch_size=args.batch_size,
                                    shuffle=True, num_workers=5, pin_memory=True, collate_fn=collator)
        valid_dataloader = DataLoader(tokenized["validation"], batch_size=args.batch_size,
                                                    collate_fn=collator, num_workers=5, shuffle=False)
        # import pdb;pdb.set_trace()
        train(args=args,
              accelerator=accelerator,
              tokenizer=tokenizer,
              model=model,
              train_dataloader=train_dataloader,
              num_epochs=args.num_epochs,
              valid_dataloader=valid_dataloader,
              valid_dataset_before_tokenized=dataset["validation"])
    else:
        test_loader = DataLoader(tokenized["validation"], batch_size=args.batch_size,
                                                    collate_fn=collator, num_workers=5, shuffle=False)
        checkpoint = torch.load(f"model_files/{args.model_folder}/state_dict.pth", map_location="cpu")
        
        checkpoint = torch.load(checkpoint_file, map_location="cpu")
        model.load_state_dict(checkpoint, strict=False)
        model, test_loader = accelerator.prepare(model, test_loader)
        av_loss, detail_loss = evaluate(args=args, accelerator=accelerator, tokenizer=tokenizer, valid_dataloader=test_loader, model=model,)
        print('av_loss: ', av_loss)
        for k,v in detail_loss.items():
            print(f'{k}: {v}')


if __name__ == "__main__":
    main()


