# Lint as: python3
import json
import logging
import os
import os.path as osp
import datasets

from PIL import Image
import numpy as np

def load_image(image_path, size=None):
    image = Image.open(image_path).convert("RGB")
    w, h = image.size
    if size is not None:
        # resize image
        image = image.resize((size, size))
        image = np.asarray(image)  
        # image = image[:, :, ::-1] # flip color channels from RGB to BGR
        # image = image.transpose(2, 0, 1) # move channels to first dimension
    return image, (w, h)


def normalize_bbox(bbox, size):
    return [
        int(1000 * bbox[0] / size[0]),
        int(1000 * bbox[1] / size[1]),
        int(1000 * bbox[2] / size[0]),
        int(1000 * bbox[3] / size[1]),
    ]


def simplify_bbox(bbox):
    return [
        min(bbox[0::2]),
        min(bbox[1::2]),
        max(bbox[2::2]),
        max(bbox[3::2]),
    ]


def merge_bbox(bbox_list):
    x0, y0, x1, y1 = list(zip(*bbox_list))
    return [min(x0), min(y0), max(x1), max(y1)]


_URL = "https://github.com/doc-analysis/XFUN/releases/download/v1.0/"

_LANG = ["zh", "de", "es", "fr", "it", "ja", "pt", "funsd"]
logger = logging.getLogger(__name__)


class XFUNConfig(datasets.BuilderConfig):
    """BuilderConfig for XFUN."""

    def __init__(self, **kwargs):
        """
        Args:
            lang: string, language for the input text
            **kwargs: keyword arguments forwarded to super.
        """
        super(XFUNConfig, self).__init__(**kwargs)



class XFUN(datasets.GeneratorBasedBuilder):
    """XFUN dataset."""

    # BUILDER_CONFIGS = [XFUNConfig(name=f"xfun.{lang}", lang=lang) for lang in _LANG]
    BUILDER_CONFIGS = [XFUNConfig(name='xfund_es')]

    def _info(self):
        return datasets.DatasetInfo(
            features=datasets.Features(
                {
                    "id": datasets.Value("string"),
                    "tokens": datasets.Sequence(datasets.Value("string")),
                    "bboxes": datasets.Sequence(datasets.Sequence(datasets.Value("int64"))),
                    "ner_tags": datasets.Sequence(
                        datasets.features.ClassLabel(
                            names=["O", "B-HEADER", "I-HEADER", "B-QUESTION", "I-QUESTION", "B-ANSWER", "I-ANSWER"]
                        )
                    ),
                    "image": datasets.features.Image(),
                }
            ),
            supervised_keys=None,
        )

    def _split_generators(self, dl_manager):
        """Returns SplitGenerators."""
        urls_to_download = {
            "train": [f"es.train.json", f"es.train"],
            "val": [f"es.val.json", f"es.val"],
            # "test": [f"{_URL}{self.config.lang}.test.json", f"{_URL}{self.config.lang}.test.zip"],
        }
        # downloaded_files = dl_manager.download_and_extract(urls_to_download)
        root = "/mnt/cncv_zhangbei_nas/xiaoxing/dev_projects/donut/examples/RE/dataset/data/XFUND"
        downloaded_files = {}
        for key, value in urls_to_download.items():
            downloaded_files[key] = [osp.join(root, value[0]), osp.join(root, value[1])]
        train_files_for_many_langs = [downloaded_files["train"]]
        val_files_for_many_langs = [downloaded_files["val"]]

        return [
            datasets.SplitGenerator(name=datasets.Split.TRAIN, gen_kwargs={"filepaths": train_files_for_many_langs}),
            datasets.SplitGenerator(
                name=datasets.Split.VALIDATION, gen_kwargs={"filepaths": val_files_for_many_langs}
            ),
            # datasets.SplitGenerator(name=datasets.Split.TEST, gen_kwargs={"filepaths": test_files_for_many_langs}),
        ]

    def _generate_examples(self, filepaths):
        for filepath in filepaths:
            logger.info("Generating examples from = %s", filepath)
            with open(filepath[0], "r", encoding="utf-8") as f:
                data = json.load(f)
            
            for guid, doc in enumerate(data["documents"]):
                doc["img"]["fpath"] = os.path.join(filepath[1], doc["img"]["fname"])

                image, size = load_image(doc["img"]["fpath"])
                document = doc["document"]
                tokens = []
                bboxes = []
                ner_tags = []
                for line in document:
                    words = line['words']
                    words = [w for w in words if w["text"].strip() != ""]
                    label = line['label']
                    if len(words) == 0:
                        continue
                    if label == "other":
                        for w in words:
                            tokens.append(w["text"])
                            ner_tags.append("O")

                    else:
                        tokens.append(words[0]["text"])
                        ner_tags.append("B-" + label.upper())
                        
                        for w in words[1:]:
                            tokens.append(w["text"])
                            ner_tags.append("I-" + label.upper())

                    cur_line_bboxes = normalize_bbox(line['box'], size)
                    bboxes.extend([cur_line_bboxes for i in words])
                yield guid, {"id": str(guid), "tokens": tokens, "bboxes": bboxes, "ner_tags": ner_tags,
                            "image": image}