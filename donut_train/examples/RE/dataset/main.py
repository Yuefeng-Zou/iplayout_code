from datasets import load_dataset

# dataset = load_dataset('funsd.py', cache_dir='/mnt/cncv_zhangbei_nas/xiaoxing/huggingface/datasets')
# dataset = load_dataset('XFUND.py', 'xfun.funsd', additional_langs=None, cache_dir='/mnt/cncv_zhangbei_nas/xiaoxing/huggingface/datasets')
# print(dataset)
# dataset = load_dataset('XFUND.py', 'xfun.funsd', additional_langs='all', cache_dir='/mnt/cncv_zhangbei_nas/xiaoxing/huggingface/datasets')
# print(dataset)
# dataset = load_dataset('XFUND.py', 'xfun.zh', additional_langs=None, cache_dir='/mnt/cncv_zhangbei_nas/xiaoxing/huggingface/datasets')
# print(dataset)
# dataset = load_dataset('XFUND.py', 'xfun.zh', additional_langs='all', cache_dir='/mnt/cncv_zhangbei_nas/xiaoxing/huggingface/datasets')
# print(dataset)

# dataset = load_dataset('XFUND_en.py', 'xfun.funsd', additional_langs='all', cache_dir='/mnt/cncv_zhangbei_nas/xiaoxing/huggingface/datasets')
# print(dataset)
# dataset = load_dataset('XFUND_en.py', 'xfun.funsd', additional_langs=None, cache_dir='/mnt/cncv_zhangbei_nas/xiaoxing/huggingface/datasets')
# print(dataset)
# dataset = load_dataset('XFUND_en.py', 'xfun.zh', additional_langs='all', cache_dir='/mnt/cncv_zhangbei_nas/xiaoxing/huggingface/datasets')
# print(dataset)
# dataset = load_dataset('./xfund_en_all_entities_v1.py', 'xfun.es', additional_langs=None, cache_dir='/mnt/cncv_zhangbei_nas/xiaoxing/huggingface/datasets')
# print(dataset)
dataset = load_dataset('./funsd_all_entities_v2.py', cache_dir='/mnt/cncv_zhangbei_nas/xiaoxing/huggingface/datasets')
print(dataset)

cnt = 0
for sample in dataset['validation']:
    cnt += len(sample['relations']['head'])
print(cnt)
breakpoint()
# relations = dataset['validation']['relations']
# cnt = 0
# for item in relations:
#     cnt += len(item['head'])
# print(cnt)

# breakpoint()
# dataset = load_dataset('./cord_layoutlmv3.py', cache_dir='/mnt/cncv_zhangbei_nas/xiaoxing/huggingface/datasets')
# print(dataset)

# dataset = load_dataset('XFUND_en.py', 'xfun.funsd', additional_langs=None, cache_dir='/mnt/cncv_zhangbei_nas/xiaoxing/huggingface/datasets')
# print(dataset)
# dataset = load_dataset('./sroie.py', cache_dir='/mnt/cncv_zhangbei_nas/xiaoxing/huggingface/datasets')
# print(dataset)
import json
with open('/mnt/cncv_zhangbei_nas/xiaoxing/dev_projects/donut/examples/RE/dataset/data/funsd/en.val.json', 'r') as fp:
    data = json.load(fp)

cnt = 0
all_rels = 0
aa = []
types = set()
for doc in data['documents']:
    rels = []
    for item in doc['document']:
        rels.extend(item['linking'])
        if item['linking'] != []:
            if item['label'] not in ['question', 'answer']:
                print(item['label'])
                cnt += len(item['linking'])
            types.add(item['label'])
    rels = [tuple(r) for r in rels]
    aa.extend(rels)
    all_rels += len(set(rels))
print(types, len(aa), all_rels, cnt)
