import numpy as np
import os, random, time, math, json
from datetime import datetime
import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
from torch.utils.data import DataLoader

from utils import make_dirt
from config import Config
from datautils_v1 import EiDataset
from model import EIMO

current_time = datetime.now()


aa_code = 'ARNDCQEGHILKMFPSTWYV-X'
amino_acid_to_index = {aa: i for i, aa in enumerate(aa_code)}
def one_hot_to_sequence(one_hot_array):
    if one_hot_array.shape[1] != len(aa_code):
        raise ValueError("The second dimension of the input array must be "+str(len(aa_code)))
    # Convert to protein sequence
    sequence = ''
    for i in range(one_hot_array.shape[0]):
        index = np.argmax(one_hot_array[i])  # Find the index of the max value (which is 1)
        sequence += aa_code[index]           # Get the corresponding amino acid

    return sequence


class Predictor(object):
    def __init__(
        self,
        configs,
        data_loader: DataLoader,
        model: torch.nn.Module,
    ):
        super().__init__()
        self.configs = configs

        self.is_cuda_available = self.configs.is_cuda_available
        if self.is_cuda_available:
            cudnn.benchmark = True
            torch.cuda.empty_cache()

        self.dtype = torch.float32
        if self.configs.use_fp16:
            self.dtype = torch.float16

        self.device = self.configs.device

        self.data_loader = data_loader
        self.model = model
        self.model = self.model.to(self.device)

        num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print('-- #parameters       : {:,}'.format(num_params))

        self._load_annotations()
        self.model.eval()


    def _load_checkpoint(self, weights_only=False):
        start_time = time.time()

        ckpt_path = self.configs.params
        state_dict = torch.load(ckpt_path, weights_only=weights_only, map_location=self.device)
        self.model.load_state_dict(state_dict['model'])

        print('-- Loaded checkpoint in {:.2f} seconds'.format((time.time()-start_time)))
        return epoch, loss


    def _load_annotations(self):
        path_annotation  = self.configs.data.dirt_label + (os.sep if self.configs.data.dirt_label.strip()[-1]  != os.sep else '')
        path_annotation += 'PAD_Unique_Labels_' + self.configs.kind + '.json'
        dict_annots = json.load(open(path_annotation))
        self.annot_unique = dict_annots['labels'].split(',')

    def run(self):
        with torch.no_grad():
            self.run_infer()


    def run_infer(self):
        self._load_checkpoint()
        self.model.eval()
        tgt = None
        n_samples = len(self.data_loader)
        for idx, dtuple in enumerate(self.data_loader):
            if self.configs.constant.mode == 'full':
                if self.configs.phase != 'predict': # == 'dev' or self.phase == 'validation' or self.phase == 'test':
                    seq_uid, n_res, seq_embed, seq_masks, esm_embed, evcoupling, rescommunity, evc_masks, pxl_embed, n_annotation, annotation = dtuple
                    tgt = annotation.float().to(self.device, non_blocking=True)

                else: # for prediction
                    seq_uid, n_res, seq_embed, seq_masks, esm_embed, evcoupling, rescommunity, evc_masks, pxl_embed = dtuple
                seq_pxl = pxl_embed.float().to(self.device, non_blocking=True)
            else:
                if self.configs.phase != 'predict': # == 'dev' or self.phase == 'validation' or self.phase == 'test':
                    seq_uid, n_res, seq_embed, seq_masks, esm_embed, evcoupling, rescommunity, evc_masks, n_annotation, annotation = dtuple
                    tgt = annotation.float().to(self.device, non_blocking=True)
                else: # for prediction
                    seq_uid, n_res, seq_embed, seq_masks, esm_embed, evcoupling, rescommunity, evc_masks = dtuple
                seq_pxl = None
            
            seq_embed = seq_embed.float().to(self.device, non_blocking=True)
            seq_masks = seq_masks.bool().to(self.device, non_blocking=True)
            seq_esm   = esm_embed.float().to(self.device, non_blocking=True)
            pecs      = evcoupling.float().to(self.device, non_blocking=True)
            prcs      = rescommunity.float().to(self.device, non_blocking=True)
            evc_masks = evc_masks.bool().to(self.device, non_blocking=True)


            seq_seq = one_hot_to_sequence(seq_embed.squeeze(0).detach().cpu().numpy())[:n_res]
            prd = self.model(seq_embed, seq_masks, pecs, prcs, evc_masks, seq_esm, seq_pxl)
            prd = torch.sigmoid(prd)
            max_value, max_index = torch.max(prd, dim=1)

            print('-- {:s}'.format(self.configs.kind), end='')
            print('{:5d}/{:5d} UID: {:12s} '.format(idx+1, n_samples, seq_uid[0]), end='')
            if self.configs.kind == 'ECN':
                print('EC ', self.annot_unique[max_index], end='')
            if self.configs.kind == 'GCC':
                print(self.configs.kind, ' ', self.annot_unique[max_index], end='')
            if self.configs.kind == 'GBP':
                print(self.configs.kind, ' ', self.annot_unique[max_index-1], end='')
            if self.configs.kind == 'GMF':
                print(self.configs.kind, ' ', self.annot_unique[max_index-1], end='')
            print()


def load_infer_objs(configs):
    with open(configs.input_list, 'r') as fid:
        lines = fid.readlines()
        dlist = [line.strip() for line in lines]
    data_set = dlist
    # print('-- #training samples : {:,}'.format(len(data_set)))
    # print('-- batch size        : {:,}'.format(configs.training.batch_size))

    configs.path_annotation  = configs.data.dirt_label + (os.sep if configs.data.dirt_label.strip()[-1]  != os.sep else '')
    configs.path_annotation += 'PAD_Unique_Labels_' + configs.kind + '.json'
    annots = json.load(open(configs.path_annotation))
    configs.constant.mode = annots['mode']
    print('-- #annotations      : {:,}'.format(annots['number']))

    model = EIMO(output_dim=annots['number'], lmax=configs.constant.max_length, mode=annots['mode'], config=configs)

    return data_set, model


def prepare_dataloader(configs, datalst: list):
    n = len(datalst)
    dataset = EiDataset(configs=configs,
                        datalist=datalst,
                        datadirt=configs.data.dirt_npz,
                       )

    dloader = DataLoader(dataset,
                         batch_size=1,
                         shuffle=False,
                         num_workers=configs.num_workers,
                         pin_memory=True if configs.device=='cuda' else False,
                         drop_last=False
                        )
    return dloader


def main(configs):
    dataset, model = load_infer_objs(configs)
    dloader = prepare_dataloader(configs, dataset)
    predictor = Predictor(configs, dloader, model)#, optimizer, wgt_amino_acids)
    predictor.run()


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='simple distributed training job')
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--kind',   type=str, default='', help='category of function', required=True)
    parser.add_argument('--params',   type=str, default='', help='category of function', required=True)
    parser.add_argument('--input_list', type=str, required=True)
    parser.add_argument('--input_path', type=str, required=True)
    args = parser.parse_args()
    args.phase = 'test'
    configs = Config(args)

    main(configs)
