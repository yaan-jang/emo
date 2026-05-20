import numpy as np
from torch.utils.data import Dataset, DataLoader


def get_name_list(list_path):
    f = open(list_path, "r")
    s_name = [line.strip() for line in f.readlines()]
    return s_name


def one_hot_encode(sequence):
    amino_acids = 'ARNDCQEGHILKMFPSTWYV-X'  # 20 standard amino acids + 'X' and '-'
    amino_acid_dict = {aa: idx for idx, aa in enumerate(amino_acids)}
    one_hot = np.zeros((len(sequence), len(amino_acids)), dtype=int)
    for i, aa in enumerate(sequence):
        if aa in amino_acid_dict:
            one_hot[i, amino_acid_dict[aa]] = 1
    return one_hot


def get_info_from_sequence_npz(config, domain_id, dirt_seq):
    target  = dirt_seq + domain_id + '.npz'
    seq_npz = np.load(target)
    seq_uid  = seq_npz['seq_id']
    seq_num = seq_npz['seq_num']

    seq_seq      = str(seq_npz['seq_seq'])
    seq_embed    = one_hot_encode(seq_seq)

    n_res        = seq_embed.shape[0]
    n_pad        = config.constant.max_length - n_res
    seq_embed    = np.pad(seq_embed, ((0, n_pad),(0, 0)), constant_values=0)
    seq_masks    = [1]*n_res + [0]*n_pad

    esm_embed    = seq_npz['esm_embed']
    esm_embed    = np.pad(esm_embed,  ((0, 0), (0, n_pad),(0, 0)), constant_values=0)
    if config.constant.mode == 'full':
        pxl_embed = seq_npz['pxl_embed']
        pxl_embed  = np.pad(pxl_embed,  ((0, 0), (0, n_pad),(0, 0)), constant_values=0)

    evcoupling   = seq_npz['evcoupling']
    rescommunity = seq_npz['rescommunity']
    evc_masks    = np.pad(np.ones_like(evcoupling), ((0, n_pad),(0, n_pad)), constant_values=0)
    evcoupling   = np.pad(evcoupling, ((0, n_pad),(0, n_pad)), constant_values=0)
    rescommunity = np.pad(rescommunity, ((0, n_pad),(0, n_pad)), constant_values=0)

    seq_embed    = np.array(seq_embed)
    ems_embed    = np.array(esm_embed)
    if config.constant.mode == 'full': pxl_embed = np.array(pxl_embed)
    seq_masks    = np.array(seq_masks)
    evcoupling   = np.array(evcoupling)
    rescommunity = np.array(rescommunity)

    evc_masks    = np.array(evcoupling >= config.constant.pec_cutoff)
    evcoupling[evc_masks==False] = 0
    rc_masks     = np.array(rescommunity >= config.constant.prc_cutoff)
    rescommunity[rc_masks==False] = 0
    
    if config.constant.mode == 'full':
        return seq_uid, n_res, seq_embed, seq_masks, esm_embed, evcoupling, rescommunity, evc_masks, pxl_embed#, n_annotation
    else:
        return seq_uid, n_res, seq_embed, seq_masks, esm_embed, evcoupling, rescommunity, evc_masks#, n_annotation


def get_label_info_npz(uid, dirt_label, lmax):
    target = dirt_label + uid + '.npz'
    npz_fid = np.load(target)
    n_annotation   = npz_fid['n_annotation']
    idx_annotation = npz_fid['annotation']
    npz_fid.close()

    annotation = np.zeros(n_annotation)
    for x in idx_annotation: 
        annotation[x] = 1
    return n_annotation, annotation


def read_bunch_samples(config, dirt, domain_id):
    rval = ()
    dirt_seq  = dirt + 'seq/'
    if config.constant.mode == 'full':
        seq_uid, n_res, seq_embeds, seq_masks, esm_embed, evcoupling, rescommunity, evc_masks, pxl_embed = get_info_from_sequence_npz(config, domain_id, dirt_seq)
    else:
        seq_uid, n_res, seq_embeds, seq_masks, esm_embed, evcoupling, rescommunity, evc_masks = get_info_from_sequence_npz(config, domain_id, dirt_seq)
    if config.phase != 'predict':
        dirt_label = dirt + 'label'
        if config.kind: dirt_label = dirt_label + '_' + config.kind
        dirt_label += '/'
        n_annotation, annotation = get_label_info_npz(domain_id, dirt_label, config.constant.max_length)
 
        if config.constant.mode == 'full':
            return str(seq_uid), n_res, seq_embeds, seq_masks, esm_embed, evcoupling, rescommunity, evc_masks, pxl_embed, n_annotation, annotation
        else:
            return str(seq_uid), n_res, seq_embeds, seq_masks, esm_embed, evcoupling, rescommunity, evc_masks, n_annotation, annotation
    else:
        if config.constant.mode == 'full':
            return str(seq_uid), n_res, seq_embeds, seq_masks, esm_embed, evcoupling, rescommunity, evc_masks, pxl_embed#, n_annotation
        else:
            return str(seq_uid), n_res, seq_embeds, seq_masks, esm_embed, evcoupling, rescommunity, evc_masks#, n_annotation


class EiDataset(Dataset):
    def __init__(self, configs, datalist, datadirt):
        self.configs  = configs
        self.datalist = datalist
        self.datadirt = datadirt

    def __len__(self):
        return len(self.datalist)

    def __getitem__(self, index):
        uids = self.datalist
        data = read_bunch_samples(self.configs, self.datadirt, uids[index].strip('\n'))
        return data












