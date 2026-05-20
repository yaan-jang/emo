import argparse
import yaml
import torch


def dict2namespace(configs):
    namespace = argparse.Namespace()
    for key, val in configs.items():
        if isinstance(val, dict):
            val_new = dict2namespace(val)
        else:
            val_new = val
        setattr(namespace, key, val_new)
    return namespace


def parse_configs(args):
    config_file = args.config
    with open(config_file, 'r') as fid:
        configs = yaml.safe_load(fid)

    # print(configs)
    configs = dict2namespace(configs)

    for k, key in enumerate(vars(args)):
        setattr(configs, key, vars(args)[key])

    if not hasattr(configs, 'device'):
        device = ( torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu") )
        setattr(configs, 'device', device)
    else:
        setattr(configs, 'device', torch.device(configs.device))
    
    if not hasattr(configs, 'random_seed'):
        setattr(configs, 'random_seed', 42)

    return configs


def Config(args):
    configs = parse_configs(args)
    # configs = config_model(configs)
    print('-- ')
    print('-- {:s} (version {:s})'.format(configs.name, configs.version))
    print('-- ')
    print('-- Running           : {:s}'.format('Generation' if configs.phase=='generate' else 'Training' if configs.phase=='train' else 'Generating data'))
    print('-- Squence length    : {:d}'.format(configs.constant.max_length))
    print('-- Device            : {:s}'.format(configs.device.type.upper()))

    is_cuda_available = torch.cuda.is_available() and configs.device.type == 'cuda'
    if is_cuda_available:
        configs.is_cuda_available = True
        print('-- #CUDA devices     : {:d}'.format(torch.cuda.device_count()))
        print('-- CUDA arch.        : {:s}'.format(torch.cuda.get_device_name(0)))
        print('-- CUDNN version     : {:d}'.format(torch.backends.cudnn.version()))
        print('-- Total memory      : {:.3f}'.format(torch.cuda.get_device_properties(0).total_memory/1024.**3), 'GB')
        print('-- Allocated memory  : {:.3f}'.format(round(torch.cuda.memory_allocated(0)/1024.**3,1), 'GB'))
        print('-- Cached memory     : {:.3f}'.format(round(torch.cuda.memory_reserved(0)/1024.**3,1), 'GB'))
    else:
        configs.is_cuda_available = False
    return configs

